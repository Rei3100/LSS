"""Deterministic checks for the bundled idle local AI trials."""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))


def version_tests():
    from scripts import strata_pin

    target = ROOT / "tests/test_strata_pin_versions.py"

    def result():
        spec = importlib.util.spec_from_file_location("version_trial", target)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: module}):
            spec.loader.exec_module(module)
            suite = unittest.defaultTestLoader.loadTestsFromModule(module)
            return unittest.TextTestRunner().run(suite)

    baseline = result()
    assert baseline.testsRun, "No unittest tests discovered"
    assert baseline.wasSuccessful(), "Draft tests failed against the original version_tuple"

    parse_version = strata_pin.version_tuple

    def change_component(text, index=None):
        version = list(parse_version(text))
        if index is None:
            index = len(version) // 2
        version[index] += 1
        return tuple(version)

    def ignore_empty_component(text):
        parts = text.split(".")
        if parts[0] and parts[-1] and parts.count("") == 1:
            parts.remove("")
            return parse_version(".".join(parts))
        return parse_version(text)

    def accept_noninteger_component(text):
        try:
            return parse_version(text)
        except ValueError:
            if "." not in text or "" in text.split("."):
                raise
            return ()

    for problem, mutant in (
        ("drops trailing components", lambda text: parse_version(text)[:1]),
        ("reorders components", lambda text: parse_version(text)[::-1]),
        ("changes the first component", lambda text: change_component(text, 0)),
        ("changes the middle component", change_component),
        ("changes the last component", lambda text: change_component(text, -1)),
        ("ignores empty components", ignore_empty_component),
        ("accepts noninteger components", accept_noninteger_component),
    ):
        mutant.__name__ = parse_version.__name__
        with patch.object(strata_pin, "version_tuple", mutant):
            changed = result()
        assert changed.failures or changed.errors, f"Draft tests missed a version_tuple that {problem}"


def version_function():
    from scripts.strata_pin import version_tuple

    for tag, expected in (("0.2.7", (0, 2, 7)), ("v0.2.7", (0, 2, 7)), ("v12.4", (12, 4))):
        assert version_tuple(tag) == expected
    for malformed in ("", "v", "vv1.2", "1..2", "1.2-beta"):
        try:
            version_tuple(malformed)
        except ValueError:
            continue
        raise AssertionError("Accepted a malformed version")


def ci_timeout():
    from scripts import product_checks

    jobs = product_checks.load(ROOT)
    assert jobs["windows"][0]["timeout"] == 120
    assert jobs["windows"][1].get("timeout") is None

    def runner(argv, *, cwd, **options):
        calls.append((argv, cwd, options))
        return SimpleNamespace(returncode=24 if len(calls) == 2 else 0)

    calls = []
    assert product_checks.run("windows", ROOT, runner=runner, which=lambda cmd: cmd) == 24
    assert calls[0][2] == {"timeout": 120}
    assert calls[1][2] == {}
    for invalid in (True, 0, -1, 1.5, "10"):
        with unittest.TestCase().assertRaises(product_checks.ConfigError):
            product_checks._step("windows", 0, {"argv": ["python"], "timeout": invalid})


def env_vars_doc():
    file = ROOT / "scripts/devenv_vars.py"
    original = ROOT.parent / "a/scripts/devenv_vars.py"
    after = ast.parse(file.read_bytes())
    before = ast.parse(original.read_bytes())
    target = next(node for node in after.body if isinstance(node, ast.FunctionDef) and node.name == "get")
    doc = ast.get_docstring(target)
    assert doc is not None
    assert all(term in doc for term in ("DEVENV_", "LSS_", "ConflictError"))
    assert "default" in doc.lower() and "protected" in doc.lower()
    target.body.pop(0)
    assert ast.dump(after) == ast.dump(before)


CHECKS = {
    "version-tests": version_tests,
    "version-function": version_function,
    "ci-timeout": ci_timeout,
    "env-vars-doc": env_vars_doc,
}

if __name__ == "__main__":
    CHECKS[sys.argv[1]]()
