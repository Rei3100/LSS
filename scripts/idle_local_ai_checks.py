"""Deterministic checks for the bundled idle local AI trials."""
from __future__ import annotations

import ast
from datetime import datetime
import importlib.util
from http.client import HTTPException
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen

ROOT = Path.cwd()
JUDGE_UNKNOWN = 4
LLAMA_RELEASES = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
PYPI_AUDIO_SEPARATOR = "https://pypi.org/pypi/audio-separator/json"
HF_WHISPER = "https://huggingface.co/api/models/openai/whisper-large-v3"
NPM_DSH = "https://registry.npmjs.org/@deepseek-ai%2Fdsh"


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


def public_json(url):
    request = Request(url, headers={"User-Agent": "audio-next-research-trials/1.0", "Accept": "application/json"})
    with urlopen(request, timeout=10) as response:
        return json.load(response)


def url_key(value):
    """Ignore URL fragments, default ports and percent-escapes of unreserved characters."""
    if not isinstance(value, str):
        return None
    try:
        parts = urlsplit(value.strip())
        port = parts.port
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None:
        return None

    def normalize(text):
        def replace(match):
            char = chr(int(match[0][1:], 16))
            return char if re.fullmatch(r"[A-Za-z0-9._~-]", char) else match[0].upper()

        return re.sub(r"%[0-9A-Fa-f]{2}", replace, text)

    default_port = 443 if parts.scheme == "https" else 80
    return parts.scheme, parts.hostname, port or default_port, normalize(parts.path or "/"), normalize(parts.query)


def release_tags():
    return [release["tag_name"] for release in public_json(LLAMA_RELEASES)[:10]]


def recent_pypi_versions():
    data = public_json(PYPI_AUDIO_SEPARATOR)
    latest = data["info"]["version"]
    uploads = []
    for version, files in data["releases"].items():
        if version != latest and files:
            published = min(datetime.fromisoformat(file["upload_time_iso_8601"]) for file in files)
            uploads.append((published, version))
    return [latest, *(version for _, version in sorted(uploads, reverse=True)[:2])]


def has_value(answer, values, *, version=False):
    # Accept prose, Markdown, a bare value or a link containing the value; keep a suffix or longer version distinct.
    alternatives = "|".join(re.escape(value) for value in values)
    prefix = "v?" if version else ""
    return re.search(rf"(?<![\w.]){prefix}(?:{alternatives})(?![\w]|[.\-+][\w])", answer, re.IGNORECASE) is not None


def has_license(answer, licenses):
    aliases = {
        "apache-2.0": (r"Apache(?: Software)?(?: Licen[cs]e)?[\s,()-]+(?:v(?:ersion)?\s*)?2(?:\.0)?",),
        "mit": (r"MIT(?: Licen[cs]e)?",),
        "bsd-3-clause": (r"(?:3[- ]Clause BSD|BSD[- ]3[- ]Clause)(?: Licen[cs]e)?",),
    }
    for license_name in licenses:
        forms = (re.escape(license_name), *aliases.get(license_name.casefold(), ()))
        if any(re.search(rf"(?<![\w-])(?:{form})(?![\w-]|\.\d)", answer, re.IGNORECASE) for form in forms):
            return True
    return False


def japanese_summary(answer, sources, tags):
    sentences = re.split(r"[。！？!?]+|\.(?=\s|$)", answer)
    if sum(bool(re.search(r"[ぁ-ゖァ-ヺ一-龯]", sentence)) for sentence in sentences) < 2:
        return False
    for _, host, port, path, _ in sources:
        match = re.fullmatch(r"/ggml-org/llama\.cpp/releases/tag/([^/]+)/?", path)
        if host == "github.com" and port in (80, 443) and match and unquote(match[1]) in tags:
            return True
    return False


def self_setup_verdict(data, fetched):
    if not isinstance(data, dict) or not {"options", "recommendation", "performance_tips", "unknowns"} <= data.keys():
        return 1, "Expected options, recommendation, performance_tips and unknowns"

    cited = set()
    for group, fields in (("options", {"name", "how_it_works", "pros", "cons", "sources"}),
                          ("performance_tips", {"tip", "expected_effect", "sources"})):
        items = data[group]
        if not isinstance(items, list) or not items:
            return 1, f"{group} must be a nonempty list"
        for index, item in enumerate(items, 1):
            if not isinstance(item, dict) or not fields <= item.keys():
                return 1, f"{group} item {index} is missing required fields"
            sources = item["sources"]
            if not isinstance(sources, list) or not all(isinstance(value, str) for value in sources):
                return 1, f"{group} item {index} sources must be a list of URL strings"
            verified = {url_key(value) for value in sources} & fetched
            if not verified:
                return 1, f"{group} item {index} must cite a URL fetched in this run"
            cited.update(verified)
    if len(cited) < 3:
        return 1, "Expected at least three distinct cited URLs fetched in this run"
    return 0, "Claude will review the research content after this automated check."


def research_verdict(kind, data, fetched_urls):
    fetched = {url_key(value) for value in fetched_urls} - {None}
    if kind == "self-setup":
        return self_setup_verdict(data, fetched)

    if not isinstance(data, dict) or not isinstance(data.get("answer"), str) or not data["answer"].strip():
        return 1, "Answer must be a nonempty string"
    citations = data.get("sources")
    if not isinstance(citations, list) or not all(isinstance(value, str) for value in citations):
        return 1, "Sources must be a list of URL strings"
    sources = {url_key(value) for value in citations} & fetched
    if not sources:
        return 1, "No cited source was successfully fetched by dsh in this run"

    answer = data["answer"]
    if kind == "arxiv-roformer":
        correct = re.search(r"(?<![\w.])2309\.02612(?:v[1-9]\d*)?(?![\w]|\.\d)", answer) is not None
        return (0, "") if correct else (1, "Expected arXiv identifier 2309.02612")
    try:
        if kind == "llama-release" or kind == "llama-release-ja":
            accepted = release_tags()
        elif kind == "pypi-audio-separator":
            accepted = recent_pypi_versions()
        elif kind == "hf-whisper-license":
            license_data = public_json(HF_WHISPER)["cardData"]["license"]
            accepted = license_data if isinstance(license_data, list) else [license_data]
        elif kind == "npm-dsh":
            tags = public_json(NPM_DSH)["dist-tags"]
            accepted = [tags[key] for key in ("latest", "next") if key in tags]
        else:
            raise RuntimeError(f"Unknown research judge: {kind}")
        if not accepted or any(not isinstance(value, str) or not value.strip() for value in accepted):
            return JUDGE_UNKNOWN, "Public judge API returned no usable values"
    except (OSError, HTTPException, KeyError, ValueError, TypeError, AttributeError) as exc:
        return JUDGE_UNKNOWN, f"Public judge API unavailable ({type(exc).__name__})"

    if kind == "llama-release-ja":
        correct = japanese_summary(answer, sources, accepted)
        failure = "Expected two Japanese sentences and a fetched GitHub release page among the newest 10"
    elif kind == "hf-whisper-license":
        correct = has_license(answer, accepted)
        failure = f"Expected the HF model card license ({', '.join(accepted)})"
    else:
        correct = has_value(answer, accepted, version=kind in ("pypi-audio-separator", "npm-dsh"))
        failure = f"Expected one of the current public API values ({', '.join(accepted)})"
    return (0, "") if correct else (1, failure)


def research_check(kind, output):
    try:
        data = json.loads(Path(output).read_text(encoding="utf-8-sig"))
        receipt = json.loads(Path("../receipt.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        print("Unable to read the answer JSON or dsh fetch receipt", file=sys.stderr)
        return 1
    code, reason = research_verdict(kind, data, receipt.get("fetched_urls", []))
    if reason:
        print(reason, file=sys.stderr if code else sys.stdout)
    return code


CHECKS = {
    "version-tests": version_tests,
    "version-function": version_function,
    "ci-timeout": ci_timeout,
    "env-vars-doc": env_vars_doc,
}

if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    if sys.argv[1] == "research":
        raise SystemExit(research_check(*sys.argv[2:]))
    CHECKS[sys.argv[1]]()
