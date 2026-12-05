"""Deterministic checks for the bundled idle local AI trials."""
from __future__ import annotations

import ast
import importlib.util
from http.client import HTTPException
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.parse import quote, unquote, urlsplit
from urllib.request import Request, urlopen

ROOT = Path.cwd()
JUDGE_UNKNOWN = 4
LLAMA_RELEASES = "https://api.github.com/repos/ggml-org/llama.cpp/releases"
PYPI_AUDIO_SEPARATOR = "https://pypi.org/pypi/audio-separator/json"
HF_WHISPER = "https://huggingface.co/api/models/openai/whisper-large-v3"
NPM_DSH = "https://registry.npmjs.org/@deepseek-ai%2Fdsh"
PUBLIC_API_ERRORS = (OSError, HTTPException, KeyError, ValueError, TypeError, AttributeError)
GITHUB_LATEST = (f"{LLAMA_RELEASES}/latest", ("tag_name",))
LATEST_VERSION_APIS = {
    "llama-release": GITHUB_LATEST,
    "llama-release-ja": GITHUB_LATEST,
    "pypi-audio-separator": (PYPI_AUDIO_SEPARATOR, ("info", "version")),
    "npm-dsh": (NPM_DSH, ("dist-tags", "latest")),
}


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
    return (parts.scheme, parts.hostname, default_port if port is None else port,
            normalize(parts.path or "/"), normalize(parts.query))


def latest_version(kind):
    url, keys = LATEST_VERSION_APIS[kind]
    try:
        value = public_json(url)
        for key in keys:
            value = value[key]
    except PUBLIC_API_ERRORS:
        return None
    return value.strip() if isinstance(value, str) and value.strip() else None


VERSION_SOURCE_HOSTS = {"llama-release": ("github.com",), "pypi-audio-separator": ("pypi.org",),
                        "npm-dsh": ("www.npmjs.com", "npmjs.com")}
VERSION_SOURCE_PATHS = {"llama-release": "/ggml-org/llama.cpp", "pypi-audio-separator": "/project/audio-separator",
                        "npm-dsh": "/package/@deepseek-ai/dsh"}


def normalized_version(value, strip_v=True):
    # A Git release tag is compared exactly (b101 and B101 are different refs); package versions ignore case
    # and one leading v.
    value = value.strip()
    return value.casefold().removeprefix("v") if strip_v else value


def has_license(answer, licenses):
    aliases = {
        "apache-2.0": (r"Apache(?: Software)?(?: Licen[cs]e)?[\s,()-]+(?:v(?:ersion)?\s*)?2(?:\.0)?",),
        "mit": (r"MIT(?: Licen[cs]e)?",),
        "bsd-3-clause": (r"(?:3[- ]Clause BSD|BSD[- ]3[- ]Clause)(?: Licen[cs]e)?",),
    }
    answer = answer.strip().removeprefix("`").removesuffix("`").strip().casefold()
    for license_name in licenses:
        forms = (re.escape(license_name), *aliases.get(license_name.casefold(), ()))
        if any(re.fullmatch(form, answer, re.IGNORECASE) for form in forms):
            return True
    return False


def arxiv_identifier(answer):
    answer = re.sub(r"^arxiv:\s*", "", answer.strip().casefold())
    match = re.fullmatch(r"(?:https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/)?"
                         r"(\d{4}\.\d{4,5})(?:v[1-9]\d*)?(?:\.pdf)?", answer)
    return match[1] if match else None


def release_identifiers(text):
    # Headings such as "What's Changed" name sections, not changes.
    text = re.sub(r"^[ \t]*#{1,6}[ \t][^\r\n]*", " ", text, flags=re.MULTILINE)
    text = re.sub(r"\]\((?:[^()]|\([^()]*\))*\)|\]\[[^\]\r\n]*\]|^\s*\[[^\]\r\n]+\]:[^\r\n]*",
                  " ", text, flags=re.MULTILINE)
    text = re.sub(r"https?://[^\s<>]+", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"(?<![A-Za-z0-9_])(?:https?|github|com|releases?|commit|ggml-org|llama\.cpp|"
                  r"full\s+changelog|assets)(?![A-Za-z0-9_])", " ", text, flags=re.IGNORECASE)
    return set(re.findall(r"#[0-9]+(?![A-Za-z0-9_])|(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]{4,}", text))


def japanese_summary(answer, sources, tags):
    sentences = re.split(r"[。！？!?]+|\.(?=\s|$)", answer)
    if sum(bool(re.search(r"[ぁ-ゖァ-ヺ一-龯]", sentence)) for sentence in sentences) < 2:
        return False
    identifiers = release_identifiers(answer)
    cited_tags = set()
    for _, host, port, path, _ in sources:
        match = re.fullmatch(r"/ggml-org/llama\.cpp/releases/tag/([^/]+)/?", path)
        if host == "github.com" and port in (80, 443) and match:
            cited_tags.add(unquote(match[1]))
    for tag in tags:
        if tag in cited_tags and identifiers:
            notes = public_json(f"{LLAMA_RELEASES}/tags/{quote(tag, safe='')}").get("body") or ""
            if identifiers & release_identifiers(notes):
                return True
    return False


def verified_source_keys(citations, fetched, exact_urls):
    if exact_urls:
        return {url_key(value) for value in citations if value in fetched} - {None}
    return {url_key(value) for value in citations} & fetched


def self_setup_verdict(data, fetched, *, exact_urls=False):
    if not isinstance(data, dict) or not {"options", "recommendation", "performance_tips", "unknowns"} <= data.keys():
        return 1, "Expected options, recommendation, performance_tips and unknowns"

    def nonempty_text(value):
        return isinstance(value, str) and bool(value.strip())

    if not nonempty_text(data["recommendation"]):
        return 1, "recommendation must be nonempty text"

    def distinct_texts(items, field):
        return {" ".join(item[field].casefold().split()) for item in items}

    cited = set()
    for group, minimum, fields in (("options", 3, ("name", "how_it_works", "pros", "cons")),
                                   ("performance_tips", 2, ("tip", "expected_effect"))):
        items = data[group]
        if not isinstance(items, list) or len(items) < minimum:
            return 1, f"{group} must contain at least {minimum} items"
        for index, item in enumerate(items, 1):
            if not isinstance(item, dict) or not {*fields, "sources"} <= item.keys():
                return 1, f"{group} item {index} is missing required fields"
            for field in fields:
                value = item[field]
                if field in ("pros", "cons") and isinstance(value, list):
                    valid = bool(value) and all(nonempty_text(entry) for entry in value)
                else:
                    valid = nonempty_text(value)
                if not valid:
                    return 1, f"{group} item {index} {field} must be nonempty"
            sources = item["sources"]
            if not isinstance(sources, list) or not sources or not all(nonempty_text(value) for value in sources):
                return 1, f"{group} item {index} sources must be a nonempty list of URL strings"
            verified = verified_source_keys(sources, fetched, exact_urls)
            if not verified:
                return 1, f"{group} item {index} must cite a URL recorded by a research tool in this run"
            cited.update(verified)
    options = data["options"]
    descriptions = distinct_texts(options, "how_it_works")
    if len(distinct_texts(options, "name")) != len(options) or len(descriptions) != len(options):
        return 1, "Options must have distinct name and how_it_works texts"
    if not any(re.search(r"\b(?:dsh|deepseek harness)\b", text) for text in descriptions):
        return 1, "At least one how_it_works text must mention dsh or DeepSeek Harness"
    if not any(re.search(r"\bmcp\b", text) for text in descriptions):
        return 1, "At least one how_it_works text must mention MCP"
    tips = data["performance_tips"]
    if len(distinct_texts(tips, "tip")) != len(tips):
        return 1, "Performance tips must have distinct tip texts"
    if len(cited) < 3 or len({host for _, host, _, _, _ in cited}) < 2:
        return 1, "Expected at least three distinct cited URLs recorded by research tools in this run from at least two hosts"
    return 0, "Claude will review the research content after this automated check."


OPEN_FINDINGS = (2, 8)
OPEN_FOLLOW_UPS = 5


def open_verdict(data, fetched, *, exact_urls):
    """Form check for open research: every finding cites a page read in this run."""
    def text(value):
        return isinstance(value, str) and bool(value.strip())

    if not isinstance(data, dict) or not text(data.get("summary")):
        return 1, "summary must be a nonempty string"
    findings = data.get("findings")
    low, high = OPEN_FINDINGS
    if not isinstance(findings, list) or not low <= len(findings) <= high:
        return 1, f"findings must contain {low} to {high} items"
    cited = set()
    for index, item in enumerate(findings, 1):
        if not isinstance(item, dict) or not text(item.get("claim")):
            return 1, f"finding {index} needs a nonempty claim"
        sources = item.get("sources")
        if not isinstance(sources, list) or not sources or not all(text(value) for value in sources):
            return 1, f"finding {index} sources must be a nonempty list of URL strings"
        verified = verified_source_keys(sources, fetched, exact_urls)
        if not verified:
            return 1, f"finding {index} must cite a URL read by a research tool in this run"
        cited.update(verified)
    if len({" ".join(item["claim"].casefold().split()) for item in findings}) != len(findings):
        return 1, "findings must have distinct claims"
    if len(cited) < 2:
        return 1, "Expected at least two distinct cited URLs read in this run"
    follow_ups = data.get("follow_up_topics", [])
    if not isinstance(follow_ups, list) or len(follow_ups) > OPEN_FOLLOW_UPS or not all(text(t) for t in follow_ups):
        return 1, f"follow_up_topics must be a list of at most {OPEN_FOLLOW_UPS} nonempty strings"
    return 0, "PASS by form; Claude reviews the findings."


def research_verdict(kind, data, fetched_urls, *, latest_at_start=None, exact_urls=False):
    fetched = ({value for value in fetched_urls if isinstance(value, str)} if exact_urls
               else {url_key(value) for value in fetched_urls} - {None})
    if kind == "self-setup":
        return self_setup_verdict(data, fetched, exact_urls=exact_urls)
    if kind == "open":
        return open_verdict(data, fetched, exact_urls=exact_urls)

    if not isinstance(data, dict) or not isinstance(data.get("answer"), str) or not data["answer"].strip():
        return 1, "Answer must be a nonempty string"
    citations = data.get("sources")
    if not isinstance(citations, list) or not all(isinstance(value, str) for value in citations):
        return 1, "Sources must be a list of URL strings"
    sources = verified_source_keys(citations, fetched, exact_urls)
    if not sources:
        return 1, "No cited URL was recorded by a successful research tool in this run"

    answer = data["answer"]
    if kind == "arxiv-roformer":
        if not any("2309.02612" in unquote(f"{path}?{query}") for _, _, _, path, query in sources):
            return 1, "Expected a citation URL containing 2309.02612"
        correct = arxiv_identifier(answer) == "2309.02612"
        return (0, "") if correct else (1, "Expected arXiv identifier 2309.02612")

    if kind in LATEST_VERSION_APIS:
        current = latest_version(kind)
        accepted = tuple(dict.fromkeys(value.strip() for value in (current, latest_at_start)
                                       if isinstance(value, str) and value.strip()))
        if not accepted:
            return JUDGE_UNKNOWN, "Public judge API unavailable at run start and at judgment"
        if kind != "llama-release-ja":
            # Whole path segments: /project/audio-separator-extra is another package.
            target = VERSION_SOURCE_PATHS[kind]
            if not any(host in VERSION_SOURCE_HOSTS[kind]
                       and (path.casefold().rstrip("/") + "/").startswith(target + "/")  # raw path: %2F stays inside a segment
                       for _, host, _, path, _ in sources):
                return 1, "Expected a citation on the release or package page"
            strip_v = kind != "llama-release"
            if normalized_version(answer, strip_v) in {normalized_version(value, strip_v) for value in accepted}:
                return 0, ""
            return 1, f"Expected one of the public API values ({', '.join(accepted)})"
        try:
            correct = japanese_summary(answer, sources, accepted)
        except PUBLIC_API_ERRORS as exc:
            return JUDGE_UNKNOWN, f"Public judge API unavailable ({type(exc).__name__})"
        failure = "Expected two Japanese sentences naming a change in the notes of the cited release tag"
        # The judge cannot tell whether the summary agrees with the notes; Claude reads passing summaries.
        return (0, "PASS by form; Claude reviews whether the summary agrees with the notes") if correct else (1, failure)

    if kind != "hf-whisper-license":
        raise RuntimeError(f"Unknown research judge: {kind}")
    if not any("openai/whisper-large-v3" in unquote(f"{path}?{query}") for _, _, _, path, query in sources):
        return 1, "Expected a citation URL containing openai/whisper-large-v3"
    try:
        license_data = public_json(HF_WHISPER)["cardData"]["license"]
        accepted = license_data if isinstance(license_data, list) else [license_data]
        if not accepted or any(not isinstance(value, str) or not value.strip() for value in accepted):
            return JUDGE_UNKNOWN, "Public judge API returned no usable values"
    except PUBLIC_API_ERRORS as exc:
        return JUDGE_UNKNOWN, f"Public judge API unavailable ({type(exc).__name__})"

    if has_license(answer, accepted):
        return 0, ""
    return 1, f"Expected the HF model card license ({', '.join(accepted)})"


# Models often wrap the JSON answer in a Markdown code fence although asked for JSON only.
BLOCK = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n?```", re.DOTALL | re.IGNORECASE)


def answer_json(text):
    """The answer JSON, also when wrapped in a code fence or preceded by a sentence of the model's own."""
    try:
        return json.loads(text)
    except ValueError:
        pass
    for block in reversed(BLOCK.findall(text)):
        try:
            return json.loads(block)
        except ValueError:
            continue
    start = text.find("{")
    if start < 0:
        raise ValueError("No JSON object in the answer")
    value, _ = json.JSONDecoder().raw_decode(text[start:])
    return value


def research_check(kind, output):
    try:
        data = answer_json(Path(output).read_text(encoding="utf-8-sig"))
        receipt = json.loads(Path("../receipt.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        print("Unable to read the answer JSON or research receipt", file=sys.stderr)
        return 1
    latest_at_start = receipt.get("latest_at_start")
    if kind == "npm-dsh" and "latest_at_start" not in receipt:
        latest_at_start = receipt.get("npm_latest_at_start")
    source_urls = receipt.get("fetched_urls", [])
    engine = receipt.get("engine")
    exact_urls = receipt.get("exact_source_urls") is True or (
        isinstance(engine, str) and engine.split("@", 1)[0] == "strata-mcp"
    )
    code, reason = research_verdict(kind, data, source_urls, latest_at_start=latest_at_start, exact_urls=exact_urls)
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
