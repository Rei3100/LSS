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
from urllib.error import HTTPError
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen

ROOT = Path.cwd()
JUDGE_UNKNOWN = 4
LLAMA_RELEASES = "https://api.github.com/repos/ggml-org/llama.cpp/releases"
RELEASE_PAGE_SIZE = 100
PYPI_AUDIO_SEPARATOR = "https://pypi.org/pypi/audio-separator/json"
HF_WHISPER = "https://huggingface.co/api/models/openai/whisper-large-v3"
NPM_DSH = "https://registry.npmjs.org/@deepseek-ai%2Fdsh"
PUBLIC_API_ERRORS = (OSError, HTTPException, KeyError, ValueError, TypeError, AttributeError)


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


def publication_time(value):
    published = datetime.fromisoformat(value)
    if published.utcoffset() is None:
        raise ValueError("Expected a timestamp with a timezone")
    return published


def versions_during_run(published, started):
    ordered = sorted(published, key=published.__getitem__, reverse=True)
    in_run = [version for version in ordered if published[version] > started]
    at_start = next((version for version in ordered if published[version] <= started), None)
    return [*in_run, at_start] if at_start is not None else in_run


def llama_releases(started):
    try:
        latest = public_json(f"{LLAMA_RELEASES}/latest")
    except HTTPError as exc:
        if exc.code != 404:
            raise
        latest = None

    latest_tag = latest["tag_name"] if latest else None
    published = {}
    notes = {}

    def include(release):
        tag = release["tag_name"]
        if release["draft"] or (release["prerelease"] and tag != latest_tag):
            return None
        timestamp = publication_time(release["published_at"])
        published[tag] = timestamp
        notes[tag] = release.get("body") or ""
        return timestamp

    if latest:
        include(latest)
    page = 1
    while True:
        releases = public_json(f"{LLAMA_RELEASES}?per_page={RELEASE_PAGE_SIZE}&page={page}")
        times = [time for release in releases if (time := include(release)) is not None]
        # A page of eligible releases on the start side covers the boundary. Do not stop
        # at a single older entry, since publication can lag the creation of a release.
        if len(releases) < RELEASE_PAGE_SIZE or (times and max(times) <= started):
            break
        page += 1
    return {tag: notes[tag] for tag in versions_during_run(published, started)}


def pypi_versions(started):
    releases = public_json(PYPI_AUDIO_SEPARATOR)["releases"]
    published = {version: min(publication_time(file["upload_time_iso_8601"]) for file in files)
                 for version, files in releases.items() if files}
    return versions_during_run(published, started)


def npm_latest_at_start():
    try:
        latest = public_json(NPM_DSH)["dist-tags"]["latest"]
    except PUBLIC_API_ERRORS:
        return None
    return latest if isinstance(latest, str) and latest.strip() else None


def npm_versions(started, at_start=None):
    data = public_json(NPM_DSH)
    latest = data["dist-tags"]["latest"]
    latest_time = publication_time(data["time"][latest])
    if latest_time <= started:
        return [at_start or latest]
    # npm has no dist-tag history in the packument. Preserve the tag observed at
    # startup even if it pointed to a prerelease, or was moved after startup.
    published = {latest: latest_time}
    for version, value in data["time"].items():
        if re.fullmatch(r"\d+\.\d+\.\d+(?:\+[\w.-]+)?", version):
            timestamp = publication_time(value)
            if started < timestamp <= latest_time:
                published[version] = timestamp
    during = versions_during_run(published, started)
    return [*during, at_start] if at_start else during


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
    return set(re.findall(r"#[0-9]+(?![A-Za-z0-9_])|(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]{4,}", text))


def japanese_summary(answer, sources, releases):
    sentences = re.split(r"[。！？!?]+|\.(?=\s|$)", answer)
    if sum(bool(re.search(r"[ぁ-ゖァ-ヺ一-龯]", sentence)) for sentence in sentences) < 2:
        return False
    identifiers = release_identifiers(answer)
    for _, host, port, path, _ in sources:
        match = re.fullmatch(r"/ggml-org/llama\.cpp/releases/tag/([^/]+)/?", path)
        if host == "github.com" and port in (80, 443) and match:
            notes = releases.get(unquote(match[1]), "")
            if identifiers & release_identifiers(notes):
                return True
    return False


def self_setup_verdict(data, fetched):
    if not isinstance(data, dict) or not {"options", "recommendation", "performance_tips", "unknowns"} <= data.keys():
        return 1, "Expected options, recommendation, performance_tips and unknowns"

    def nonempty_text(value):
        return isinstance(value, str) and bool(value.strip())

    if not nonempty_text(data["recommendation"]):
        return 1, "recommendation must be nonempty text"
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
            verified = {url_key(value) for value in sources} & fetched
            if not verified:
                return 1, f"{group} item {index} must cite a URL fetched in this run"
            cited.update(verified)
    if len(cited) < 3:
        return 1, "Expected at least three distinct cited URLs fetched in this run"
    return 0, "Claude will review the research content after this automated check."


def research_verdict(kind, data, fetched_urls, run_started_at=None, *, npm_at_start=None):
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
        correct = arxiv_identifier(answer) == "2309.02612"
        return (0, "") if correct else (1, "Expected arXiv identifier 2309.02612")
    try:
        if kind in ("llama-release", "llama-release-ja"):
            releases = llama_releases(publication_time(run_started_at))
            accepted = list(releases)
        elif kind == "pypi-audio-separator":
            accepted = pypi_versions(publication_time(run_started_at))
        elif kind == "hf-whisper-license":
            license_data = public_json(HF_WHISPER)["cardData"]["license"]
            accepted = license_data if isinstance(license_data, list) else [license_data]
        elif kind == "npm-dsh":
            accepted = npm_versions(publication_time(run_started_at), npm_at_start)
        else:
            raise RuntimeError(f"Unknown research judge: {kind}")
        if not accepted or any(not isinstance(value, str) or not value.strip() for value in accepted):
            return JUDGE_UNKNOWN, "Public judge API returned no usable values"
    except PUBLIC_API_ERRORS as exc:
        return JUDGE_UNKNOWN, f"Public judge API unavailable ({type(exc).__name__})"

    if kind == "llama-release-ja":
        correct = japanese_summary(answer, sources, releases)
        failure = "Expected two Japanese sentences naming a change in the notes of the fetched release tag"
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
    if kind == "npm-dsh" and "npm_latest_at_start" in receipt and receipt["npm_latest_at_start"] is None:
        print("Public judge API unavailable when recording the npm latest dist-tag at run start", file=sys.stderr)
        return JUDGE_UNKNOWN
    code, reason = research_verdict(kind, data, receipt.get("fetched_urls", []), receipt.get("run_started_at"),
                                    npm_at_start=receipt.get("npm_latest_at_start"))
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
