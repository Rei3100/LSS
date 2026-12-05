import json

import pytest

from scripts import idle_local_ai as subject


def edit_job():
    return {"id": "dev-edit", "kind": "multi-file-change", "engine": "strata", "model": "coder", "edit": True,
            "input": {"prompt": "Change the greeting.", "files": ["pkg/big.py"]},
            "outputs": ["pkg/big.py", "pkg/new.py"], "check": {"argv": ["check"]}}


@pytest.fixture
def work(tmp_path):
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "big.py").write_bytes(b"def greet():\r\n    return 'hi'\r\n\r\ndef other():\r\n    return 1\r\n")
    folder = tmp_path / "work"
    folder.mkdir()
    messages = subject.copy_inputs(edit_job(), folder, repo)
    assert "search text" in messages[0]["content"]
    return folder


def reply(*edits):
    return json.dumps({"edits": [dict(zip(("file", "search", "replace"), edit)) for edit in edits]})


def test_edits_change_only_the_matched_text_and_keep_line_endings(work):
    files = subject.apply_edits(work, edit_job()["outputs"], reply(
        ("pkg/big.py", "return 'hi'", "return 'hello'"), ("pkg/new.py", "", "X = 1\n")))
    subject.write_candidate(work, edit_job()["outputs"], files)
    assert (work / "copy" / "pkg" / "big.py").read_bytes() == (
        b"def greet():\r\n    return 'hello'\r\n\r\ndef other():\r\n    return 1\r\n")
    assert (work / "copy" / "pkg" / "new.py").read_text(encoding="utf-8") == "X = 1\n"
    assert "return 'hello'" in (work / "candidate.patch").read_text(encoding="utf-8")


def test_a_multi_line_search_matches_across_crlf(work):
    files = json.loads(subject.apply_edits(work, edit_job()["outputs"], reply(
        ("pkg/big.py", "def other():\n    return 1", "def other():\n    return 2"), ("pkg/new.py", "", ""))))
    assert files["files"]["pkg/big.py"].endswith("return 2\n")


@pytest.mark.parametrize("edits", [
    [("pkg/big.py", "missing text", "x"), ("pkg/new.py", "", "")],
    [("pkg/big.py", "return", "x"), ("pkg/new.py", "", "")],
    [("pkg/big.py", "", "replace an existing file")],
    [("pkg/big.py", "return 'hi'", "x")],
    [("pkg/other.py", "", "x"), ("pkg/new.py", "", "")],
])
def test_ambiguous_missing_or_undeclared_edits_are_rejected(work, edits):
    with pytest.raises((ValueError, KeyError)):
        subject.apply_edits(work, edit_job()["outputs"], reply(*edits))


def test_edit_is_only_for_drafting_jobs():
    subject.validate(edit_job())
    with pytest.raises(ValueError, match="edit"):
        subject.validate(dict(edit_job(), edit="yes"))
    schema = subject.edit_schema(["a.py"])
    assert schema["properties"]["edits"]["items"]["properties"]["file"]["enum"] == ["a.py"]
