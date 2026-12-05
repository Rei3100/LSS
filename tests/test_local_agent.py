from contextlib import contextmanager, nullcontext
from io import BytesIO
import json
import os
import re
import subprocess
from types import SimpleNamespace

import pytest

from scripts import idle_local_ai, local_agent, local_agent_tools as tools, mcp_guard_proxy, strata_ledger


@pytest.mark.parametrize("path", ["../outside.md", "folder/../../outside.md", r"C:\docs\README.md",
                                 "README.md:stream", "folder./README.md", "NUL.txt"])
def test_file_tool_refuses_paths_outside_roots(tmp_path, path):
    config = tools.policy(read=[tmp_path])
    answer = tools.tool_reply(config, tmp_path, {"name": "read_file", "arguments": {"root": 0, "path": path}})
    assert answer["isError"]
    assert local_agent.audit(tmp_path)[0]["refused"]


def test_file_tool_refuses_hard_links(tmp_path):
    outside = tmp_path / "outside.md"
    outside.write_text("private", encoding="utf-8")
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    os.link(outside, allowed / "README.md")
    answer = tools.tool_reply(tools.policy(read=[allowed]), tmp_path,
                              {"name": "read_file", "arguments": {"root": 0, "path": "README.md"}})
    assert answer["isError"]
    assert "private" not in answer["content"][0]["text"]


def test_file_tool_preserves_utf8_across_reads(tmp_path):
    text = "a" * (tools.READ_BYTES - 1) + "音楽"
    (tmp_path / "README.md").write_text(text, encoding="utf-8")
    roots = tools.policy(read=[tmp_path])["read"]
    first = tools.read_file(roots, 0, "README.md")
    second = tools.read_file(roots, 0, "README.md", first["next_offset"])
    assert first["text"] + second["text"] == text and second["next_offset"] is None


@pytest.mark.parametrize(("name", "args"), [
    ("cmd", ["/c", "anything"]),
    ("git ls-remote", ["file:///tmp/git"]),
    ("git ls-remote", ["https://github.com/owner/repo", "--upload-pack=anything"]),
    ("npm view", ["example", "--userconfig=anything"]),
    ("hf", ["auth", "token"]),
    ("hf", ["download", "owner/repo"]),
    ("pip download", ["example"]),
    ("pip install", ["example==1.0", "--target", "outside"]),
])
def test_command_tool_refuses_unlisted_operations_before_spawn(tmp_path, monkeypatch, name, args):
    write = tmp_path / "out"
    write.mkdir()
    monkeypatch.setattr(tools.subprocess, "run", lambda *a, **kw: pytest.fail("Unexpected command execution"))
    config = tools.policy(commands=tools.COMMANDS, write=write)
    reply = tools.tool_reply(config, tmp_path, {"name": "command", "arguments": {"name": name, "args": args}})
    assert reply["isError"]
    assert local_agent.audit(tmp_path) == [{"name": "local__command", "error": True, "refused": True}]


def test_command_target_is_bound_by_policy_and_download_is_pinned(tmp_path, monkeypatch):
    output = tmp_path / "output folder"
    output.mkdir()
    config = tools.policy(commands=["pip download"], write=output)
    monkeypatch.setenv("PIP_INDEX_URL", "https://unapproved.example")
    monkeypatch.setenv("HF_TOKEN", "test-placeholder")
    seen = []

    def run(argv, **kwargs):
        seen.append(argv)
        assert argv[-4:] == ["--index-url=https://pypi.org/simple/", "--dest", str(output), "demo==1.2"]
        assert "--no-deps" in argv and "--only-binary=:all:" in argv
        assert kwargs["env"]["PIP_CONFIG_FILE"] == os.devnull
        assert "PIP_INDEX_URL" not in kwargs["env"] and "HF_TOKEN" not in kwargs["env"]
        assert kwargs["stdin"] == subprocess.DEVNULL
        kwargs["stdout"].write(b"Downloaded demo")
        (output / "demo-1.2-py3-none-any.whl").touch()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(tools.subprocess, "run", run)
    params = {"name": "command", "arguments": {"name": "pip download", "args": ["demo==1.2"]}}
    first = tools.tool_reply(config, tmp_path, params)
    assert first["isError"] is False, first
    assert json.loads(first["content"][0]["text"])["source"] == "https://pypi.org/project/demo/1.2/"
    assert tools.tool_reply(config, tmp_path, params)["isError"]
    assert len(seen) == 1


def test_local_read_cannot_be_combined_with_external_tools(tmp_path):
    with pytest.raises(ValueError, match="separate jobs"):
        tools.policy(read=[tmp_path], web=True)
    with pytest.raises(ValueError, match="separate jobs"):
        tools.policy(read=[tmp_path], commands=["npm view"])


def test_npm_publish_date_retains_the_timestamp_for_the_returned_version():
    times = {f"1.0.{number}": "2026-01-01T00:00:00.000Z" for number in range(400)}
    times["2.0.0"] = "2026-12-05T00:00:00.000Z"
    times["modified"] = "2026-12-06T00:00:00.000Z"
    output = json.dumps({"version": "2.0.0", "time": times}).encode()
    assert len(output) > tools.READ_BYTES
    assert json.loads(tools.npm_publish_date(output)) == {"version": "2.0.0", "published": times["2.0.0"]}


def test_stdio_server_advertises_and_dispatches_only_permitted_tools(tmp_path):
    (tmp_path / "README.md").write_text("Project information.", encoding="utf-8")
    policy_file = tmp_path / "tools.json"
    local_agent.write_json(policy_file, tools.policy(read=[tmp_path]))
    frames = [
        {"id": 1, "method": "initialize"},
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/list"},
        {"id": 3, "method": "tools/call",
         "params": {"name": "read_file", "arguments": {"root": 0, "path": "README.md"}}},
        {"id": 4, "method": "tools/call",
         "params": {"name": "command", "arguments": {"name": "hf", "args": ["version"]}}},
    ]
    done = subprocess.run([tools.sys.executable, "-I", "-B", tools.__file__, str(policy_file)],
                          input="".join(json.dumps(frame) + "\n" for frame in frames).encode("utf-8"),
                          stdout=subprocess.PIPE, check=True, timeout=10,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    initialize, listed, read, blocked = [json.loads(line)["result"] for line in done.stdout.splitlines()]
    assert initialize["capabilities"] == {"tools": {}}
    assert [entry["name"] for entry in listed["tools"]] == ["read_file"]
    assert json.loads(read["content"][0]["text"])["text"] == "Project information."
    assert blocked["isError"]


def test_free_guard_hides_and_refuses_extra_tools_without_forwarding(tmp_path):
    class Pipe(BytesIO):
        def close(self):
            self.flush()

    def call(identifier, name, args):
        return {"id": identifier, "method": "tools/call", "params": {"name": name, "arguments": args}}

    valid = call(1, "web_search", {"query": "public package"})
    frames = [valid, call(2, "research", {}), call(3, "web_fetch", {"url": "https://example.org/private-owner"})]
    requests = BytesIO("".join(json.dumps(frame) + "\n" for frame in frames).encode())
    forwarded = Pipe()
    responses = []
    mcp_guard_proxy.forward_requests(requests, forwarded, responses.append, re.compile("private-owner"),
                                     tmp_path / mcp_guard_proxy.BLOCK_FILE, tools={"web_search", "web_fetch"})
    assert json.loads(forwarded.getvalue()) == valid
    assert [json.loads(reply)["id"] for reply in responses] == [2, 3]
    assert (tmp_path / mcp_guard_proxy.POLICY_BLOCK_FILE).exists()
    assert (tmp_path / mcp_guard_proxy.BLOCK_FILE).exists()
    listed = b'{"result":{"tools":[{"name":"research"},{"name":"web_search"}]}}\n'
    emitted = mcp_guard_proxy.filter_tools(listed, {"web_search"})
    assert json.loads(emitted)["result"]["tools"] == [{"name": "web_search"}]


def test_strata_completion_uses_mcp_and_records_verified_fetch(tmp_path):
    url = "https://example.org/docs"

    @contextmanager
    def open_session(work, profile, config):
        assert config["web"] and not config["read"]

        def complete(endpoint, messages, schema, *, max_tokens, extra):
            assert endpoint == "http://127.0.0.1:1/v1" and schema is None
            assert extra == {"temperature": 0, "strata_mcp": True, "stream": False}
            events = [
                {"event": "call", "name": "free__web_fetch", "id": "a", "arguments": {"url": url}},
                {"event": "result", "id": "a", "ok": True, "text": f"URL: {url}\nStatus: 200\n\nText"},
                {"event": "call", "name": "free__web_fetch", "id": "b", "arguments": {"url": url + "/other"}},
                {"event": "result", "id": "b", "ok": False, "text": ""},
            ]
            choice = {"finish_reason": "stop", "message": {"strata_mcp": events}}
            return SimpleNamespace(text="Local answer", raw={"choices": [choice]}, usage={"total_tokens": 18})

        yield "strata@0.1.73", "test-model", "http://127.0.0.1:1/v1", complete, {"temperature": 0}

    record = local_agent.run_task(tmp_path, "Read public docs", tools.policy(web=True), "general",
                                  open_session=open_session)
    assert record["answer"] == "Local answer" and record["reason"] is None
    assert record["tool_calls"] == {"free__web_fetch": 2}
    assert record["fetched_urls"] == [url]
    assert record["model"] == "test-model" and record["tokens"] == 18 and record["seconds"] >= 0


def test_cli_persists_answer_and_sources_in_ledger(tmp_path, monkeypatch, capsys):
    ledger = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(local_agent, "WindowsMutexLease",
                        lambda: SimpleNamespace(acquire=lambda *a, **kw: nullcontext()))

    def run_owned(args, *rest, **kwargs):
        work = local_agent.Path(args[-1])
        request = json.loads((work / "request.json").read_text(encoding="utf-8"))
        assert request["policy"]["read"] == [str(tmp_path)]
        local_agent.write_json(work / "result.json", {"answer": "Local answer", "tool_calls": {"local__read_file": 1},
                                                     "read_sources": ["read:0/README.md"], "fetched_urls": [],
                                                     "model": "test-model"})
        return 0

    monkeypatch.setattr(idle_local_ai, "run_owned", run_owned)
    assert local_agent.run_cli("Read the README", tools.policy(read=[tmp_path]), "general", ledger=ledger) == 0
    row, = strata_ledger._rows(ledger)
    assert capsys.readouterr().out.strip() == row["answer"] == "Local answer"
    assert row["read_sources"] == ["read:0/README.md"] and row["status"] == "COMPLETED"
    assert row["tool_calls"] == {"local__read_file": 1} and row["seconds"] >= 0 and row["model"] == "test-model"
    assert strata_ledger.verdict(local_agent.KIND, ledger=ledger)["finished"] == 0


def test_operational_trial_provides_input_only_through_file_tool(tmp_path):
    jobs = json.loads(idle_local_ai.SEEDS.read_text(encoding="utf-8"))
    trials = [idle_local_ai.validate(job) for job in jobs if job["kind"] == local_agent.KIND]
    assert len(trials) == 2
    for trial in trials:
        work = tmp_path / trial["id"]
        work.mkdir()
        assert idle_local_ai.copy_inputs(trial, work, idle_local_ai.ROOT) == []
        allowed = work / "copy"
        assert [p.relative_to(allowed).as_posix() for p in allowed.rglob("*") if p.is_file()] == trial["input"]["files"]
        assert "const" in trial["check"]["schema"]
