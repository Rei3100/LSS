"""Relay Strata's stdio MCP messages while keeping local paths out of tool calls."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import research_privacy


BLOCK_FILE = "mcp-path-blocked"
BLOCK_REASON = "MCP tool call blocked: arguments contained a local path or user name"
POLICY_BLOCK_FILE = "mcp-tool-blocked"
POLICY_BLOCK_REASON = "MCP request blocked by the job's tool allow-list"
AUDIT_FILE = "mcp-search-audit.jsonl"
FETCH_HEADER = re.compile(r"URL: ([^\r\n]+)\r?\nStatus: 2[0-9]{2}(?:\r?\n|\Z)")
NODE_ENV_NAMES = {"SYSTEMROOT", "PATH", "TEMP", "TMP", "USERPROFILE", "APPDATA", "LOCALAPPDATA"}


def node_environment(parent):
    env = {name: value for name, value in parent.items() if name.upper() in NODE_ENV_NAMES}
    return dict(env, MCP_SEARCH_ENGINE="auto", MCP_BROWSER_FETCH="false")


def forward_requests(source, target, send, local_paths, blocked, *, tools=None, on_call=None):
    with target:
        for line in source:
            try:
                message = json.loads(line)
            except ValueError:
                message = None
            # Strata sends one JSON-RPC object per line. Reject other frames so
            # no tool call can reach Node without passing this check.
            if not isinstance(message, dict):
                send(b'{"jsonrpc":"2.0","id":null,"error":{"code":-32600,"message":"Invalid request"}}\n')
                continue
            method = message.get("method")
            reason = None
            if method == "tools/call":
                params = message.get("params")
                arguments = params.get("arguments") if isinstance(params, dict) else None
                if tools is not None and (not isinstance(params, dict) or params.get("name") not in tools
                                          or set(params) != {"name", "arguments"}
                                          or not isinstance(arguments, dict)):
                    reason = POLICY_BLOCK_REASON
                elif research_privacy.has_local_path(arguments, local_paths):
                    blocked.touch()
                    reason = BLOCK_REASON
            elif tools is not None and method not in ("initialize", "notifications/initialized", "ping", "tools/list"):
                reason = POLICY_BLOCK_REASON
            if reason:
                if reason == POLICY_BLOCK_REASON:
                    blocked.with_name(POLICY_BLOCK_FILE).touch()
                if "id" in message:
                    response = {"jsonrpc": "2.0", "id": message["id"], "result": {
                        "isError": True, "content": [{"type": "text", "text": reason}],
                    }}
                    send(json.dumps(response).encode("utf-8") + b"\n")
                continue
            if method == "tools/call" and on_call is not None:
                on_call(message.get("id"), params["name"], arguments)
            target.write(line)
            target.flush()


def filter_tools(line, tools):
    value = json.loads(line)
    result = value.get("result") if isinstance(value, dict) else None
    if isinstance(result, dict) and isinstance(result.get("tools"), list):
        result["tools"] = [tool for tool in result["tools"]
                           if isinstance(tool, dict) and tool.get("name") in tools]
        return json.dumps(value).encode("utf-8") + b"\n"
    return line


def run(config_path):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    local_paths = re.compile(config["path_pattern"], config["path_flags"])
    tools = config.get("tools")
    output = sys.stdout.buffer
    output_lock = threading.Lock()
    audit_lock = threading.Lock()
    pending_fetch = {}

    def append_audit(event):
        with config_path.with_name(AUDIT_FILE).open("a", encoding="utf-8") as log:
            log.write(json.dumps(event) + "\n")

    def on_call(request_id, name, arguments):
        with audit_lock:
            append_audit({"name": "free__" + name})
            if name == "web_fetch" and isinstance(request_id, (str, int)):
                pending_fetch[request_id] = arguments.get("url")

    def on_result(line):
        response = json.loads(line)
        if not isinstance(response, dict) or not isinstance(response.get("id"), (str, int)):
            return
        with audit_lock:
            request_url = pending_fetch.pop(response["id"], None)
            result = response.get("result")
            if not isinstance(request_url, str) or not isinstance(result, dict) or result.get("isError"):
                return
            content = result.get("content")
            if not isinstance(content, list) or not content or not isinstance(content[0], dict):
                return
            text = content[0].get("text")
            header = FETCH_HEADER.match(text) if isinstance(text, str) else None
            if header and header[1] == request_url:
                append_audit({"url": request_url})

    def send(line):
        with output_lock:
            output.write(line)
            output.flush()

    env = node_environment(os.environ)
    if tools is not None:
        scratch = config_path.parent / "free-search"
        scratch.mkdir()
        env.update({key: str(scratch) for key in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP", "TMP")})
    with subprocess.Popen(config["command"], env=env,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as child:
        def relay_requests():
            try:
                forward_requests(sys.stdin.buffer, child.stdin, send, local_paths,
                                 config_path.with_name(BLOCK_FILE), tools=tools,
                                 on_call=on_call if tools is not None else None)
            except OSError:
                # A closed pipe or unwritable marker ends the relay; further
                # tool requests must not be sent after either failure.
                pass

        threading.Thread(target=relay_requests, daemon=True).start()
        try:
            for line in child.stdout:
                if tools is not None:
                    on_result(line)
                send(filter_tools(line, tools) if tools is not None else line)
        finally:
            if child.poll() is None:
                child.terminate()


if __name__ == "__main__":
    run(Path(sys.argv[1]))
