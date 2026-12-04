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
from scripts import dsh_local


BLOCK_FILE = "mcp-path-blocked"
BLOCK_REASON = "MCP tool call blocked: arguments contained a local path or user name"
NODE_ENV_NAMES = {"SYSTEMROOT", "PATH", "TEMP", "TMP", "USERPROFILE", "APPDATA", "LOCALAPPDATA"}


def node_environment(parent):
    env = {name: value for name, value in parent.items() if name.upper() in NODE_ENV_NAMES}
    return dict(env, MCP_SEARCH_ENGINE="auto", MCP_BROWSER_FETCH="false")


def forward_requests(source, target, send, local_paths, blocked):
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
            if message.get("method") == "tools/call":
                params = message.get("params")
                arguments = params.get("arguments") if isinstance(params, dict) else None
                if dsh_local.has_local_path(arguments, local_paths):
                    blocked.touch()
                    if "id" in message:
                        response = {"jsonrpc": "2.0", "id": message["id"], "result": {
                            "isError": True, "content": [{"type": "text", "text": BLOCK_REASON}],
                        }}
                        send(json.dumps(response).encode("utf-8") + b"\n")
                    continue
            target.write(line)
            target.flush()


def run(config_path):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    local_paths = re.compile(config["path_pattern"], config["path_flags"])
    output = sys.stdout.buffer
    output_lock = threading.Lock()

    def send(line):
        with output_lock:
            output.write(line)
            output.flush()

    with subprocess.Popen(config["command"], env=node_environment(os.environ),
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as child:
        def relay_requests():
            try:
                forward_requests(sys.stdin.buffer, child.stdin, send, local_paths,
                                 config_path.with_name(BLOCK_FILE))
            except OSError:
                # A closed pipe or unwritable marker ends the relay; further
                # tool requests must not be sent after either failure.
                pass

        threading.Thread(target=relay_requests, daemon=True).start()
        try:
            for line in child.stdout:
                send(line)
        finally:
            if child.poll() is None:
                child.terminate()


if __name__ == "__main__":
    run(Path(sys.argv[1]))
