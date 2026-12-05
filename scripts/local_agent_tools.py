"""The stdio MCP server for one local agent job's file and command permissions."""
from __future__ import annotations

import codecs
import json
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import stat
import subprocess
import sys
from urllib.parse import quote

COMMANDS = ("git ls-remote", "hf", "npm view", "pip download", "pip install")
WRITING = {"pip download", "pip install"}
REPO = r"[A-Za-z0-9][A-Za-z0-9_-]*(?:\.[A-Za-z0-9_-]+)*/[A-Za-z0-9][A-Za-z0-9_-]*(?:\.[A-Za-z0-9_-]+)*"
PACKAGE = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}"
VERSION = r"[0-9][A-Za-z0-9.+!-]{0,63}"
READ_BYTES = 8_000


def ordinary_path(path):
    """Check every existing component before passing a path to another program."""
    for part in (*reversed(path.parents), path):
        info = part.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("Links and reparse points are outside the job's permissions")
    return info


def directory(path):
    path = Path(os.path.abspath(path))
    if not stat.S_ISDIR(ordinary_path(path).st_mode):
        raise ValueError("A permitted directory must already exist")
    return path


def policy(read=(), commands=(), write=None, web=False):
    commands = sorted(set(commands))
    if set(commands) - set(COMMANDS):
        raise ValueError("Unknown command permission")
    if read and (web or commands):
        raise ValueError("File reading and external tools need separate jobs")
    if bool(set(commands) & WRITING) != (write is not None):
        raise ValueError("pip download and pip install require --allow-write with an existing empty directory")
    destination = directory(write) if write is not None else None
    if destination is not None and any(destination.iterdir()):
        raise ValueError("The permitted destination must be empty")
    return {"read": [str(directory(root)) for root in read], "commands": commands,
            "write": str(destination) if destination is not None else None, "web": web}


def read_file(roots, root, path, offset=0):
    if type(root) is not int or not 0 <= root < len(roots):
        raise ValueError("The read root is outside the job's permissions")
    if not isinstance(path, str) or len(path) > 1024:
        raise ValueError("Use a relative file path")
    parts = path.replace("\\", "/").split("/")
    if any(not part or part in (".", "..") or part.endswith((" ", ".")) or PureWindowsPath(part).is_reserved()
           or re.search(r'[<>:"|?*\x00-\x1f]', part) for part in parts):
        raise ValueError("Use an ordinary relative file path inside the permitted root")
    file = Path(roots[root]).joinpath(*parts)
    info = ordinary_path(file)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("Only regular, independently linked text files can be read")
    if type(offset) is not int or not 0 <= offset <= info.st_size:
        raise ValueError("The byte offset is outside the file")
    with file.open("rb") as stream:
        stream.seek(offset)
        chunk = stream.read(READ_BYTES + 1)
    if b"\0" in chunk:
        raise ValueError("Only text files can be read")
    data = chunk[:READ_BYTES]
    encoding = "utf-8-sig" if offset == 0 else "utf-8"
    decoder = codecs.getincrementaldecoder(encoding)(errors="replace")
    more = len(chunk) > READ_BYTES
    text = decoder.decode(data, final=not more)
    next_offset = offset + len(data) - len(decoder.getstate()[0]) if more else None
    source = f"read:{root}/{'/'.join(parts)}"
    return {"source": source, "next_offset": next_offset, "text": text}


def executable(name):
    found = shutil.which(name + ".exe" if os.name == "nt" else name)
    if not found:
        raise ValueError(f"Required executable is unavailable: {name}")
    return str(Path(found).resolve())


def command_line(name, args, destination):
    """Accept the documented argument forms and construct all executable flags."""
    if not isinstance(args, list) or not all(isinstance(arg, str) and len(arg) <= 256 for arg in args):
        raise ValueError("Command arguments must be short strings in an array")
    if name == "git ls-remote" and len(args) == 1 and re.fullmatch(rf"https://(?:github\.com|huggingface\.co)/{REPO}", args[0]):
        return [executable("git"), "-c", "protocol.allow=never", "-c", "protocol.https.allow=always",
                "-c", "http.followRedirects=false", "-c", "credential.helper=",
                "ls-remote", "--tags", "--refs", "--", args[0]], args[0]
    if name == "hf":
        if args == ["version"]:
            return [executable("hf"), "version"], None
        if len(args) == 3 and args[:2] in (["models", "info"], ["models", "card"]) and re.fullmatch(REPO, args[2]):
            output = ["--format", "json"] if args[1] == "info" else ["--text"]
            return [executable("hf"), *args, *output], "https://huggingface.co/" + args[2]
        if len(args) == 3 and args[:2] == ["models", "list"] and re.fullmatch(PACKAGE, args[2]):
            return [executable("hf"), "models", "list", "--author", args[2], "--limit", "10",
                    "--format", "json"], "https://huggingface.co/api/models?author=" + quote(args[2])
    if name == "npm view" and 1 <= len(args) <= 4 and re.fullmatch(
        rf"(?:@{PACKAGE}/)?{PACKAGE}(?:@(?:latest|{VERSION}))?", args[0]
    ) and set(args[1:]) <= {"version", "versions", "time", "dist-tags"}:
        node = Path(executable("node"))
        entry = (node.with_name("node_modules") / "npm/bin/npm-cli.js" if os.name == "nt"
                 else Path(executable("npm")))
        if not entry.is_file():
            raise ValueError("The npm CLI entry point is unavailable")
        selector = args[0]
        package = selector[:selector.rfind("@")] if selector.rfind("@") > 0 else selector
        return [str(node), str(entry), "view", "--json", "--registry=https://registry.npmjs.org/",
                f"--userconfig={os.devnull}", f"--globalconfig={os.devnull}",
                *args, *([] if len(args) > 1 else ["version"])], "https://registry.npmjs.org/" + quote(package, safe="@")
    if name in WRITING and len(args) == 1 and re.fullmatch(rf"{PACKAGE}=={VERSION}", args[0]):
        action = name.split()[1]
        target = ["--dest"] if action == "download" else ["--no-compile", "--target"]
        return [sys.executable, "-I", "-B", "-m", "pip", "--isolated", "--disable-pip-version-check",
                "--no-input", "--no-cache-dir", action, "--no-deps", "--only-binary=:all:",
                "--index-url=https://pypi.org/simple/", *target, str(destination), args[0]], (
                    "https://pypi.org/project/" + args[0].replace("==", "/") + "/")
    raise ValueError("Arguments are outside the permitted command form")


def npm_publish_date(output):
    try:
        metadata = json.loads(output)
        version = metadata["version"]
        published = metadata["time"][version]
    except (ValueError, KeyError, TypeError):
        return output
    if not isinstance(version, str) or not isinstance(published, str):
        return output
    return json.dumps({"version": version, "published": published}).encode("utf-8")


def run_command(config, work, name, args):
    if not isinstance(name, str) or name not in config["commands"]:
        raise ValueError("The command is outside the job's allow-list")
    scratch = work / "commands"
    scratch.mkdir(exist_ok=True)
    destination = config["write"]
    if name in WRITING:
        if any(directory(destination).iterdir()):
            raise ValueError("The permitted destination is no longer empty")
    argv, source = command_line(name, args, destination)
    keys = {"PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC"}
    env = {key: value for key, value in os.environ.items() if key.upper() in keys}
    env.update({key: str(scratch) for key in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP", "TMP")})
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_TERMINAL_PROMPT="0",
               GIT_CEILING_DIRECTORIES=str(work), HF_HOME=str(scratch), HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
               HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_UPDATE_CHECK="1", PIP_CONFIG_FILE=os.devnull,
               npm_config_cache=str(scratch / "npm-cache"), npm_config_update_notifier="false")
    with (scratch / "output.log").open("w+b") as stdout:
        result = subprocess.run(argv, cwd=scratch, env=env, stdin=subprocess.DEVNULL, stdout=stdout,
                                stderr=subprocess.STDOUT, timeout=120,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        stdout.seek(0)
        if result.returncode == 0 and name == "npm view" and set(args[1:]) == {"version", "time"}:
            # The complete release history can push the latest timestamp past the tool output limit.
            output = npm_publish_date(stdout.read(1024 * 1024))
        else:
            output = stdout.read(READ_BYTES + 1)
    return {"exit_code": result.returncode, "output": output[:READ_BYTES].decode("utf-8", errors="replace"),
            "truncated": len(output) > READ_BYTES, "source": source if result.returncode == 0 else None}


def tools(config):
    entries = []
    if config["read"]:
        entries.append(("read_file", "Read UTF-8 text using a zero-based root index and relative path.",
                        {"root": {"type": "integer"}, "path": {"type": "string"},
                         "offset": {"type": "integer"}}, ["root", "path"]))
    if config["commands"]:
        entries.append(("command", "Run one permitted command with the argument form in the system message.",
                        {"name": {"type": "string", "enum": config["commands"]},
                         "args": {"type": "array", "items": {"type": "string"}}}, ["name", "args"]))
    return [{"name": name, "description": text, "inputSchema": {
        "type": "object", "properties": properties, "required": required, "additionalProperties": False,
    }} for name, text, properties, required in entries]


def tool_reply(config, work, params):
    name = params.get("name") if isinstance(params, dict) else None
    args = params.get("arguments") if isinstance(params, dict) else None
    event = {"name": f"local__{name}" if name in ("read_file", "command") else "local__unknown"}
    try:
        if not isinstance(args, dict):
            raise ValueError("Tool arguments must be an object")
        if name == "read_file" and config["read"]:
            value = read_file(config["read"], **args)
        elif name == "command" and config["commands"]:
            value = run_command(config, work, **args)
        else:
            raise ValueError("Tool is outside the job's allow-list")
        event.update(source=value["source"], error=value.get("exit_code", 0) != 0)
    except (ValueError, TypeError) as exc:
        event.update(error=True, refused=True)
        value = {"error": str(exc) if isinstance(exc, ValueError) else "Unexpected tool arguments"}
    except (OSError, subprocess.SubprocessError):
        event.update(error=True)
        value = {"error": "File or command operation failed"}
    with (work / "local-tools.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(event, ensure_ascii=False) + "\n")
    return {"isError": event["error"], "content": [{"type": "text", "text": json.dumps(value, ensure_ascii=False)}]}


def serve(config_path):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    for line in sys.stdin.buffer:
        message = json.loads(line)
        if "id" not in message:
            continue
        method = message.get("method")
        response = {"jsonrpc": "2.0", "id": message["id"]}
        if method == "initialize":
            response["result"] = {"protocolVersion": message.get("params", {}).get("protocolVersion", "2024-11-05"),
                                  "capabilities": {"tools": {}},
                                  "serverInfo": {"name": "local-agent-tools", "version": "1"}}
        elif method == "tools/list":
            response["result"] = {"tools": tools(config)}
        elif method == "tools/call":
            response["result"] = tool_reply(config, config_path.parent, message.get("params"))
        elif method == "ping":
            response["result"] = {}
        else:
            response["error"] = {"code": -32601, "message": "Method not found"}
        sys.stdout.buffer.write(json.dumps(response).encode("utf-8") + b"\n")
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    serve(Path(sys.argv[1]))
