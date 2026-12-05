"""Start an owned Strata server with the standalone search MCP and read its research trace."""
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from urllib.error import URLError

from scripts import devenv_vars, research_privacy, mcp_guard_proxy
from scripts.idle_local_ai_checks import url_key


SEARCH_TOOLS = {"free__web_search", "free__advanced_search", "free__multi_search"}
PAGE_TOOLS = {"free__web_fetch"}
REQUIRED_TOOLS = {"free__web_search", "free__web_fetch"}
FETCH_HEADER = mcp_guard_proxy.FETCH_HEADER


class StartupError(RuntimeError):
    pass


def free_server(work, *, tools=None, private_paths=()):
    node = shutil.which("node")
    if node is None:
        raise StartupError("Node.js executable 'node' was not found on PATH")
    package_dir = devenv_vars.get("FREE_SEARCH_MCP")
    if package_dir is None:
        work_root = Path(devenv_vars.get("WORK_ROOT") or Path.home() / ".lss-work")
        package_dir = work_root / "local-ai-runtimes/dsh-free-search-0.9.97/node_modules/dsh-free-search"
    entry = Path(package_dir).resolve() / "bin" / "mcp.js"
    if not entry.is_file():
        raise StartupError(f"Standalone dsh-free-search MCP entry point is missing: {entry}")

    proxy = Path(mcp_guard_proxy.__file__).resolve()
    local_paths = research_privacy.local_path_pattern(work, proxy.parents[1], *private_paths)
    guard = work / "mcp-guard.json"
    settings = {"command": [node, str(entry)], "path_pattern": local_paths.pattern,
                "path_flags": local_paths.flags}
    if tools is not None:
        settings["tools"] = sorted(tools)
    guard.write_text(json.dumps(settings), encoding="utf-8")
    return {"command": sys.executable, "args": ["-I", "-B", str(proxy), str(guard)]}


# Every tool result stays in the conversation. Several fetches per round at 12000 characters for 16
# rounds reached 145549 prompt tokens on an open research topic and overflowed the 131072-token context.
# 10 rounds of 6000 characters keep even four fetches per round near 70000 tokens.
MCP_LIMITS = {"max_rounds": 10, "max_result_chars": 6000}


def mcp_config(base, port, work, servers):
    config = dict(base)
    for key in ("mcpServers", "api_key", "trusted_origins", "before_load"):
        config.pop(key, None)
    config.update(
        host="127.0.0.1", port=port, parallel=1, open_browser=False, log=str(work / "strata-engine.log"),
        mcp_servers=servers,
        mcp=dict(MCP_LIMITS),
    )
    return config


def research_config(base, port, work):
    return mcp_config(base, port, work, {"free": free_server(work)})


def server_ready(status, name, required):
    servers = status.get("servers") if isinstance(status, dict) else None
    if not isinstance(servers, list):
        servers = []
    server = next((server for server in servers
                   if isinstance(server, dict) and server.get("name") == name), None)
    if server is None:
        raise StartupError(f"Strata MCP status did not list the {name} server")
    if server.get("status") in ("idle", "starting"):
        return False
    if server.get("status") != "ready" or server.get("error"):
        raise StartupError(f"Strata MCP {name} server failed to become ready")
    tools = server.get("tools")
    if not isinstance(tools, list) or not set(required) <= {
        tool.get("name") for tool in tools if isinstance(tool, dict) and isinstance(tool.get("name"), str)
    }:
        raise StartupError(f"Strata MCP {name} server did not register {' and '.join(required)}")
    return True


def free_ready(status):
    return server_ready(status, "free", ("free__web_search", "free__web_fetch"))


def blocked_reason(work):
    if (work / mcp_guard_proxy.BLOCK_FILE).is_file():
        return mcp_guard_proxy.BLOCK_REASON
    return None


def redact_reply(text, local_paths):
    try:
        value = json.loads(text)
    except ValueError:
        return research_privacy.redact_research(text, local_paths)
    # Redact inside each string so token-level redaction preserves JSON syntax.
    return json.dumps(research_privacy.redact_research(value, local_paths, redact_keys=True), ensure_ascii=False)


@contextmanager
def serving(work, profile, *, configure=research_config, ready=free_ready):
    import strata_queue

    runtime = strata_queue.runtime
    strata_queue.verify_owned_worker()
    home, model = runtime.paths(profile)
    runtime.require_model_files(model, profile)
    if runtime.prepared_profile(home, model, profile) is None:
        raise StartupError(f"Prepare the matching Strata profile with scripts/strata_dev.py run --profile {profile}")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", runtime.PORT))

    source = runtime.profile_config_path(home, profile)
    base = json.loads(source.read_text(encoding="utf-8-sig"))
    config = work / "strata-mcp.json"
    config.write_text(json.dumps(configure(base, runtime.PORT, work)), encoding="utf-8")
    # The terminal launcher does not forward --mcp-config, and that flag only adds
    # servers. The run config carries both the server list and loop settings.
    env = runtime.environment(home)
    # Strata passes its environment to the proxy. The proxy starts Node with
    # its own allow-list, and Strata itself has no need for provider settings.
    for name in tuple(env):
        upper = name.upper()
        if upper.startswith(("MCP_", "DEEPSEEK_")) or upper.endswith(("_API_KEY", "_APIKEY", "_TOKEN")):
            del env[name]
    env["NO_PROXY"] = "*"
    server = subprocess.Popen(runtime.cli_command(home, "serve", "--config", str(config)),
                              env=env, creationflags=runtime.FLAGS, stdin=subprocess.DEVNULL)
    # The enclosing Windows Job drains the server and engine on every exit.
    deadline = time.monotonic() + 1200
    while time.monotonic() < deadline:
        code = server.poll()
        if code is not None:
            raise StartupError(f"Strata MCP server exited during startup (exit {code})")
        try:
            runtime.request("/health", timeout=2)
        except (URLError, TimeoutError):
            time.sleep(2)
            continue
        strata_queue.verify_owned_listener(runtime.PORT)
        try:
            status = runtime.request("/mcp", timeout=2)
        except (URLError, TimeoutError, ValueError) as exc:
            raise StartupError("Strata MCP status request failed") from exc
        if not ready(status):
            time.sleep(2)
            continue
        yield runtime.URL + "/v1"
        return
    raise StartupError("Strata and its MCP servers were not ready within 1200 seconds")


def research_trace(events, local_paths=None):
    calls = {}
    counts = Counter()
    urls = {}
    search_completed = False
    reason = None
    for item in events or ():
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            continue
        call_id = item["id"]
        name = item.get("name")
        if item.get("event") == "call" and isinstance(name, str):
            counts[name] += 1
            calls[call_id] = (name, item.get("arguments"))
            # Scan every tool call, including argument keys and nested values.
            if (local_paths is not None and reason is None
                    and research_privacy.has_local_path(item.get("arguments"), local_paths)):
                reason = research_privacy.FETCH_PATH_LEAK if "fetch" in name else research_privacy.SEARCH_PATH_LEAK
        elif item.get("event") == "result" and call_id in calls:
            name, arguments = calls.pop(call_id)
            if item.get("ok") is True and not item.get("skipped"):
                search_completed |= name in SEARCH_TOOLS
                if name in PAGE_TOOLS and isinstance(arguments, dict):
                    url = arguments.get("url")
                    result = item.get("text")
                    if url_key(url) is not None and isinstance(result, str):
                        header = FETCH_HEADER.match(result)
                        if header and header[1] == url:
                            urls[url] = None
    trace = {"tool_calls": dict(counts), "fetched_urls": list(urls), "search_completed": search_completed}
    if reason:
        trace["reason"] = reason
    if local_paths is not None:
        trace = research_privacy.redact_research(trace, local_paths)
        trace["tool_calls"] = {research_privacy.redact_research(tool, local_paths): count
                               for tool, count in trace["tool_calls"].items()}
    return trace
