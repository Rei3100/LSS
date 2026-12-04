"""Start an owned Strata server with the standalone search MCP and read its research trace."""
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import re
import shutil
import socket
import subprocess
import time
from urllib.error import URLError

from scripts import devenv_vars
from scripts.idle_local_ai_checks import url_key


SEARCH_TOOLS = {"free__web_search", "free__advanced_search", "free__multi_search"}
PAGE_TOOLS = {"free__web_fetch"}
FETCH_HEADER = re.compile(r"URL: ([^\r\n]+)\r?\nStatus: 2[0-9]{2}(?:\r?\n|\Z)")


class StartupError(RuntimeError):
    pass


def research_config(base, port, log):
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

    # Strata 0.1.73 advertises every tool from the server's tools/list; it has no tool allow-list.
    config = dict(base)
    for key in ("mcpServers", "api_key", "trusted_origins", "before_load"):
        config.pop(key, None)
    config.update(
        host="127.0.0.1", port=port, parallel=1, open_browser=False, log=str(log),
        mcp_servers={"free": {"command": node, "args": [str(entry)],
                              "env": {"MCP_SEARCH_ENGINE": "auto", "MCP_BROWSER_FETCH": "false"}}},
        mcp={"max_rounds": 16, "max_result_chars": 12000},
    )
    return config


@contextmanager
def serving(work, profile):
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
    config.write_text(json.dumps(research_config(base, runtime.PORT, work / "strata-engine.log")), encoding="utf-8")
    # The terminal launcher does not forward --mcp-config, and that flag only adds
    # servers. The run config carries both the server list and loop settings.
    env = runtime.environment(home)
    # Stdio children inherit Strata's environment. Keyed engines must stay unavailable.
    for name in tuple(env):
        if name.upper().endswith(("_API_KEY", "_APIKEY", "_TOKEN")):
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
        yield runtime.URL + "/v1"
        return
    raise StartupError("Strata MCP server did not become healthy within 1200 seconds")


def research_trace(events, local_paths=None):
    from scripts import dsh_local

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
            if local_paths is not None and reason is None:
                arguments = json.dumps(item.get("arguments"), ensure_ascii=False)
                if local_paths.search(arguments):
                    reason = dsh_local.FETCH_PATH_LEAK if "fetch" in name else dsh_local.SEARCH_PATH_LEAK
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
        trace = dsh_local.redact_research(trace, local_paths)
        trace["tool_calls"] = {local_paths.sub("[redacted]", tool): count for tool, count in trace["tool_calls"].items()}
    return trace
