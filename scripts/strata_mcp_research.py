"""Start an owned Strata server with public MCP tools and read its research trace."""
from collections import Counter
from contextlib import contextmanager
import json
import re
import socket
import subprocess
import time
from urllib.error import URLError

from scripts.idle_local_ai_checks import url_key


# The anonymous Streamable HTTP endpoints used by dsh-free-search.
ENDPOINTS = {
    "exa": "https://mcp.exa.ai/mcp",
    "parallel": "https://search.parallel.ai/mcp",
    "keenable": "https://api.keenable.ai/mcp",
}
SEARCH_TOOLS = {"exa__web_search_exa", "parallel__web_search", "keenable__search_web_pages"}
URL_PATTERN = re.compile(r"""https?://[^\s<>"'\x60\\]+""", re.IGNORECASE)


class StartupError(RuntimeError):
    pass


def research_config(base, port, log):
    # Use only this trial's providers, including when the base uses Claude's spelling.
    config = dict(base)
    for key in ("mcpServers", "api_key", "trusted_origins", "before_load"):
        config.pop(key, None)
    config.update(
        host="127.0.0.1", port=port, parallel=1, open_browser=False, log=str(log),
        mcp_servers={name: {"url": url} for name, url in ENDPOINTS.items()},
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
    env.pop("STRATA_API_KEY", None)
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


# A source counts only when the model read the page itself: the URL it passed to a page-reading tool
# whose call succeeded. Search result text is not parsed, because Strata flattens every content block
# into one string and a snippet can imitate any result layout.
# Read from each endpoint's tools/list on 2026-12-04; all take a urls list (Keenable also a single url).
PAGE_TOOLS = {"exa__web_fetch_exa", "parallel__web_fetch", "keenable__fetch_page_content"}


def argument_urls(value):
    if isinstance(value, str):
        value = value.strip()
        if URL_PATTERN.fullmatch(value) and url_key(value) is not None:
            yield value
    elif isinstance(value, list):
        for item in value:
            yield from argument_urls(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from argument_urls(item)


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
            # Every MCP tool here reaches the network, so any argument (key or value) counts.
            if local_paths is not None and reason is None:
                arguments = json.dumps(item.get("arguments"), ensure_ascii=False)
                if local_paths.search(arguments):
                    reason = dsh_local.FETCH_PATH_LEAK if "fetch" in name else dsh_local.SEARCH_PATH_LEAK
        elif item.get("event") == "result" and call_id in calls:
            name, arguments = calls.pop(call_id)
            if item.get("ok") is True and not item.get("skipped"):
                if name in PAGE_TOOLS:
                    # The call succeeds as a whole even when some requested pages return nothing,
                    # so a requested URL counts only when the returned text names it.
                    text = item.get("text") if isinstance(item.get("text"), str) else ""
                    named = {match[0] for match in URL_PATTERN.finditer(text)}
                    urls.update(dict.fromkeys(url for url in argument_urls(arguments) if url in named))
                search_completed |= name in SEARCH_TOOLS
    trace = {"tool_calls": dict(counts), "fetched_urls": list(urls), "search_completed": search_completed}
    if reason:
        trace["reason"] = reason
    if local_paths is not None:
        trace = dsh_local.redact_research(trace, local_paths)
        trace["tool_calls"] = {local_paths.sub("[redacted]", tool): count for tool, count in trace["tool_calls"].items()}
    return trace
