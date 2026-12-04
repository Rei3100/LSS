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


# Strata's serve/mcp.py renders an MCP resource_link block as "[resource link: <name> <uri>]".
RESOURCE_LINK = re.compile(r"\[resource link: (?:[^\]\n]* )?(https?://[^\s\]]+)\]")
MARKDOWN_LINK = re.compile(r"\[[^\]\n]*\]\((https?://[^\s)]+)\)")


def source_url(value):
    """Return the URL a provider gives as a result's own address, or None."""
    value = value.strip()
    link = MARKDOWN_LINK.fullmatch(value)
    if link:
        value = link[1]
    value = value.strip("[]<>`* ")
    match = URL_PATTERN.fullmatch(value)
    if match and url_key(value) is not None:
        return value
    return None


SNIPPET_HEADINGS = {"Highlights", "Text", "Summary", "Snippets", "Excerpts", "Content"}


def parallel_result_urls(text):
    start = re.search(r'"results"\s*:\s*\[', text)
    if not start:
        return
    decoder = json.JSONDecoder()
    position = start.end()
    while True:
        while position < len(text) and text[position] in " \t\r\n,":
            position += 1
        if position >= len(text) or text[position] != "{":
            return
        try:
            item, position = decoder.raw_decode(text, position)
        except ValueError:
            return  # cut by the result limit
        if isinstance(item, dict) and isinstance(item.get("url"), str) and source_url(item["url"]):
            yield item["url"].strip()


def result_urls(result):
    """Yield each result's own source URL; URLs quoted inside snippets do not count as returned sources."""
    text = result.get("text")
    if not isinstance(text, str):
        return
    truncated = result.get("truncated") is True
    if truncated:
        text = text.rsplit("\n\n[... truncated:", 1)[0]
    lines = text.split("\n")
    # Strata joins content blocks with newlines; a resource_link block is a whole line of its own.
    for line in lines:
        link = RESOURCE_LINK.fullmatch(line.strip())
        if link and url_key(link[1]) is not None:
            yield link[1]
    if text.lstrip().startswith("{"):
        # Parallel returns {"results": [{"url": ...}, ...]}; nested metadata URLs and excerpts are not the
        # result's address. Decode result objects one by one so a result cut by Strata's limit drops alone.
        yield from parallel_result_urls(text)
        return
    # Exa and Keenable list each result as a "Title:" line followed by its "URL:" line. Inside a snippet
    # section a "Title:" starts a new result only after a blank line.
    expecting = True
    in_snippet = False
    for index, line in enumerate(lines):
        if line.startswith("Title:"):
            if in_snippet and (index == 0 or lines[index - 1].strip()):
                continue
            expecting, in_snippet = True, False
        elif line.rstrip(":") in SNIPPET_HEADINGS or line.split(":", 1)[0] in SNIPPET_HEADINGS:
            expecting, in_snippet = False, True
        elif expecting and not in_snippet and line.startswith("URL:"):
            expecting = False
            if truncated and index == len(lines) - 1:
                continue  # the line may have been cut by Strata's result limit
            url = source_url(line[4:])
            if url:
                yield url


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
            calls[call_id] = name
            # Every MCP tool here reaches the network, so any argument (key or value) counts.
            if local_paths is not None and reason is None:
                arguments = json.dumps(item.get("arguments"), ensure_ascii=False)
                if local_paths.search(arguments):
                    reason = dsh_local.FETCH_PATH_LEAK if "fetch" in name else dsh_local.SEARCH_PATH_LEAK
        elif item.get("event") == "result" and call_id in calls:
            name = calls.pop(call_id)
            if item.get("ok") is True and not item.get("skipped"):
                urls.update(dict.fromkeys(result_urls(item)))
                search_completed |= name in SEARCH_TOOLS
    trace = {"tool_calls": dict(counts), "returned_urls": list(urls), "search_completed": search_completed}
    if reason:
        trace["reason"] = reason
    if local_paths is not None:
        trace = dsh_local.redact_research(trace, local_paths)
        trace["tool_calls"] = {local_paths.sub("[redacted]", tool): count for tool, count in trace["tool_calls"].items()}
    return trace
