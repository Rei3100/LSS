"""Keep local paths and user names out of what local-AI research sends and stores.

Research jobs search and fetch public pages. Their inputs are checked before anything is sent (the MCP guard
proxy blocks a tool call whose arguments name a local path or user name), and answers, traces and patches are
redacted before they are saved. A path is recognised in its plain form and after JSON unescaping and URL
decoding, up to three rounds, including a literal plus sign beside percent escapes.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
from urllib.parse import unquote, unquote_plus

SEARCH_PATH_LEAK = 'local path sent in a search query'
FETCH_PATH_LEAK = 'local path sent in a web_fetch URL'


def check_research_task(task):
    text = re.sub(r'''\bhttps?://[^\s<>"'`\\]+''', '', task, flags=re.IGNORECASE)
    if re.search(r'''\b(?:file:|[a-z]:[\\/])|(?<![\w./\\-])[\\/][^\s<>"'`]''', text, flags=re.IGNORECASE):
        raise ValueError('A research task cannot contain local absolute paths')


def local_path_pattern(*paths):
    profile = Path.home()
    paths = sorted({str(path) for path in (*paths, profile) if path}, key=len, reverse=True)
    # Separators may use either slash or be doubled in a JSON string.
    patterns = [r'[\\/]+'.join(map(re.escape, re.split(r'[\\/]+', path))) for path in paths]
    names = {profile.name, os.environ.get('USERNAME', '')} - {''}
    patterns.extend(rf'(?<!\w){re.escape(name)}(?!\w)' for name in sorted(names, key=len, reverse=True))
    return re.compile('|'.join(patterns), flags=re.IGNORECASE)


# Keep a percent-encoded UTF-8 sequence in one token so its decoded
# characters can be mapped to the bytes that produced them.
_PERCENT_ESCAPE = re.compile(r'%[C-Fc-f][0-9A-Fa-f](?:%[89ABab][0-9A-Fa-f]){0,3}|%[0-9A-Fa-f]{2}')
_FORM_ESCAPE = re.compile(_PERCENT_ESCAPE.pattern + r'|\+')
_JSON_ESCAPE = re.compile(r'\\(?:u[Dd][89ABab][0-9A-Fa-f]{2}\\u[Dd][C-Fc-f][0-9A-Fa-f]{2}'
                          r'|u[0-9A-Fa-f]{4}|["\\/bfnrt])')
_VIEW_TRANSFORMS = (
    (_JSON_ESCAPE, lambda escape: json.loads('"' + escape + '"')),
    (_PERCENT_ESCAPE, unquote),
    (_FORM_ESCAPE, unquote_plus),
)


def _decode_view(text, spans, escapes, decode):
    if not escapes.search(text):
        return None
    if spans is None:
        spans = [(index, index + 1) for index in range(len(text))]
    parts = []
    decoded_spans = []
    end = 0
    for match in escapes.finditer(text):
        start = match.start()
        parts.append(text[end:start])
        decoded_spans.extend(spans[end:start])
        end = match.end()
        decoded = decode(match[0])
        parts.append(decoded)
        decoded_spans.extend([(spans[start][0], spans[end - 1][1])] * len(decoded))
    parts.append(text[end:])
    decoded_spans.extend(spans[end:])
    return ''.join(parts), tuple(decoded_spans)


def _text_views(text):
    original = (text, None)
    yield original
    seen = {original}
    current = [original]
    for _ in range(3):
        next_views = []
        for value, spans in current:
            for escapes, decode in _VIEW_TRANSFORMS:
                view = _decode_view(value, spans, escapes, decode)
                # Retain distinct source spans if two routes produce the same text.
                if view is not None and view not in seen:
                    yield view
                    seen.add(view)
                    next_views.append(view)
        if not next_views:
            break
        current = next_views


def _local_path_spans(local_paths, text):
    for value, spans in _text_views(text):
        for match in local_paths.finditer(value):
            start, end = match.span()
            if spans is None:
                yield start, end
                continue
            source_start, source_end = spans[start][0], spans[end - 1][1]
            if ((start > 0 and spans[start - 1][1] > source_start)
                    or (end < len(spans) and spans[end][0] < source_end)):
                # A match can split the output of one escape. Cover the entire
                # original token (including a URL) when the boundary is ambiguous.
                while source_start > 0 and not text[source_start - 1].isspace():
                    source_start -= 1
                while source_end < len(text) and not text[source_end].isspace():
                    source_end += 1
            yield source_start, source_end


def has_local_path(value, local_paths):
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            if any(_local_path_spans(local_paths, item)):
                return True
        elif isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, dict):
            pending.extend(item)
            pending.extend(item.values())
    return False


def redact_research(value, local_paths, *, redact_keys=False):
    if isinstance(value, str):
        ranges = []
        for start, end in sorted(_local_path_spans(local_paths, value)):
            if ranges and start < ranges[-1][1]:
                ranges[-1] = (ranges[-1][0], max(end, ranges[-1][1]))
            else:
                ranges.append((start, end))
        if not ranges:
            return value
        parts = []
        end = 0
        for start, stop in ranges:
            parts.extend((value[end:start], '[redacted]'))
            end = stop
        parts.append(value[end:])
        return ''.join(parts)
    if isinstance(value, list):
        return [redact_research(item, local_paths, redact_keys=redact_keys) for item in value]
    if isinstance(value, dict):
        return {
            (redact_research(key, local_paths) if redact_keys else key):
            redact_research(item, local_paths, redact_keys=redact_keys)
            for key, item in value.items()
        }
    return value
