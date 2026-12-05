import json
from urllib.parse import quote, quote_plus

import pytest

from scripts import research_privacy


# "|" stands for a backslash so the public guard does not read the examples as real local paths.
@pytest.mark.parametrize('path', [p.replace('|', chr(92)) for p in (
    'C:|Users|Example|draft.txt', 'D:' + chr(47) + 'Example/draft.txt', '||server|share|draft.txt',
    '/' + 'home' + '/example/draft.txt',
    '|Example|draft.txt', 'file:///C:/Example/draft.txt')])
def test_research_task_rejects_local_absolute_paths(path):
    with pytest.raises(ValueError, match='local absolute paths'):
        research_privacy.check_research_task(f'Research `{path}`')


def test_research_task_accepts_public_urls_and_repo_paths():
    research_privacy.check_research_task('Check [the paper](https://arxiv.org/abs/1234.5678) and docs/PRODUCT.md.')


@pytest.mark.parametrize('encoding', ['percent', 'plus', 'double', 'triple', 'json-in-query', 'query-in-json',
                                      'json-query-json', 'username', 'literal-plus-beside-percent'])
def test_encoded_local_paths_are_detected_and_redacted(monkeypatch, encoding):
    workspace = r'C:\Synthetic\Private Wörkspace \U0001f3a7'
    monkeypatch.setenv('USERNAME', 'PrivateOperator')
    local_paths = research_privacy.local_path_pattern(workspace)
    plus = quote_plus(workspace)
    double = quote_plus(plus)
    private = {
        'percent': quote(workspace, safe=''),
        'plus': plus,
        'double': double,
        'triple': quote_plus(double),
        'json-in-query': quote_plus(json.dumps(workspace)[1:-1]),
        'query-in-json': plus.replace('%', r'\u0025'),
        'json-query-json': quote_plus(json.dumps(workspace)[1:-1]).replace('%', r'\u0025'),
        'username': '%70rivateoperator',
        'literal-plus-beside-percent': quote(workspace, safe='').replace('%20', '+', 1),
    }[encoding]
    suffix = '&public=%C3%A9+%2B'
    url = f'https://docs.example/?q={private}{suffix}'
    assert research_privacy.has_local_path({'url': url}, local_paths)
    redacted = research_privacy.redact_research(f'Fetched {url} (HTTP 200)', local_paths)
    assert 'Synthetic' not in redacted and 'rivateoperator' not in redacted.lower()
    assert '[redacted]' in redacted


def test_public_text_is_left_alone(monkeypatch):
    monkeypatch.setenv('USERNAME', 'PrivateOperator')
    local_paths = research_privacy.local_path_pattern(r'C:\Synthetic\Workspace')
    text = 'See https://docs.example/?q=audio+separation and docs/PRODUCT.md'
    assert not research_privacy.has_local_path(text, local_paths)
    assert research_privacy.redact_research(text, local_paths) == text


def test_redaction_covers_the_whole_token_when_a_match_splits_a_decoded_span(monkeypatch):
    monkeypatch.setenv('USERNAME', '\ufffdOperator')
    local_paths = research_privacy.local_path_pattern(r'C:\Synthetic\Workspace')
    # One malformed percent-encoded UTF-8 group decodes to two replacement characters.
    for token in ('prefix%FF%80Operator/suffix', 'https://docs.example/?q=%FF%80Operator&public=1'):
        text = f'before {token} after'
        assert research_privacy.has_local_path(text, local_paths)
        assert research_privacy.redact_research(text, local_paths) == 'before [redacted] after'
