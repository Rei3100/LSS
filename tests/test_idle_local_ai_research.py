from io import BytesIO
import json
import socket
from urllib.error import HTTPError, URLError

import pytest

from scripts import idle_local_ai_checks as judge, strata_mcp_research as mcp


GITHUB = 'https://github.com/ggml-org/llama.cpp/releases/tag/b101'
PYPI = 'https://pypi.org/project/audio-separator/'
ARXIV = 'https://arxiv.org/abs/2309.02612v2'
HF = 'https://huggingface.co/openai/whisper-large-v3'
NPM = 'https://www.npmjs.com/package/@deepseek-ai/dsh'
STARTED = '2026-12-03T12:00:00Z'
RELEASE_LATEST = f'{judge.LLAMA_RELEASES}/latest'
SUMMARY = 'TokenizerV2 was updated in #1234. ' + '\u5b9f\u884c\u901f\u5ea6\u304c\u6539\u5584\u3055\u308c\u307e\u3057\u305f\u3002\u4e0d\u5177\u5408\u3082\u4fee\u6b63\u3055\u308c\u307e\u3057\u305f\u3002'


def test_strata_config_uses_public_streamable_http_endpoints():
    config = mcp.research_config({}, 12345, "trial.log")
    assert config["mcp_servers"] == {
        "exa": {"url": "https://mcp.exa.ai/mcp"},
        "parallel": {"url": "https://search.parallel.ai/mcp"},
        "keenable": {"url": "https://api.keenable.ai/mcp"},
    }


def test_strata_mcp_trace_uses_only_successful_results_paired_with_calls():
    events = [
        {"event": "start", "id": "skipped", "name": "parallel__web_search"},
        {"event": "result", "id": "skipped", "ok": False, "skipped": True, "text": NPM},
        {"event": "result", "id": "unknown", "ok": True, "text": NPM},
        {"event": "call", "id": "p1", "name": "parallel__web_search", "arguments": {"objective": NPM}},
        {"event": "result", "id": "p1", "ok": True,
         "text": json.dumps({"results": [{"url": GITHUB}, {"url": HF + "."}]})},
        {"event": "call", "id": "e1", "name": "exa__web_search_exa", "arguments": {"query": NPM}},
        {"event": "result", "id": "e1", "ok": False, "text": f"Failed to fetch {NPM}"},
        {"event": "call", "id": "e2", "name": "exa__web_search_exa"},
        {"event": "result", "id": "e2", "ok": True, "text": f"Title: arXiv\nURL: {ARXIV}"},
        {"event": "call", "id": "k1", "name": "keenable__search_web_pages"},
        {"event": "result", "id": "k1", "ok": True, "truncated": True,
         "text": f"Title: release\nURL: {GITHUB}\nTitle: package\nURL: {PYPI}\nURL: {NPM[:18]}\n\n"
                 "[... truncated: the tool returned more characters]"},
        {"event": "call", "id": "p2", "name": "parallel__web_fetch"},
        {"event": "result", "id": "p2", "ok": True, "text": f"[resource link: Fetched page {GITHUB}?page=1]"},
        {"event": "limit", "max_rounds": 16},
    ]
    assert mcp.research_trace(events) == {
        "tool_calls": {"parallel__web_search": 1, "exa__web_search_exa": 2, "keenable__search_web_pages": 1,
                       "parallel__web_fetch": 1},
        "returned_urls": [GITHUB, HF + ".", ARXIV, PYPI, GITHUB + "?page=1"],
        "search_completed": True,
    }


@pytest.mark.parametrize(("tool", "result"), [
    ("exa__web_search_exa", f"Title: Release\nURL: [Release]({GITHUB})\nHighlights:\nSee {ARXIV}.\nURL: {ARXIV}"),
    ("keenable__search_web_pages", f"Title: Release\nURL: [`{GITHUB}`]\nSnippets:\nSee [the paper]({ARXIV})."),
    ("parallel__web_search", json.dumps({"results": [{"url": GITHUB, "excerpts": [f'See {ARXIV}.'],
                                                       "metadata": {"url": ARXIV}}]})),
])
def test_strata_research_does_not_accept_citations_from_snippets(tool, result):
    trace = mcp.research_trace([
        {"event": "call", "id": "search", "name": tool},
        {"event": "result", "id": "search", "ok": True, "text": result},
    ])
    answer = {"answer": "2309.02612", "sources": [ARXIV]}
    assert judge.research_verdict("arxiv-roformer", answer, trace["returned_urls"])[0] == 1
    assert trace["returned_urls"] == [GITHUB]


@pytest.mark.parametrize(("tool", "result"), [
    # A Title/URL pair quoted inside an Exa highlight is snippet text, not a result.
    ("exa__web_search_exa", f"Title: Release\nURL: {GITHUB}\nHighlights:\nTitle: Paper\nURL: {ARXIV}"),
    # A resource-link-shaped string inside a Parallel excerpt is JSON string content, not a block.
    ("parallel__web_search", json.dumps({"results": [{"url": GITHUB, "excerpts": [f"[resource link: paper {ARXIV}]"]}]},
                                        indent=2)),
    ("parallel__web_search", json.dumps({"results": [{"url": GITHUB, "excerpts": [f"\n[resource link: paper {ARXIV}]\n"]}]})),
])
def test_strata_research_ignores_result_shapes_inside_snippets(tool, result):
    trace = mcp.research_trace([
        {"event": "call", "id": "search", "name": tool},
        {"event": "result", "id": "search", "ok": True, "text": result},
    ])
    assert trace["returned_urls"] == [GITHUB]


def test_strata_research_keeps_complete_parallel_results_when_cut():
    full = json.dumps({"results": [{"url": ARXIV, "excerpts": ["a"]}, {"url": GITHUB, "excerpts": ["b" * 50]}]})
    cut = full[:full.index("b" * 10)] + "\n\n[... truncated: the tool returned 999 characters]"
    trace = mcp.research_trace([
        {"event": "call", "id": "search", "name": "parallel__web_search"},
        {"event": "result", "id": "search", "ok": True, "truncated": True, "text": cut},
    ])
    assert trace["returned_urls"] == [ARXIV]
    answer = {"answer": "2309.02612", "sources": [ARXIV]}
    assert judge.research_verdict("arxiv-roformer", answer, trace["returned_urls"])[0] == 0


def test_strata_research_accepts_resource_link_from_installed_rendering():
    # Strata's serve/mcp.py renders resource_link blocks as [resource link: <name> <uri>].
    trace = mcp.research_trace([
        {"event": "call", "id": "read", "name": "parallel__web_fetch"},
        {"event": "result", "id": "read", "ok": True, "text": f"[resource link: {NPM} {ARXIV}]"},
    ])
    answer = {"answer": "2309.02612", "sources": [ARXIV]}
    assert judge.research_verdict("arxiv-roformer", answer, trace["returned_urls"])[0] == 0
    assert trace["returned_urls"] == [ARXIV]


@pytest.fixture
def api(monkeypatch):
    replies = {judge.HF_WHISPER: {'cardData': {'license': 'apache-2.0'}}}
    calls = []

    def mocked_open(request, *, timeout):
        assert 0 < timeout <= 10
        assert request.get_method() == 'GET'
        assert not request.has_header('Authorization') and not request.has_header('Cookie')
        calls.append(request.full_url)
        return BytesIO(json.dumps(replies[request.full_url]).encode())

    monkeypatch.setattr(judge, 'urlopen', mocked_open)
    return replies, calls


def check_version(kind, source, answer, snapshot=None):
    return judge.research_verdict(kind, {'answer': answer, 'sources': [source]}, [source], latest_at_start=snapshot)[0]


def test_github_uses_designated_latest_over_newer_publication(api):
    replies, calls = api
    designated = {'tag_name': 'b100', 'published_at': '2026-12-03T09:00:00Z', 'draft': False, 'prerelease': False}
    newer = dict(designated, tag_name='b101', published_at='2026-12-03T10:00:00Z')
    replies[RELEASE_LATEST] = designated
    replies[f'{judge.LLAMA_RELEASES}?per_page=100&page=1'] = [newer, designated]
    snapshot = judge.latest_version('llama-release')
    assert snapshot == 'b100'
    assert check_version('llama-release', GITHUB, ' \tb100\n', snapshot) == 0
    assert check_version('llama-release', GITHUB, 'b101', snapshot) == 1
    assert calls == [RELEASE_LATEST] * 3


def test_pypi_uses_info_version_over_old_branch_and_prerelease_uploads(api):
    replies, calls = api
    data = {
        'info': {'version': '1.2.0'},
        'releases': {
            '1.2.0': [{'upload_time_iso_8601': '2026-12-03T09:00:00Z'}],
            '1.1.1': [{'upload_time_iso_8601': '2026-12-03T10:00:00Z'}],
            '1.3.0rc1': [{'upload_time_iso_8601': '2026-12-03T13:00:00Z'}],
        },
    }
    replies[judge.PYPI_AUDIO_SEPARATOR] = data
    snapshot = judge.latest_version('pypi-audio-separator')
    assert snapshot == '1.2.0'
    assert check_version('pypi-audio-separator', PYPI, '1.2.0', snapshot) == 0
    assert check_version('pypi-audio-separator', PYPI, '1.1.1', snapshot) == 1
    assert check_version('pypi-audio-separator', PYPI, '1.3.0rc1', snapshot) == 1
    data['info']['version'] = '1.3.0'
    assert check_version('pypi-audio-separator', PYPI, '1.3.0', snapshot) == 0
    assert check_version('pypi-audio-separator', PYPI, '1.2.0', snapshot) == 0
    assert calls == [judge.PYPI_AUDIO_SEPARATOR] * 6


@pytest.mark.parametrize(('current', 'published', 'expected'), [
    ('1.3.0', '2026-12-03T13:00:00Z', 1),
    ('1.2.0', '2026-12-01T00:00:00Z', 0),
])
def test_npm_uses_dist_tags_for_next_only_uploads_and_promotions(api, current, published, expected):
    replies, calls = api
    data = {
        'dist-tags': {'latest': '1.1.0', 'next': '1.2.0'},
        'time': {'1.1.0': STARTED, '1.2.0': published, '1.3.0': '2026-12-03T14:00:00Z'},
    }
    replies[judge.NPM_DSH] = data
    snapshot = judge.latest_version('npm-dsh')
    assert snapshot == '1.1.0'
    data['dist-tags']['latest'] = current
    assert check_version('npm-dsh', NPM, '1.1.0', snapshot) == 0
    assert check_version('npm-dsh', NPM, current, snapshot) == 0
    assert check_version('npm-dsh', NPM, '1.2.0', snapshot) == expected
    assert calls == [judge.NPM_DSH] * 4


@pytest.mark.parametrize(('kind', 'source', 'endpoint', 'reply', 'version'), [
    ('llama-release', GITHUB, RELEASE_LATEST, {'tag_name': 'b101'}, 'b101'),
    ('pypi-audio-separator', PYPI, judge.PYPI_AUDIO_SEPARATOR, {'info': {'version': '1.3.0'}}, '1.3.0'),
    ('npm-dsh', NPM, judge.NPM_DSH, {'dist-tags': {'latest': '1.3.0'}}, '1.3.0'),
])
def test_version_judges_require_whole_field_equality(api, kind, source, endpoint, reply, version):
    replies, _ = api
    replies[endpoint] = reply
    assert judge.latest_version(kind) == version
    # A release tag is compared exactly; package versions ignore case and one leading v.
    loose = version if kind == 'llama-release' else f'V{version.upper()}'
    assert check_version(kind, source, f'  {loose}  ') == 0
    if kind == 'llama-release':
        assert check_version(kind, source, version.upper()) == 1
    assert check_version(kind, source, f'{version} is incorrect. The version is 1.0.0.') == 1
    assert check_version(kind, source, f'{version}0') == 1
    assert check_version(kind, source, f'{version}-rc1') == 1


@pytest.mark.parametrize(('kind', 'source'), [
    ('llama-release', GITHUB), ('pypi-audio-separator', PYPI), ('npm-dsh', NPM),
])
@pytest.mark.parametrize('error', [URLError('unreachable'), socket.timeout('timeout'),
                                    HTTPError(judge.LLAMA_RELEASES, 429, 'rate limited', {}, None)])
def test_version_judges_use_start_snapshot_when_current_api_is_unavailable(monkeypatch, kind, source, error):
    def unavailable(request, *, timeout):
        raise error

    monkeypatch.setattr(judge, 'urlopen', unavailable)
    assert judge.latest_version(kind) is None
    prefix = '' if kind == 'llama-release' else 'v'  # a release tag is compared whole
    assert check_version(kind, source, f'  {prefix}1.2.0  ', '1.2.0') == 0
    assert check_version(kind, source, '1.1.0', '1.2.0') == 1
    assert check_version(kind, source, '1.2.0') == judge.JUDGE_UNKNOWN


@pytest.mark.parametrize(('kind', 'source', 'answer', 'accepted'), [
    ('arxiv-roformer', ARXIV, '  ArXiv: 2309.02612V2  ', True),
    ('arxiv-roformer', ARXIV, 'https://arxiv.org/abs/2309.02612v2', True),
    ('arxiv-roformer', ARXIV, 'HTTPS://ARXIV.ORG/PDF/2309.02612V1.pdf', True),
    ('arxiv-roformer', ARXIV, '2309.02612 is incorrect. The identifier is 2309.02613.', False),
    ('arxiv-roformer', ARXIV, 'arXiv:2309.026120', False),
    ('arxiv-roformer', ARXIV, 'arXiv:2309.02612.2', False),
    ('hf-whisper-license', HF, 'Apache License, Version 2.0', True),
    ('hf-whisper-license', HF, '  `APACHE-2.0`  ', True),
    ('hf-whisper-license', HF, 'MIT License', False),
    ('hf-whisper-license', HF, 'The license is not Apache-2.0. It is MIT.', False),
])
def test_identifier_and_license_answers(api, kind, source, answer, accepted):
    _, calls = api
    code, reason = judge.research_verdict(kind, {'answer': answer, 'sources': [source]}, [source])
    assert code == (0 if accepted else 1)
    assert (reason == '') == accepted
    assert calls == ([judge.HF_WHISPER] if kind == 'hf-whisper-license' else [])


@pytest.mark.parametrize(('kind', 'source', 'answer', 'target'), [
    ('arxiv-roformer', ARXIV, '2309.02612', '2309.02612'),
    ('hf-whisper-license', HF, 'apache-2.0', 'openai/whisper-large-v3'),
])
def test_correct_identifier_or_license_requires_cited_and_fetched_target(api, kind, source, answer, target):
    unrelated = 'https://example.org/elsewhere'
    for fetched, cited in (([unrelated, source], [unrelated]), ([unrelated], [unrelated, source])):
        code, reason = judge.research_verdict(kind, {'answer': answer, 'sources': cited}, fetched)
        assert code == 1 and target in reason
    assert judge.research_verdict(kind, {'answer': answer, 'sources': [unrelated, source]}, [unrelated, source])[0] == 0
    query_source = f'{unrelated}?id={target}'
    assert judge.research_verdict(kind, {'answer': answer, 'sources': [query_source]}, [query_source])[0] == 0


@pytest.mark.parametrize(('source', 'answer', 'accepted'), [
    (GITHUB, SUMMARY, True),
    (GITHUB, SUMMARY.replace(' #1234', ''), True),
    (GITHUB, SUMMARY.replace('TokenizerV2', 'module'), True),
    (GITHUB, '\u78ba\u8a8d\u3057\u307e\u3057\u305f\u3002\u4ee5\u4e0a\u3067\u3059\u3002', False),
    (GITHUB, '\u78ba\u8a8d\u3057\u307e\u3057\u305f\uff08https\uff09\u3002\u4ee5\u4e0a\u3067\u3059\u3002', False),
    (GITHUB, SUMMARY.replace('TokenizerV2', 'TokenizerV20').replace('#1234', '#12345'), False),
    (GITHUB.replace('b101', 'b102'), SUMMARY, False),
    (GITHUB, SUMMARY.split('\u3002')[0], False),
    (GITHUB, 'Faster. Also fixed bugs.', False),
    (GITHUB.replace('b101', 'b100'), SUMMARY, False),
    (GITHUB.replace('github.com', 'github.com.example'), SUMMARY, False),
    (GITHUB.replace('tag/b101', 'latest'), SUMMARY, False),
])
def test_japanese_release_summary_checks_notes_for_cited_tag(api, source, answer, accepted):
    replies, _ = api
    replies[RELEASE_LATEST] = {'tag_name': 'b102'}
    replies[f'{judge.LLAMA_RELEASES}/tags/b101'] = {
        'body': 'Improve TokenizerV2 in [#1234](https://github.com/ggml-org/llama.cpp/pull/1234).',
    }
    replies[f'{judge.LLAMA_RELEASES}/tags/b102'] = {'body': 'Fix UnicodeParser in #2345.'}
    code, reason = judge.research_verdict('llama-release-ja', {'answer': answer, 'sources': [source]}, [source],
                                         latest_at_start='b101')
    assert code == (0 if accepted else 1)
    # A passing summary is flagged for Claude's content review.
    assert ('Claude reviews' in reason) == accepted


def test_release_identifiers_ignore_urls_markdown_targets_and_generic_words():
    text = ('http HTTPS github com RELEASE releases commit ggml-org llama.cpp Full Changelog assets '
            'https://example.org/BareToken#123 [#1234](https://example.org/LinkedToken#456) '
            '[TokenizerV2](relative/TargetToken) [API](relative/NestedToken(v2)) [API][RefToken]\n'
            '[docs]: relative/ReferenceToken')
    assert judge.release_identifiers(text) == {'#1234', 'TokenizerV2'}


@pytest.mark.parametrize('sources', [[], ['https://search.example/results'], [ARXIV + '?different=1'], [None], ARXIV])
def test_sources_must_be_fetched_in_this_run(api, sources):
    code, reason = judge.research_verdict('arxiv-roformer', {'answer': '2309.02612', 'sources': sources}, [ARXIV])
    assert code == 1 and reason
    assert not api[1]


def test_judge_reads_start_snapshot_and_fetch_receipt_from_separate_locations(tmp_path, monkeypatch, api):
    replies, calls = api
    replies[judge.PYPI_AUDIO_SEPARATOR] = {'info': {'version': '1.2.6'}}
    copy = tmp_path / 'copy'
    copy.mkdir()
    (copy / 'trial.json').write_text(json.dumps({'answer': '1.2.5', 'sources': [PYPI + '#files']}), encoding='utf-8')
    (tmp_path / 'receipt.json').write_text(json.dumps({'fetched_urls': [PYPI], 'latest_at_start': '1.2.5'}), encoding='utf-8')
    monkeypatch.chdir(copy)
    assert judge.research_check('pypi-audio-separator', 'trial.json') == 0
    assert calls == [judge.PYPI_AUDIO_SEPARATOR]


@pytest.fixture
def self_setup_answer():
    return {
        'options': [
            {'name': name, 'how_it_works': description, 'pros': ['Pro'], 'cons': ['Con'], 'sources': [source]}
            for name, description, source in [
                ('Current plugin', 'DeepSeek Harness loads the search plugin.', NPM),
                ('Search server', 'Connect an MCP server for web search.', GITHUB),
                ('Another harness', 'Run a different agent with built-in search.', PYPI),
            ]
        ],
        'recommendation': 'Use the current plugin.',
        'performance_tips': [{'tip': 'Prefer primary sources.', 'expected_effect': 'Fewer calls.', 'sources': [NPM]},
                             {'tip': 'Use targeted queries.', 'expected_effect': 'Shorter results.', 'sources': [GITHUB]}],
        'unknowns': ['Local latency.'],
    }


def test_self_setup_check_accepts_three_fetched_urls(tmp_path, monkeypatch, capsys, self_setup_answer, api):
    copy = tmp_path / 'copy'
    copy.mkdir()
    (copy / 'trial.json').write_text(json.dumps(self_setup_answer), encoding='utf-8')
    (tmp_path / 'receipt.json').write_text(json.dumps({'fetched_urls': [NPM, GITHUB + '#release', PYPI]}), encoding='utf-8')
    monkeypatch.chdir(copy)
    assert judge.research_check('self-setup', 'trial.json') == 0
    assert 'Claude will review' in capsys.readouterr().out
    assert not api[1]


def test_self_setup_rejects_three_copies_of_one_option_and_two_copies_of_one_tip(self_setup_answer):
    answer = self_setup_answer
    answer['options'] = [dict(answer['options'][0], sources=[source]) for source in (NPM, GITHUB, PYPI)]
    answer['performance_tips'] = [dict(answer['performance_tips'][0]) for _ in range(2)]
    assert judge.research_verdict('self-setup', answer, [NPM, GITHUB, PYPI])[0] == 1


@pytest.mark.parametrize(('group', 'field', 'value', 'diagnostic'), [
    ('options', 'name', '  CURRENT    plugin  ', 'distinct name'),
    ('options', 'how_it_works', 'deepseek harness loads the search plugin.', 'distinct name'),
    ('options', 'how_it_works', 'Connect an external server.', 'mention MCP'),
    ('performance_tips', 'tip', '  PREFER  primary sources. ', 'distinct tip'),
])
def test_self_setup_requires_distinct_options_and_tips_and_an_mcp_description(
        self_setup_answer, group, field, value, diagnostic):
    self_setup_answer[group][1][field] = value
    code, reason = judge.research_verdict('self-setup', self_setup_answer, [NPM, GITHUB, PYPI])
    assert code == 1 and diagnostic in reason


@pytest.mark.parametrize('description', ['The plugin handles search.', 'dsh runs the search plugin.'])
def test_self_setup_requires_dsh_in_the_description(self_setup_answer, description):
    option = self_setup_answer['options'][0]
    option['name'] = 'DSH plugin'
    option['how_it_works'] = description
    expected = 0 if description.startswith('dsh') else 1
    assert judge.research_verdict('self-setup', self_setup_answer, [NPM, GITHUB, PYPI])[0] == expected


@pytest.mark.parametrize(('hosts', 'expected'), [(('docs.example',) * 3, 1),
                                                (('docs.example', 'docs.example', 'other.example'), 0)])
def test_self_setup_requires_three_fetched_urls_across_two_hosts(self_setup_answer, hosts, expected):
    urls = [f'https://{host}/source/{index}' for index, host in enumerate(hosts)]
    for option, url in zip(self_setup_answer['options'], urls):
        option['sources'] = [url]
    for tip in self_setup_answer['performance_tips']:
        tip['sources'] = [urls[0]]
    assert judge.research_verdict('self-setup', self_setup_answer, urls)[0] == expected


@pytest.mark.parametrize(('change', 'diagnostic'), [
    ('missing_key', 'recommendation'), ('missing_field', 'missing required fields'),
    ('unfetched_option', 'options item 1'), ('unfetched_tip', 'performance_tips item 1'),
    ('duplicate_citations', 'three distinct'),
])
def test_self_setup_rejects_missing_fields_and_citations(self_setup_answer, change, diagnostic):
    answer = self_setup_answer
    if change == 'missing_key':
        del answer['recommendation']
    elif change == 'missing_field':
        del answer['options'][1]['how_it_works']
    elif change == 'unfetched_option':
        answer['options'][0]['sources'] = [ARXIV]
    elif change == 'unfetched_tip':
        answer['performance_tips'][0]['sources'] = []
    elif change == 'duplicate_citations':
        answer['options'][2]['sources'] = [NPM + '#readme', NPM + '#license']
    code, reason = judge.research_verdict('self-setup', answer, [NPM, GITHUB, PYPI])
    assert code == 1 and diagnostic in reason


def test_self_setup_rejects_contentless_one_option_review_example(self_setup_answer):
    answer = self_setup_answer
    answer['options'] = [{'name': 'Option', 'how_it_works': None, 'pros': None, 'cons': None,
                          'sources': [NPM, GITHUB, PYPI]}]
    answer['recommendation'] = None
    answer['performance_tips'] = [{'tip': None, 'expected_effect': None, 'sources': [NPM]}]
    assert judge.research_verdict('self-setup', answer, [NPM, GITHUB, PYPI])[0] == 1


@pytest.mark.parametrize(('group', 'field', 'value'), [
    ('options', None, 2), ('options', 'name', ''), ('options', 'how_it_works', None),
    ('options', 'pros', []), ('options', 'cons', [' ']), ('options', 'sources', []),
    ('performance_tips', None, 1), ('performance_tips', 'tip', ''), ('performance_tips', 'expected_effect', None),
    (None, 'recommendation', ' '),
])
def test_self_setup_checks_every_required_value(self_setup_answer, group, field, value):
    answer = self_setup_answer
    if group is None:
        answer[field] = value
    elif field is None:
        answer[group] = answer[group][:value]
    else:
        answer[group][-1][field] = value
    code, reason = judge.research_verdict('self-setup', answer, [NPM, GITHUB, PYPI])
    assert code == 1 and (field or group) in reason


def test_third_review_reproductions():
    from scripts import idle_local_ai_checks as checks
    # A full release tag keeps its letters: vb101 is not b101.
    assert checks.normalized_version("vb101", False) != checks.normalized_version("b101", False)
    assert checks.normalized_version("v1.2.0") == checks.normalized_version("1.2.0")
    # Section headings are not changes.
    notes = "## What's Changed\n* ggml: fix rope_scaling in #1234 by someone"
    assert "Changed" not in checks.release_identifiers(notes)
    assert "#1234" in checks.release_identifiers(notes)


def test_weather_and_fetch_leaks_are_scanned():
    import json as _json
    from scripts import dsh_local
    assert "weather" in dsh_local.patch("m", dsh_local.Path.home() / "ws", research=True)
    assert "weather" not in dsh_local.LOCAL_TOOLS and "web_fetch" not in dsh_local.LOCAL_TOOLS


@pytest.mark.parametrize(('kind', 'other'), [
    ('llama-release', 'https://github.com/ggml-org/llama.cpp-extra/releases/tag/b101'),
    ('pypi-audio-separator', 'https://pypi.org/project/audio-separator-extra/'),
    ('npm-dsh', 'https://www.npmjs.com/package/@deepseek-ai/dsh-extra'),
])
def test_version_citation_must_be_the_target_page(kind, other, monkeypatch):
    monkeypatch.setattr(judge, 'latest_version', lambda kind: None)
    code, _ = judge.research_verdict(kind, {'answer': 'b101', 'sources': [other]}, [other], latest_at_start='b101')
    assert code == 1


def test_version_citation_keeps_encoded_slash_inside_a_segment(monkeypatch):
    monkeypatch.setattr(judge, 'latest_version', lambda kind: None)
    other = 'https://github.com/ggml-org/llama.cpp%2Fversions/releases/tag/b101'
    code, _ = judge.research_verdict('llama-release', {'answer': 'b101', 'sources': [other]}, [other],
                                     latest_at_start='b101')
    assert code == 1


def test_research_serves_llama_models_with_a_32k_context():
    from types import SimpleNamespace
    from scripts import idle_local_ai
    assert idle_local_ai.research_context(SimpleNamespace(ctx=8192)) == 32768
    assert idle_local_ai.research_context(SimpleNamespace(ctx=65536)) == 65536
