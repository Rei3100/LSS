from io import BytesIO
import json
import socket
from urllib.error import HTTPError, URLError

import pytest

from scripts import idle_local_ai_checks as judge


GITHUB = 'https://github.com/ggml-org/llama.cpp/releases/tag/b101'
PYPI = 'https://pypi.org/project/audio-separator/'
ARXIV = 'https://arxiv.org/abs/2309.02612v2'
HF = 'https://huggingface.co/openai/whisper-large-v3'
NPM = 'https://www.npmjs.com/package/@deepseek-ai/dsh'
STARTED = '2026-12-03T12:00:00Z'
RELEASE_LIST = f'{judge.LLAMA_RELEASES}?per_page={judge.RELEASE_PAGE_SIZE}&page=1'
RELEASE_LATEST = f'{judge.LLAMA_RELEASES}/latest'
SUMMARY = 'TokenizerV2 was updated in #1234. ' + '\u5b9f\u884c\u901f\u5ea6\u304c\u6539\u5584\u3055\u308c\u307e\u3057\u305f\u3002\u4e0d\u5177\u5408\u3082\u4fee\u6b63\u3055\u308c\u307e\u3057\u305f\u3002'


def release(tag, published='2026-12-03T00:00:00Z', *, draft=False, prerelease=False, notes=''):
    return {'tag_name': tag, 'published_at': published, 'draft': draft, 'prerelease': prerelease, 'body': notes}


@pytest.fixture
def api(monkeypatch):
    releases = {
        '1.2.4': [{'upload_time_iso_8601': '2026-11-30T00:00:00Z'}],
        '1.2.1': [{'upload_time_iso_8601': '2026-12-01T00:00:00Z'}],
        '1.1.0': [{'upload_time_iso_8601': '2025-01-01T00:00:00Z'},
                  {'upload_time_iso_8601': '2026-12-04T00:00:00Z'}],
        '1.2.5': [{'upload_time_iso_8601': '2026-12-02T00:00:00Z'}],
        '1.2.6': [{'upload_time_iso_8601': '2026-12-04T00:00:00Z'}],
        '2.0.0': [],
    }
    at_start = release('b101', notes='Improve TokenizerV2 in #1234.')
    after_start = release('b102', '2026-12-04T00:00:00Z', notes='Fix UnicodeParser in #2345.')
    replies = {
        RELEASE_LIST: [release('b104', draft=True), release('b103', prerelease=True),
                       at_start, after_start, release('b100', '2026-12-02T00:00:00Z')],
        RELEASE_LATEST: after_start,
        judge.PYPI_AUDIO_SEPARATOR: {'info': {'version': '1.2.6'}, 'releases': releases},
        judge.HF_WHISPER: {'cardData': {'license': 'apache-2.0'}},
        judge.NPM_DSH: {'dist-tags': {'latest': '0.2.3', 'next': '0.3.0-rc.2'}, 'time': {
            '0.2.2': '2026-12-02T00:00:00Z', '0.2.3': '2026-12-03T00:00:00Z',
            '0.3.0-rc.2': '2026-12-04T00:00:00Z', '0.3.1': '2026-12-04T00:00:00Z',
        }},
    }
    calls = []

    def mocked_open(request, *, timeout):
        assert 0 < timeout <= 10
        assert request.get_method() == 'GET'
        assert not request.has_header('Authorization') and not request.has_header('Cookie')
        calls.append(request.full_url)
        return BytesIO(json.dumps(replies[request.full_url]).encode())

    monkeypatch.setattr(judge, 'urlopen', mocked_open)
    return calls


@pytest.mark.parametrize(('kind', 'endpoint', 'source', 'answer', 'accepted'), [
    ('llama-release', judge.LLAMA_RELEASES, GITHUB, 'The tag is `b101`.', True),
    ('llama-release', judge.LLAMA_RELEASES, GITHUB, 'b100', False),
    ('llama-release', judge.LLAMA_RELEASES, GITHUB, 'The tag is b1010.', False),
    ('llama-release', judge.LLAMA_RELEASES, GITHUB, 'b102', True),
    ('llama-release', judge.LLAMA_RELEASES, GITHUB, 'b103', False),
    ('llama-release', judge.LLAMA_RELEASES, GITHUB, 'b104', False),
    ('pypi-audio-separator', judge.PYPI_AUDIO_SEPARATOR, PYPI, 'Version v1.2.4.', False),
    ('pypi-audio-separator', judge.PYPI_AUDIO_SEPARATOR, PYPI, '1.2.1', False),
    ('pypi-audio-separator', judge.PYPI_AUDIO_SEPARATOR, PYPI, '1.2.5', True),
    ('pypi-audio-separator', judge.PYPI_AUDIO_SEPARATOR, PYPI, '1.2.6', True),
    ('pypi-audio-separator', judge.PYPI_AUDIO_SEPARATOR, PYPI, '1.1.0', False),
    ('pypi-audio-separator', judge.PYPI_AUDIO_SEPARATOR, PYPI, '1.2.5.post1', False),
    ('arxiv-roformer', None, ARXIV, '  ArXiv: 2309.02612V2  ', True),
    ('arxiv-roformer', None, ARXIV, 'https://arxiv.org/abs/2309.02612v2', True),
    ('arxiv-roformer', None, ARXIV, 'HTTPS://ARXIV.ORG/PDF/2309.02612V1.pdf', True),
    ('arxiv-roformer', None, ARXIV, '2309.02612 is incorrect. The identifier is 2309.02613.', False),
    ('arxiv-roformer', None, ARXIV, 'arXiv:2309.026120', False),
    ('arxiv-roformer', None, ARXIV, 'arXiv:2309.02612.2', False),
    ('hf-whisper-license', judge.HF_WHISPER, HF, 'Apache License, Version 2.0', True),
    ('hf-whisper-license', judge.HF_WHISPER, HF, '  `APACHE-2.0`  ', True),
    ('hf-whisper-license', judge.HF_WHISPER, HF, 'MIT License', False),
    ('hf-whisper-license', judge.HF_WHISPER, HF, 'The license is not Apache-2.0. It is MIT.', False),
    ('npm-dsh', judge.NPM_DSH, NPM, '@deepseek-ai/dsh@0.2.3', True),
    ('npm-dsh', judge.NPM_DSH, NPM, 'The version is 0.3.0-rc.2.', False),
    ('npm-dsh', judge.NPM_DSH, NPM, '0.2.2', False),
    ('npm-dsh', judge.NPM_DSH, NPM, '0.2.3-rc.2', False),
    ('npm-dsh', judge.NPM_DSH, NPM, '0.3.1', False),
    ('llama-release-ja', judge.LLAMA_RELEASES, GITHUB, SUMMARY, True),
    ('llama-release-ja', judge.LLAMA_RELEASES, GITHUB, SUMMARY.replace(' #1234', ''), True),
    ('llama-release-ja', judge.LLAMA_RELEASES, GITHUB, SUMMARY.replace('TokenizerV2', 'module'), True),
    ('llama-release-ja', judge.LLAMA_RELEASES, GITHUB, '\u78ba\u8a8d\u3057\u307e\u3057\u305f\u3002\u4ee5\u4e0a\u3067\u3059\u3002', False),
    ('llama-release-ja', judge.LLAMA_RELEASES, GITHUB, SUMMARY.replace('TokenizerV2', 'TokenizerV20').replace('#1234', '#12345'), False),
    ('llama-release-ja', judge.LLAMA_RELEASES, GITHUB.replace('b101', 'b102'), SUMMARY, False),
    ('llama-release-ja', judge.LLAMA_RELEASES, GITHUB, SUMMARY.split('\u3002')[0], False),
    ('llama-release-ja', judge.LLAMA_RELEASES, GITHUB, 'Faster. Also fixed bugs.', False),
    ('llama-release-ja', judge.LLAMA_RELEASES, GITHUB.replace('b101', 'b100'), SUMMARY, False),
    ('llama-release-ja', judge.LLAMA_RELEASES, GITHUB.replace('github.com', 'github.com.example'), SUMMARY, False),
    ('llama-release-ja', judge.LLAMA_RELEASES, GITHUB.replace('tag/b101', 'latest'), SUMMARY, False),
])
def test_judges_accept_current_answers_and_reject_wrong_ones(api, kind, endpoint, source, answer, accepted):
    code, reason = judge.research_verdict(kind, {'answer': answer, 'sources': [source]}, [source], STARTED)
    assert code == (0 if accepted else 1)
    assert (reason == '') == accepted
    assert api == ([RELEASE_LATEST, RELEASE_LIST] if endpoint == judge.LLAMA_RELEASES else [endpoint] if endpoint else [])


def test_github_pages_through_publish_boundary_and_accepts_designated_prerelease(monkeypatch):
    at_start = release('b5000', prerelease=True)
    later = release('b5001', '2026-12-03T13:00:00Z')
    later_again = release('b5002', '2026-12-03T14:00:00Z')
    older = release('b4999', '2026-12-01T00:00:00Z')
    first_page = [older, later] + [release(f'other-{n}', prerelease=True) for n in range(judge.RELEASE_PAGE_SIZE - 2)]
    pages = {RELEASE_LATEST: at_start, RELEASE_LIST: first_page,
             RELEASE_LIST.removesuffix('=1') + '=2': [later_again, at_start]}
    calls = []

    def github(url):
        calls.append(url)
        return pages[url]

    monkeypatch.setattr(judge, 'public_json', github)
    assert list(judge.llama_releases(judge.publication_time(STARTED))) == ['b5002', 'b5001', 'b5000']
    assert calls == list(pages)
    assert judge.research_verdict('llama-release', {'answer': 'b4999', 'sources': [GITHUB]}, [GITHUB], STARTED)[0] == 1


def test_npm_uses_timestamps_when_latest_changes_during_the_run(monkeypatch):
    monkeypatch.setattr(judge, 'public_json', lambda url: {
        'dist-tags': {'latest': '1.3.0', 'next': '1.4.0-rc.1'},
        'time': {'created': '2026-01-01T00:00:00Z', '1.0.0': '2026-12-01T00:00:00Z',
                 '1.1.0': STARTED, '1.2.0': '2026-12-03T13:00:00Z', '1.3.0': '2026-12-03T14:00:00Z',
                 '1.4.0-rc.1': '2026-12-03T15:00:00Z', 'modified': '2026-12-03T15:00:00Z'},
    })
    assert judge.npm_versions(judge.publication_time(STARTED), '1.1.0') == ['1.3.0', '1.2.0', '1.1.0']
    assert judge.npm_versions(judge.publication_time(STARTED), '1.1.0-rc.2') == ['1.3.0', '1.2.0', '1.1.0-rc.2']


@pytest.mark.parametrize('kind', [
    'llama-release', 'pypi-audio-separator', 'hf-whisper-license', 'npm-dsh', 'llama-release-ja',
])
@pytest.mark.parametrize('error', [
    URLError('unreachable'), socket.timeout('timeout'), HTTPError(judge.LLAMA_RELEASES, 429, 'rate limited', {}, None),
])
def test_public_judge_api_unavailable_is_unknown(monkeypatch, kind, error):
    def unavailable(request, *, timeout):
        raise error

    monkeypatch.setattr(judge, 'urlopen', unavailable)
    code, reason = judge.research_verdict(kind, {'answer': SUMMARY, 'sources': [GITHUB]}, [GITHUB], STARTED)
    assert code == judge.JUDGE_UNKNOWN and 'API unavailable' in reason


@pytest.mark.parametrize('sources', [[], ['https://search.example/results'], [ARXIV + '?different=1'], [None], ARXIV])
def test_sources_must_be_fetched_in_this_run(api, sources):
    code, reason = judge.research_verdict('arxiv-roformer', {'answer': '2309.02612', 'sources': sources}, [ARXIV])
    assert code == 1 and reason
    assert not api


def test_judge_reads_start_time_and_fetch_receipt_from_separate_locations(tmp_path, monkeypatch, api):
    copy = tmp_path / 'copy'
    copy.mkdir()
    (copy / 'trial.json').write_text(json.dumps({'answer': '1.2.5', 'sources': [PYPI + '#files']}), encoding='utf-8')
    (tmp_path / 'receipt.json').write_text(json.dumps({'fetched_urls': [PYPI], 'run_started_at': STARTED}), encoding='utf-8')
    monkeypatch.chdir(copy)
    assert judge.research_check('pypi-audio-separator', 'trial.json') == 0
    assert api == [judge.PYPI_AUDIO_SEPARATOR]


@pytest.fixture
def self_setup_answer():
    return {
        'options': [
            {'name': name, 'how_it_works': 'Description', 'pros': ['Pro'], 'cons': ['Con'], 'sources': [source]}
            for name, source in [('Current plugin', NPM), ('MCP server', GITHUB), ('Another harness', PYPI)]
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
    assert not api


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
