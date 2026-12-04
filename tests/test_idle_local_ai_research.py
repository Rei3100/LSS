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
SUMMARY = '\u5b9f\u884c\u901f\u5ea6\u304c\u6539\u5584\u3055\u308c\u307e\u3057\u305f\u3002\u4e0d\u5177\u5408\u3082\u4fee\u6b63\u3055\u308c\u307e\u3057\u305f\u3002'


@pytest.fixture
def api(monkeypatch):
    releases = {
        '1.2.4': [{'upload_time_iso_8601': '2026-11-30T00:00:00Z'}],
        '1.2.1': [{'upload_time_iso_8601': '2026-12-01T00:00:00Z'}],
        '1.1.0': [{'upload_time_iso_8601': '2025-01-01T00:00:00Z'},
                  {'upload_time_iso_8601': '2026-12-04T00:00:00Z'}],
        '1.2.5': [{'upload_time_iso_8601': '2026-12-02T00:00:00Z'}],
        '2.0.0': [],
    }
    replies = {
        judge.LLAMA_RELEASES: [{'tag_name': f'b{tag}'} for tag in range(110, 99, -1)],
        judge.PYPI_AUDIO_SEPARATOR: {'info': {'version': '1.2.5'}, 'releases': releases},
        judge.HF_WHISPER: {'cardData': {'license': 'apache-2.0'}},
        judge.NPM_DSH: {'dist-tags': {'latest': '0.2.3', 'next': '0.3.0-rc.2', 'beta': '0.3.1'}},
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
    ('pypi-audio-separator', judge.PYPI_AUDIO_SEPARATOR, PYPI, 'Version v1.2.4.', True),
    ('pypi-audio-separator', judge.PYPI_AUDIO_SEPARATOR, PYPI, '1.2.1', True),
    ('pypi-audio-separator', judge.PYPI_AUDIO_SEPARATOR, PYPI, '1.1.0', False),
    ('pypi-audio-separator', judge.PYPI_AUDIO_SEPARATOR, PYPI, '1.2.4.post1', False),
    ('arxiv-roformer', None, ARXIV, 'See https://arxiv.org/abs/2309.02612v2.', True),
    ('arxiv-roformer', None, ARXIV, 'arXiv:2309.026120', False),
    ('arxiv-roformer', None, ARXIV, 'arXiv:2309.02612.2', False),
    ('hf-whisper-license', judge.HF_WHISPER, HF, 'Apache License, Version 2.0.', True),
    ('hf-whisper-license', judge.HF_WHISPER, HF, '`apache-2.0`', True),
    ('hf-whisper-license', judge.HF_WHISPER, HF, 'MIT License', False),
    ('npm-dsh', judge.NPM_DSH, NPM, '@deepseek-ai/dsh@0.2.3', True),
    ('npm-dsh', judge.NPM_DSH, NPM, 'The version is 0.3.0-rc.2.', True),
    ('npm-dsh', judge.NPM_DSH, NPM, '0.2.3-rc.2', False),
    ('npm-dsh', judge.NPM_DSH, NPM, '0.3.1', False),
    ('llama-release-ja', judge.LLAMA_RELEASES, GITHUB, SUMMARY, True),
    ('llama-release-ja', judge.LLAMA_RELEASES, GITHUB, SUMMARY.split('\u3002')[0], False),
    ('llama-release-ja', judge.LLAMA_RELEASES, GITHUB, 'Faster. Also fixed bugs.', False),
    ('llama-release-ja', judge.LLAMA_RELEASES, GITHUB.replace('b101', 'b100'), SUMMARY, False),
    ('llama-release-ja', judge.LLAMA_RELEASES, GITHUB.replace('github.com', 'github.com.example'), SUMMARY, False),
    ('llama-release-ja', judge.LLAMA_RELEASES, GITHUB.replace('tag/b101', 'latest'), SUMMARY, False),
])
def test_judges_accept_current_answers_and_reject_wrong_ones(api, kind, endpoint, source, answer, accepted):
    code, reason = judge.research_verdict(kind, {'answer': answer, 'sources': [source]}, [source])
    assert code == (0 if accepted else 1)
    assert (reason == '') == accepted
    assert api == ([endpoint] if endpoint else [])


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
    code, reason = judge.research_verdict(kind, {'answer': SUMMARY, 'sources': [GITHUB]}, [GITHUB])
    assert code == judge.JUDGE_UNKNOWN and 'API unavailable' in reason


@pytest.mark.parametrize('sources', [[], ['https://search.example/results'], [ARXIV + '?different=1'], [None], ARXIV])
def test_sources_must_be_fetched_in_this_run(api, sources):
    code, reason = judge.research_verdict('arxiv-roformer', {'answer': '2309.02612', 'sources': sources}, [ARXIV])
    assert code == 1 and reason
    assert not api


def test_judge_reads_answer_and_fetch_receipt_from_separate_locations(tmp_path, monkeypatch):
    copy = tmp_path / 'copy'
    copy.mkdir()
    (copy / 'trial.json').write_text(json.dumps({'answer': '2309.02612',
                                                 'sources': [ARXIV + '#abstract']}), encoding='utf-8')
    (tmp_path / 'receipt.json').write_text(json.dumps({'fetched_urls': [ARXIV]}), encoding='utf-8')
    monkeypatch.chdir(copy)
    assert judge.research_check('arxiv-roformer', 'trial.json') == 0


@pytest.fixture
def self_setup_answer():
    return {
        'options': [
            {'name': name, 'how_it_works': 'Description', 'pros': ['Pro'], 'cons': ['Con'], 'sources': [source]}
            for name, source in [('Current plugin', NPM), ('MCP server', GITHUB), ('Another harness', PYPI)]
        ],
        'recommendation': 'Use the current plugin.',
        'performance_tips': [{'tip': 'Prefer primary sources.', 'expected_effect': 'Fewer calls.', 'sources': [NPM]}],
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
