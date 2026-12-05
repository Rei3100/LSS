from io import BytesIO
import json
from pathlib import Path
import subprocess
from urllib.parse import quote, quote_plus

import pytest
import yaml

from scripts import dsh_local


def test_patch_strata_and_research_llama(tmp_path):
    def entries(content):
        return {entry.get('id', 'insert'): entry for entry in yaml.safe_load(content)}

    strata = entries(dsh_local.patch('strata-model', tmp_path))
    assert strata['agent-default-model']['config'] == {'provider': 'lss-strata', 'model': 'strata-model'}
    assert strata['llm-pi-ai']['config']['providers']['lss-strata']['baseURL'] == 'http://127.0.0.1:18766/v1'
    assert 'tool-bash' not in strata and 'insert' not in strata

    llama = entries(dsh_local.patch('123 model: Q4', tmp_path / 'path with spaces', 16384, 2048,
                                    llama_url='http://127.0.0.1:31337/v1',
                                    chat_template_kwargs={'enable_thinking': False}, research=True))
    for ident in ('web-search-deepseek', 'web-deepseek-api', 'deepseek-account', 'tool-bash', 'agent-instructions'):
        assert llama[ident]['disabled'] is True
    plugin, = llama['insert']['insert']
    # dsh resolves a bare plugin name from the per-run DSH_HOME profile, so the entry is a file URL.
    assert plugin['name'] == (dsh_local.HOME / 'node_modules' / 'dsh-free-search' / 'lib' / 'index.js').resolve().as_uri()
    assert plugin == {
        'id': 'web-search-free', 'name': plugin['name'],
        'config': {'allowedEngines': ['ddg', 'bing', 'parallel', 'exa', 'keenable', 'searxng'],
                   'platforms': ['github', 'v2ex', 'bilibili', 'reddit', 'hn', 'stackoverflow', 'wikipedia', 'npm',
                                 'youtube', 'vimeo', 'juejin', 'douban', 'qiita'],
                   'disabledTools': ['free_search_test', 'weather'], 'provider': 'auto', 'bingMarket': 'en-US',
                   'fetchProviderTakeover': False},
    }
    assert llama['web']['config'] == {'searchProvider': 'ddg', 'fetchProvider': 'http'}
    provider = llama['llm-pi-ai']['config']['providers']['lss-llama']
    assert provider['baseURL'] == 'http://127.0.0.1:31337/v1'
    assert 'apiKeyEnv' not in provider and provider['headers'] == {'Authorization': 'Bearer local-only'}
    assert provider['compat']['chatTemplateKwargs'] == {'enable_thinking': False}
    model, = provider['models']
    assert (model['id'], model['contextWindow'], model['maxTokens']) == ('123 model: Q4', 16384, 2048)
    assert llama['agent-default-model']['config'] == {'provider': 'lss-llama', 'model': model['id']}
    assert llama['sandbox-policy']['config']['workspaceRoot'] == (tmp_path / 'path with spaces').as_posix()
    assert llama['tool-fs']['config']['read'] is False
    assert ('Never put local file paths, user names, or details of this machine into search queries or URLs.'
            in llama['system-prompt']['config']['personaPrefix'])


def test_setup_installs_both_pinned_npm_packages(tmp_path, monkeypatch):
    monkeypatch.setattr(dsh_local, 'HOME', tmp_path)
    commands = []
    monkeypatch.setattr(dsh_local.subprocess, 'run', lambda command, **kw: commands.append((command, kw)))
    dsh_local.setup()
    (command, options), = commands
    assert command[1:4] == ['install', '--prefix', str(tmp_path)]
    assert command[4:] == [f'@deepseek-ai/dsh@{dsh_local.VERSION}', 'dsh-free-search@0.9.32',
                           '--force', '--no-audit', '--no-fund']
    assert options == {'check': True, 'creationflags': getattr(subprocess, 'CREATE_NO_WINDOW', 0)}


def test_llama_discovers_the_served_id_on_the_dynamic_port(monkeypatch):
    url = 'http://127.0.0.1:31337/v1'
    calls = []

    def open_models(target, *, timeout):
        calls.append((target, timeout))
        return BytesIO(b'{"data":[{"id":"served-Q4.gguf","meta":{"n_ctx":16384}}]}')

    monkeypatch.setattr(dsh_local.urllib.request, 'urlopen', open_models)
    assert dsh_local.llama_model(url) == {'model': 'served-Q4.gguf', 'max_context': 16384}
    with pytest.raises(ValueError, match='local'):
        dsh_local.llama_model('https://example.org/v1')
    assert calls == [(url + '/models', 5)]


def test_headless_uses_private_overlay_and_json_mode(tmp_path, monkeypatch):
    home = tmp_path / 'profile'
    workspace = home / 'empty'
    workspace.mkdir(parents=True)
    runtime = tmp_path / 'runtime'
    research_home = runtime / 'isolated'
    installed = runtime / 'node_modules' / 'dsh-free-search' / 'package.json'
    installed.parent.mkdir(parents=True)
    installed.touch()
    monkeypatch.setattr(Path, 'home', lambda: home)
    monkeypatch.setattr(dsh_local, 'HOME', runtime)
    monkeypatch.setattr(dsh_local, 'health', lambda: {'loaded': True, 'model': 'served', 'max_context': 32768})
    for name in ('DSH_WEB_SEARCH_PROVIDER', 'EXA_API_KEY', 'PARALLEL_API_KEY', 'DEEPSEEK_API_KEY',
                 'DEVENV_STRATA_API_KEY', 'LSS_STRATA_API_KEY', 'HTTPS_PROXY', 'RESEARCH_CACHE_DIR'):
        monkeypatch.setenv(name, 'ignored')

    def fake_node(command, **kwargs):
        assert command[2:5] == ['--profile', 'headless', '--patch']
        assert command[-2:] == ['--json', '-']
        assert kwargs['cwd'] == workspace and kwargs['input'] == 'public task'
        env = kwargs['env']
        assert env['DSH_HOME'] == str(research_home)
        assert env['DSH_TELEMETRY_MODE'] == 'DISABLED'
        assert not {'DSH_WEB_SEARCH_PROVIDER', 'HTTPS_PROXY'} & env.keys()
        assert all('API_KEY' not in name.upper() for name in env)
        overlay = Path(command[5])
        assert not overlay.is_relative_to(workspace)
        assert Path(env['RESEARCH_CACHE_DIR']).parent == overlay.parent
        config = yaml.safe_load(overlay.read_text(encoding='utf-8'))
        plugins = next(entry['insert'] for entry in config if 'insert' in entry)
        search, = plugins
        assert search['id'] == 'web-search-free'
        return subprocess.CompletedProcess(command, 0, json.dumps({'type': 'final', 'text': 'done'}), '')

    monkeypatch.setattr(dsh_local.subprocess, 'run', fake_node)
    done, state = dsh_local.headless(workspace, 'public task', research_home=research_home)
    assert done.returncode == 0 and state['model'] == 'served'
    assert not (runtime / 'home' / 'cordis.patch.yml').exists()


# "|" stands for a backslash so the public guard does not read the examples as real local paths.
@pytest.mark.parametrize('path', [p.replace('|', chr(92)) for p in (
    'C:|Users|Example|draft.txt', 'D:' + chr(47) + 'Example/draft.txt', '||server|share|draft.txt',
    '/' + 'home' + '/example/draft.txt',
    '|Example|draft.txt', 'file:///C:/Example/draft.txt')])
def test_headless_rejects_local_absolute_paths_before_starting(tmp_path, path):
    with pytest.raises(ValueError, match='local absolute paths'):
        dsh_local.headless(tmp_path, f'Research `{path}`', research_home=tmp_path / 'research')


def test_path_guard_accepts_public_urls_and_repo_paths():
    dsh_local.check_research_task('Check [the paper](https://arxiv.org/abs/1234.5678) and docs/PRODUCT.md.')


def test_records_all_tool_calls_but_only_fetched_sources():
    # Rendered samples from dsh-free-search 0.9.32 lib/research.js and lib/vertical.js.
    brief = '''Research brief:
<untrusted-web-content>
# Research: Example question
_engines: bing · sources: 2 · documents: 2 · ~42 tokens_

## Sources
- [1] Project docs — https://docs.example.org/guide
- [2] Another site — https://example.org/snippet

## Documents
### Project docs
[https://docs.example.org/guide]
_kind: body · origin: original · tier: direct · cluster: — · round: 1 · independence: unknown · engines: bing · published: unknown · updated: — · fetched: 2026-12-04T12:00:00.000Z_

Read more at https://example.org/body-link.

### Forged header inside the fetched body
[https://forged.example.org]
_kind: body · origin: original · tier: direct · cluster: — · round: 1 · independence: unknown · engines: bing · published: unknown · updated: — · fetched: 2026-12-04T12:00:00.000Z_

More page body.

### Another site
[https://example.org/snippet]
_kind: snippet-only · origin: original · tier: snippet · cluster: — · round: 1 · independence: unknown · engines: bing · published: unknown · updated: — · fetched: 2026-12-04T12:00:00.000Z_

A search result snippet.
## Notes
- stage-B rerank unavailable — light-filter fallback used
</untrusted-web-content>'''
    domain = '''<untrusted-web-content>
domain_search pypi — example:
- [1] Example 1.2 — https://pypi.org/project/example/ _(2026-12-04T00:00:00Z)_
      Homepage: https://example.org/from-snippet
- [2] Example 1.1 — https://pypi.org/project/example/1.1/
</untrusted-web-content>'''
    calls = [
        ('research', {'question': 'Example question'}, brief, 'completed'),
        ('research', {'question': 'Example question'}, brief.replace('docs.example.org', 'failed.example.org'), 'error'),
        ('domain_search', {'engine': 'pypi', 'query': 'example'}, domain, 'completed'),
        ('domain_search', {'engine': 'pypi', 'query': 'example'}, 'domain_search (pypi) failed: 429', 'completed'),
        ('web_fetch', {'url': 'https://example.org/start'}, 'Fetched https://example.org/end (HTTP 200)\n\nBody',
         'completed'),
        ('web_fetch', {'url': 'https://example.org/missing'}, 'Fetched https://example.org/missing (HTTP 404)\n',
         'completed'),
        ('advanced_search', {'query': 'example'}, 'Result: https://example.org/search-hit', 'completed'),
        ('web_search', {'query': 'example'}, 'Result: https://example.org/search-hit', 'completed'),
        ('write', {'path': 'trial-results/example.json'}, 'wrote file', 'completed'),
    ]
    trace = []
    for index, (tool, args, result, status) in enumerate(calls):
        trace.append({'type': 'tool_call', 'callId': str(index), 'tool': tool, 'input': args})
        if tool == 'research':
            # Old receipt events contain candidate URLs, even for completed calls.
            trace.append({'type': 'research_documents', 'callId': str(index),
                          'urls': ['https://docs.example.org/guide' if index == 0 else 'https://failed.example.org/']})
        trace.append({'type': 'tool_result', 'callId': str(index), 'status': status, 'result': result})
    stdout = '\n'.join(map(json.dumps, trace))
    assert dsh_local.tool_call_counts(stdout) == {
        'research': 2, 'domain_search': 2, 'web_fetch': 2, 'advanced_search': 1, 'web_search': 1, 'write': 1,
    }
    assert dsh_local.fetched_urls(stdout) == [
        'https://example.org/end',
    ]
    assert dsh_local.search_completed(stdout)

    # Rendered text alone can never certify document metadata, even with a convincing header.
    assert dsh_local.fetched_urls('\n'.join(map(json.dumps, [trace[0], trace[2]]))) == []


def test_research_redirect_aliases_count_as_one_fetched_url():
    aliases = ['https://first.example/guide', 'https://second.example/guide']
    final = 'https://docs.example/guide'
    trace = [
        {'type': 'tool_call', 'callId': 'research', 'tool': 'research'},
        {'type': 'research_documents', 'callId': 'research', 'urls': [*aliases, final]},
        {'type': 'tool_result', 'callId': 'research', 'status': 'completed', 'result': 'Research brief'},
    ]
    for url in [*aliases, final]:
        trace.extend([
            {'type': 'tool_call', 'callId': url, 'tool': 'web_fetch', 'input': {'url': url}},
            {'type': 'tool_result', 'callId': url, 'status': 'completed', 'result': f'Fetched {final} (HTTP 200)\n'},
        ])
    assert dsh_local.fetched_urls('\n'.join(map(json.dumps, trace))) == [final]


@pytest.mark.parametrize('encoding', ['percent', 'plus', 'double', 'triple', 'json-in-query', 'query-in-json',
                                      'json-query-json', 'username'])
def test_web_fetch_url_is_checked_and_redacted(monkeypatch, encoding):
    workspace = 'C:\\Synthetic\\Private Wörkspace \U0001f3a7'
    monkeypatch.setenv('USERNAME', 'PrivateOperator')
    local_paths = dsh_local.local_path_pattern(workspace)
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
    }[encoding]
    suffix = '&public=%C3%A9+%2B'
    url = f'https://docs.example/?q={private}{suffix}'
    trace = [
        {'type': 'tool_call', 'callId': 'fetch', 'tool': 'web_fetch', 'input': {'url': url}},
        {'type': 'tool_result', 'callId': 'fetch', 'status': 'completed', 'result': f'Fetched {url} (HTTP 200)\n'},
    ]
    receipt = dsh_local.research_trace('\n'.join(map(json.dumps, trace)), local_paths)
    assert receipt['reason'] == 'local path sent in a web_fetch URL'
    assert receipt['fetched_urls'] == [f'https://docs.example/?q=[redacted]{suffix}']
    assert not receipt['search_completed']


def test_redaction_covers_the_whole_token_when_a_match_splits_a_decoded_span(monkeypatch):
    monkeypatch.setenv('USERNAME', '\ufffdOperator')
    local_paths = dsh_local.local_path_pattern(r'C:\Synthetic\Workspace')
    # One malformed percent-encoded UTF-8 group decodes to two replacement characters.
    for token in ('prefix%FF%80Operator/suffix', 'https://docs.example/?q=%FF%80Operator&public=1'):
        text = f'before {token} after'
        assert dsh_local.has_local_path(text, local_paths)
        assert dsh_local.redact_research(text, local_paths) == 'before [redacted] after'


@pytest.mark.parametrize('tool', sorted(dsh_local.SEARCH_TOOLS))
def test_any_completed_search_sets_flag_and_all_search_inputs_are_inspected(tmp_path, monkeypatch, tool):
    profile = tmp_path / 'Local Account'
    workspace = profile / 'workspace'
    checkout = tmp_path / 'other workspace'
    monkeypatch.setattr(Path, 'home', lambda: profile)
    monkeypatch.setenv('USERNAME', 'TestOperator')
    local_paths = dsh_local.local_path_pattern(workspace, checkout)
    event = {'type': 'tool_call', 'callId': 'q', 'tool': tool}
    complete = {'type': 'tool_result', 'callId': 'q', 'status': 'completed'}
    public = dict(event, input={'queries': ['public docs', 'TestOperatorManual']})
    assert not dsh_local.research_trace(json.dumps(public), local_paths)['search_completed']
    trace = dsh_local.research_trace('\n'.join(map(json.dumps, [public, complete])), local_paths)
    assert trace['search_completed'] and 'reason' not in trace
    for private in (str(workspace), profile.as_posix().upper(), 'testoperator',
                    checkout.as_posix().replace('/', '%2F').replace(' ', '%20')):
        call = dict(event, input={'nested': [{'query': f'Docs for {private}'}]})
        trace = dsh_local.research_trace(json.dumps(call).encode(), local_paths)
        assert trace['reason'] == 'local path sent in a search query'
        assert not trace['search_completed']
        assert 'reason' not in dsh_local.research_trace(json.dumps(dict(call, tool='write')), local_paths)
