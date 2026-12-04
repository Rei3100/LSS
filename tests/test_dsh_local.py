from io import BytesIO
import json
from pathlib import Path
import subprocess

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
                   'provider': 'auto', 'bingMarket': 'en-US'},
    }
    assert llama['web']['config'] == {'searchProvider': 'ddg', 'fetchProvider': 'fs-quality-fetch'}
    provider = llama['llm-pi-ai']['config']['providers']['lss-llama']
    assert provider['baseURL'] == 'http://127.0.0.1:31337/v1'
    assert 'apiKeyEnv' not in provider and provider['headers'] == {'Authorization': 'Bearer local-only'}
    assert provider['compat']['chatTemplateKwargs'] == {'enable_thinking': False}
    model, = provider['models']
    assert (model['id'], model['contextWindow'], model['maxTokens']) == ('123 model: Q4', 16384, 2048)
    assert llama['agent-default-model']['config'] == {'provider': 'lss-llama', 'model': model['id']}
    assert llama['sandbox-policy']['config']['workspaceRoot'] == (tmp_path / 'path with spaces').as_posix()
    assert llama['tool-fs']['config']['read'] is False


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
        assert 'web-search-free' in overlay.read_text(encoding='utf-8')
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
        trace.extend(({'type': 'tool_call', 'callId': str(index), 'tool': tool, 'input': args},
                      {'type': 'tool_result', 'callId': str(index), 'status': status, 'result': result}))
    stdout = '\n'.join(map(json.dumps, trace))
    assert dsh_local.tool_call_counts(stdout) == {
        'research': 2, 'domain_search': 2, 'web_fetch': 2, 'advanced_search': 1, 'web_search': 1, 'write': 1,
    }
    assert dsh_local.fetched_urls(stdout) == [
        'https://docs.example.org/guide', 'https://pypi.org/project/example/', 'https://pypi.org/project/example/1.1/',
        'https://example.org/start', 'https://example.org/end',
    ]
