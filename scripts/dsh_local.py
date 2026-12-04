r"""Run DeepSeek Harness (dsh) headless against Strata or a local llama.cpp server.

    python scripts/dsh_local.py setup
    python scripts/dsh_local.py run --workspace C:/Users/<you>/<dir> --judge "<cmd that exits 0 when right>" "<task text>"

dsh is the agent loop (reads and edits files, runs commands); Strata (``strata_dev.py run``, 32k context, port
18766) is the model. This is a second kind of delegated work, ``harness``, next to ``strata_task.py``'s one-function
drafts: the ledger (``strata_ledger.py gate harness``) decides whether it pays. The judge, not dsh's own report,
decides PASS. dsh files live in ``<DEVENV_WORK_ROOT>/local-ai-runtimes/dsh`` (own ``DSH_HOME``, telemetry and the
DeepSeek account/search plugins disabled); nothing of the image-generation setup is touched.

The workspace must sit under the user profile: dsh's Windows sandbox cannot grant itself write access to a folder
outside it (``SetNamedSecurityInfoW failed (Win32 5)``) and then refuses every shell command.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
try:
    from . import devenv_vars
except ImportError:
    import devenv_vars

HOME = Path(devenv_vars.get('WORK_ROOT') or Path.home() / '.lss-work') / 'local-ai-runtimes' / 'dsh'
BIN = HOME / 'node_modules' / '@deepseek-ai' / 'dsh' / 'lib' / 'bin.js'
VERSION = '0.2.1-rc.5'
SEARCH_PLUGIN = 'dsh-free-search'
SEARCH_VERSION = '0.9.32'
SEARCH_ENGINES = ('ddg', 'bing', 'parallel', 'exa', 'keenable', 'searxng')
SEARCH_PLATFORMS = ('github', 'v2ex', 'bilibili', 'reddit', 'hn', 'stackoverflow', 'wikipedia', 'npm',
                    'youtube', 'vimeo', 'juejin', 'douban', 'qiita')
SEARCH_TOOLS = frozenset(('web_search', 'advanced_search', 'multi_search', 'domain_search', 'platform_search',
                          'research', 'video_search'))
RESEARCH_SETUP = 'dsh research setup required; run scripts/dsh_local.py setup'
SEARCH_PATH_LEAK = 'local path sent in a search query'

# Headless flattens tool results to text. Read the exact metadata fields used by
# the research document headers before untrusted bodies are joined into that text.
RESEARCH_RECEIPT_PLUGIN = '''\
export const name = "research-receipt";
export function apply(ctx) {
  ctx.on("tools/result", (execution, result) => {
    if (execution.name !== "research" || result.isError) return;
    const documents = result.value?.documents;
    if (!Array.isArray(documents)) return;
    const urls = documents.filter(document => document.kind === "body" && document.text_origin === "original")
      .map(document => document.url);
    process.stdout.write(JSON.stringify({type: "research_documents", callId: execution.callId, urls}) + "\\n");
  });
}
'''
PORT = 18766
STRATA_URL = f'http://127.0.0.1:{PORT}/v1'
DISABLED = ('account-controller', 'session-telemetry-otel', 'desktop-product-telemetry', 'deepseek-account',
            'llm-deepseek', 'llm-deepseek-account', 'web-search-deepseek', 'web-deepseek-api')
RESEARCH_DISABLED = ('tool-bash', 'tool-pwsh', 'tool-jobs', 'tool-fs-search', 'tool-plugin-manager', 'tool-skill',
                     'tool-subagent', 'tool-subagent-fork', 'tool-subagent-control', 'tool-subagent-list-agents',
                     'tool-workflow', 'mcp-resources', 'session-title-llm', 'agent-instructions')


def patch(model_id, workspace, context=32768, max_tokens=8192, *, llama_url=None,
          chat_template_kwargs=None, research=False, research_receipt=None):
    provider = 'lss-llama' if llama_url else 'lss-strata'
    display = 'llama.cpp' if llama_url else 'Strata'
    model = json.dumps(model_id, ensure_ascii=False)
    lines = []
    for ident in DISABLED + (RESEARCH_DISABLED if research else ()):
        lines += [f'- id: {ident}', '  disabled: true']
    lines += ['- id: llm-pi-ai', '  config:', '    providers:', f'      {provider}:',
              f'        displayName: {display} (LSS development)', '        api: openai-completions',
              f'        baseURL: {llama_url or STRATA_URL}']
    if research:
        # pi-ai accepts an explicit Authorization header for the loopback model, without a credential environment variable.
        lines += ['        headers:', '          Authorization: Bearer local-only']
    else:
        lines += ['        apiKeyEnv: LSS_STRATA_API_KEY']
    if llama_url:
        lines += ['        compat:', '          supportsDeveloperRole: false', '          supportsStore: false',
                  '          maxTokensField: max_tokens']
        if chat_template_kwargs:
            lines.append(f'          chatTemplateKwargs: {json.dumps(chat_template_kwargs)}')
    lines += ['        models:', f'        - id: {model}', f'          name: {model}',
              f'          contextWindow: {context}', f'          maxTokens: {max_tokens}', '          input: [text]',
              '- id: agent-default-model', '  config:', f'    provider: {provider}', f'    model: {model}',
              '- id: sandbox-policy', '  config:', '    mode: workspace-write',
              f'    workspaceRoot: {json.dumps(Path(workspace).resolve().as_posix(), ensure_ascii=False)}']
    if research:
        # The plugin takes over even the built-in http provider unless takeover is disabled.
        # Its browser renderer is reachable only through the plugin's fetch provider.
        lines += ['- insert:', '  - id: web-search-free', f'    name: {json.dumps((HOME / "node_modules" / SEARCH_PLUGIN / "lib" / "index.js").resolve().as_uri())}',
                  '    config:', f'      allowedEngines: {json.dumps(SEARCH_ENGINES)}',
                  f'      platforms: {json.dumps(SEARCH_PLATFORMS)}', '      disabledTools: [free_search_test]',
                  '      provider: auto', '      bingMarket: en-US', '      fetchProviderTakeover: false']
        if research_receipt is not None:
            lines += ['  - id: research-receipt', f'    name: {json.dumps(research_receipt.resolve().as_uri())}']
        lines += ['- id: web', '  config:', '    searchProvider: ddg', '    fetchProvider: http',
                  '- id: tools', '  config:', '    mode: native',
                  '- id: tool-fs', '  config:', '    read: false', '    readImage: false', '    edit: false',
                  '- id: tool-web', '  config:', '    searchMaxResults: 5', '    searchMaxQueries: 3',
                  '    fetchMaxOutputChars: 8000', '- id: system-prompt', '  config:',
                  '    personaPrefix: You research public technical questions and write a sourced answer.']
    return '\n'.join(lines) + '\n'


def health():
    with urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=5) as response:
        return json.load(response)


def llama_model(url, context=None):
    if not re.fullmatch(r'http://127\.0\.0\.1:[0-9]{1,5}/v1', url):
        raise ValueError('llama.cpp URL must be the local http://127.0.0.1:<port>/v1 endpoint')
    with urllib.request.urlopen(f'{url}/models', timeout=5) as response:
        model, = json.load(response)['data']
    context = context or model.get('meta', {}).get('n_ctx')
    if not isinstance(context, int) or context < 1024:
        raise ValueError('Pass --context with the context configured for llama.cpp')
    return {'model': model['id'], 'max_context': context}


def check_workspace(workspace):
    resolved = Path(workspace).resolve()
    if Path.home().resolve() not in resolved.parents:
        raise ValueError(f'workspace must be under {Path.home()} (dsh sandbox limit): {resolved}')
    return resolved


def setup():
    HOME.mkdir(parents=True, exist_ok=True)
    npm = 'npm.cmd' if os.name == 'nt' else 'npm'
    subprocess.run([npm, 'install', '--prefix', str(HOME), f'@deepseek-ai/dsh@{VERSION}',
                    f'{SEARCH_PLUGIN}@{SEARCH_VERSION}', '--force', '--no-audit', '--no-fund'],
                   check=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))


def check_research_task(task):
    text = re.sub(r'''\bhttps?://[^\s<>"'`\\]+''', '', task, flags=re.IGNORECASE)
    if re.search(r'''\b(?:file:|[a-z]:[\\/])|(?<![\w./\\-])[\\/][^\s<>"'`]''', text, flags=re.IGNORECASE):
        raise ValueError('A research task cannot contain local absolute paths')


def research_installed():
    return (HOME / 'node_modules' / SEARCH_PLUGIN / 'package.json').is_file()


def headless(workspace, task, timeout=1800, *, llama_url=None, context=None, max_tokens=8192,
             chat_template_kwargs=None, research_home=None):
    if research_home is not None:
        check_research_task(task)
        if not research_installed():
            raise RuntimeError(RESEARCH_SETUP)
    workspace = check_workspace(workspace)
    state = llama_model(llama_url, context) if llama_url else health()
    if not llama_url and (state.get('max_context', 0) < 32768 or not state.get('loaded')):
        raise RuntimeError('Strata is not serving a loaded model with a 32k context (strata_dev.py run, launch 32k)')
    home = research_home if research_home is not None else HOME / 'home'
    home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if research_home is not None:
        # A trial starts with only the process and OS settings Node needs, and no account or proxy credentials.
        keys = {'PATH', 'PATHEXT', 'SYSTEMROOT', 'WINDIR', 'SYSTEMDRIVE', 'COMSPEC', 'NUMBER_OF_PROCESSORS',
                'USERPROFILE', 'APPDATA', 'LOCALAPPDATA', 'TEMP', 'TMP'}
        env = {key: value for key, value in env.items() if key.upper() in keys}
    env.update(DSH_HOME=str(home), DSH_TELEMETRY_MODE='DISABLED')
    if research_home is None:
        env = devenv_vars.child_env(env, STRATA_API_KEY='local-only')
    served_context = state['max_context']
    with tempfile.TemporaryDirectory(prefix='run-', dir=home) as temp:
        research_receipt = None
        if research_home is not None:
            env['RESEARCH_CACHE_DIR'] = str(Path(temp) / 'research-cache')
            research_receipt = Path(temp) / 'research-receipt.mjs'
            research_receipt.write_text(RESEARCH_RECEIPT_PLUGIN, encoding='utf-8')
        overlay = Path(temp) / 'cordis.patch.yml'
        overlay.write_text(patch(state['model'], workspace, served_context, min(max_tokens, served_context // 2),
                                 llama_url=llama_url, chat_template_kwargs=chat_template_kwargs,
                                 research=research_home is not None, research_receipt=research_receipt), encoding='utf-8')
        command = ['node', str(BIN), '--profile', 'headless', '--patch', str(overlay), '--json', '-']
        done = subprocess.run(command, cwd=workspace, env=env, input=task, capture_output=True, text=True,
                              encoding='utf-8', errors='replace', timeout=timeout,
                              creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    return done, state


def events(stdout):
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            yield event


def tool_call_counts(stdout):
    return dict(Counter(event['tool'] for event in events(stdout)
                        if event.get('type') == 'tool_call' and isinstance(event.get('tool'), str)))


def fetched_urls(stdout):
    calls = {}
    documents = {}
    fetched = {}
    for event in events(stdout):
        call_id = event.get('callId')
        if not isinstance(call_id, str):
            continue
        if event.get('type') == 'tool_call' and event.get('tool') in ('web_fetch', 'research'):
            calls[call_id] = event['tool']
        elif event.get('type') == 'research_documents' and calls.get(call_id) == 'research':
            urls = event.get('urls')
            if isinstance(urls, list):
                documents[call_id] = [url for url in urls if isinstance(url, str) and re.fullmatch(r'https?://\S+', url)]
        elif event.get('type') == 'tool_result' and call_id in calls:
            tool = calls.pop(call_id)
            result = event.get('result')
            urls = documents.pop(call_id, ())
            if event.get('status') != 'completed':
                continue
            if tool == 'web_fetch' and isinstance(result, str):
                # The pinned tool-web renderer supplies this header before the untrusted page contents.
                match = re.match(r'Fetched (https?://\S+) \(HTTP 2[0-9]{2}\)\r?\n', result)
                if match:
                    fetched[match[1]] = None
            elif tool == 'research':
                fetched.update(dict.fromkeys(urls))
    return list(fetched)


def search_completed(stdout):
    searches = set()
    for event in events(stdout):
        call_id = event.get('callId')
        if not isinstance(call_id, str):
            continue
        if event.get('type') == 'tool_call' and event.get('tool') in SEARCH_TOOLS:
            searches.add(call_id)
        if event.get('type') == 'tool_result' and event.get('status') == 'completed' and call_id in searches:
            return True
    return False


def local_path_pattern(*paths):
    profile = Path.home()
    paths = sorted({str(path) for path in (*paths, profile) if path}, key=len, reverse=True)
    # Headless output and model answers can contain Windows, slash-normalized or JSON-escaped paths.
    separator = r'(?:[\\/]+|%2f|%5c)'
    patterns = [separator.join(re.escape(part).replace(r'\ ', r'(?: |%20)')
                               for part in re.split(r'[\\/]+', path)) for path in paths]
    names = {profile.name, os.environ.get('USERNAME', '')} - {''}
    patterns.extend(rf'(?<!\w){re.escape(name)}(?!\w)' for name in sorted(names, key=len, reverse=True))
    return re.compile('|'.join(patterns), flags=re.IGNORECASE)


def redact_research(value, local_paths):
    if isinstance(value, str):
        return local_paths.sub('[redacted]', value)
    if isinstance(value, list):
        return [redact_research(item, local_paths) for item in value]
    if isinstance(value, dict):
        return {key: redact_research(item, local_paths) for key, item in value.items()}
    return value


def research_trace(stdout, local_paths=None):
    # subprocess.TimeoutExpired can carry bytes even when text mode was requested.
    if isinstance(stdout, bytes):
        stdout = stdout.decode('utf-8', errors='replace')
    trace = {'fetched_urls': fetched_urls(stdout), 'search_completed': search_completed(stdout),
             'tool_calls': tool_call_counts(stdout)}
    if local_paths is not None:
        for event in events(stdout):
            if event.get('type') == 'tool_call' and event.get('tool') in SEARCH_TOOLS:
                arguments = json.dumps(event.get('input'), ensure_ascii=False)
                if local_paths.search(arguments):
                    trace['reason'] = SEARCH_PATH_LEAK
                    break
        trace = redact_research(trace, local_paths)
        trace['tool_calls'] = {local_paths.sub('[redacted]', tool): count
                               for tool, count in trace['tool_calls'].items()}
    return trace


def run(workspace, task, judge, timeout=1800, ledger=True, *, llama_url=None, context=None):
    workspace = check_workspace(workspace)
    start = time.monotonic()
    done, state = headless(workspace, task, timeout, llama_url=llama_url, context=context)
    verdict = subprocess.run(judge, cwd=workspace, shell=True, capture_output=True, text=True, encoding='utf-8',
                             creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    seconds = round(time.monotonic() - start, 1)
    status = 'PASS' if verdict.returncode == 0 else 'FAIL'
    if ledger:
        import strata_ledger

        out = workspace / '.dsh-run.json'
        out.write_text(json.dumps({'identity': {'engine': state['model']}, 'tasks': [
            {'id': task[:60], 'kind': 'harness', 'status': status, 'attempts': 1, 'tokens': 0, 'seconds': seconds}]}),
            encoding='utf-8')
        strata_ledger.ingest(out)
        out.unlink()
    answer = next((event['text'] for event in events(done.stdout) if event.get('type') == 'final'), '')
    print(json.dumps({'status': status, 'seconds': seconds, 'dsh_exit': done.returncode,
                      'model': state['model'], 'context': state['max_context'], 'answer': answer[-600:],
                      **research_trace(done.stdout),
                      'dsh_stderr': done.stderr[-600:],
                      'judge_tail': (verdict.stdout + verdict.stderr)[-400:]},
                     ensure_ascii=False))
    return 0 if status == 'PASS' else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('setup')
    go = sub.add_parser('run')
    go.add_argument('--workspace', required=True)
    go.add_argument('--judge', required=True)
    go.add_argument('--timeout', type=int, default=1800)
    go.add_argument('--llama-url', help='local llama.cpp base URL printed by local_llm.py serve')
    go.add_argument('--context', type=int, help='llama.cpp server context when not reported by /v1/models')
    go.add_argument('--no-ledger', action='store_true', help='comparisons: do not append to the shared ledger')
    go.add_argument('task')
    args = parser.parse_args(argv)
    if args.command == 'setup':
        setup()
        return 0
    return run(args.workspace, args.task, args.judge, args.timeout, ledger=not args.no_ledger,
               llama_url=args.llama_url, context=args.context)


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.exit(main())
