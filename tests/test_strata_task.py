import contextlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import strata_task as subject

PY = sys.executable.replace('\\', '/')
SOURCE = 'def add(a, b):\n    return 0\n\n\ndef other():\n    return 1\n'


def reply(code, finish='stop'):
    text = json.dumps({'code': code})
    return SimpleNamespace(text=text, usage={'total_tokens': 10},
                           raw={'choices': [{'finish_reason': finish, 'message': {'content': text}}]})


def harness(tmp_path, replies, source=SOURCE, **task_extra):
    repo = tmp_path / 'repo'
    repo.mkdir()
    (repo / 'm.py').write_bytes(source.encode())
    prompts, loads = [], []

    @contextlib.contextmanager
    def serving(name, **kw):
        loads.append(name)
        yield 'url'

    queue_ = list(replies)

    def complete(url, messages, schema, *, max_tokens, extra):
        prompts.append(messages)
        return queue_.pop(0)

    test = (f'"{PY}" -c "import sys; sys.path.insert(0, \'.\'); import m; '
            f'sys.exit(0 if m.add(2, 3) == 5 else 1)"')
    task = {'id': 't1', 'file': 'm.py', 'function': 'add', 'spec': 'add two numbers SPEC-MARK',
            'test': test, 'context_files': [], 'max_tokens': 256, 'test_timeout': 60,
            'writes_test': False, **task_extra}

    def go(tasks=None, attempts=3, ctx=8192):
        return subject.run_tasks(tasks or [task], repo, tmp_path / 'out', serving=serving, complete=complete,
                                 extra={}, identify=lambda: {'model': 'fake'}, attempts=attempts,
                                 context_size=ctx)
    return repo, prompts, loads, go


GOOD = 'def add(a, b):\n    return a + b'
BAD = 'def add(a, b):\n    return a - b'


def test_success_first_try(tmp_path):
    repo, prompts, loads, go = harness(tmp_path, [reply(GOOD)])
    summary = go()
    assert summary['status'] == 'PASS' and loads == ['strata'] and len(prompts) == 1
    assert (repo / 'm.py').read_text() == 'def add(a, b):\n    return a + b\n\n\ndef other():\n    return 1\n'
    receipt = json.loads(next((tmp_path / 'out').glob('t1-*.json')).read_text())
    assert receipt['status'] == 'PASS' and receipt['attempts'][0]['test_exit'] == 0
    assert len(receipt['attempts'][0]['prompt_sha256']) == 64
    assert (tmp_path / 'out/summary.json').exists()


def test_failure_feedback_then_success(tmp_path):
    repo, prompts, loads, go = harness(tmp_path, [reply(BAD), reply(GOOD)])
    assert go()['status'] == 'PASS'
    assert 'Your previous attempt failed' not in prompts[0][1]['content']
    assert 'Your previous attempt failed' in prompts[1][1]['content']
    assert loads == ['strata']
    assert 'return a + b' in (repo / 'm.py').read_text()


def test_all_attempts_fail_leaves_bytes_identical(tmp_path):
    repo, prompts, loads, go = harness(tmp_path, [reply(BAD), reply('def nope(): pass'), reply('not json')],
                                       source=SOURCE.replace('\n', '\r\n'))
    before = (repo / 'm.py').read_bytes()
    summary = go()
    assert summary['status'] == 'FAIL' and len(prompts) == 3
    assert (repo / 'm.py').read_bytes() == before
    assert not list(repo.glob('*.partial'))


def test_path_escape_refused(tmp_path):
    repo = tmp_path / 'repo'
    repo.mkdir()
    for bad in ('../x.py', str(tmp_path / 'x.py'), '.'):
        with pytest.raises(ValueError):
            subject.inside(repo, bad)
    tasks = tmp_path / 'tasks.jsonl'
    tasks.write_text(json.dumps({'id': 'a', 'file': '../evil.py', 'function': 'f', 'spec': 's', 'test': 't'}))
    with pytest.raises(ValueError):
        subject.read_tasks(tasks, repo)
    tasks.write_text(json.dumps({'id': 'a', 'file': 'ok.py', 'function': 'f', 'spec': 's', 'test': 't',
                                 'context_files': ['../../secret.txt']}))
    with pytest.raises(ValueError):
        subject.read_tasks(tasks, repo)


def test_test_file_task_targets_test_file(tmp_path):
    repo = tmp_path / 'repo'
    repo.mkdir()
    tasks = tmp_path / 'tasks.jsonl'
    tasks.write_text(json.dumps({'id': 'a', 'file': 'src.py', 'function': 'f', 'spec': 's', 'test': 't',
                                 'test_file': 'tests/test_x.py', 'test_function': 'test_f'}))
    task = subject.read_tasks(tasks, repo)[0]
    assert (task['file'], task['function'], task['writes_test']) == ('tests/test_x.py', 'test_f', True)


def test_replace_function_cases():
    r = subject.replace_function
    dec = '@staticmethod\ndef f():\n    return 1\n\n\nx = 2\n'
    assert r(dec, 'f', 'def f():\n    return 9') == 'def f():\n    return 9\n\n\nx = 2\n'
    crlf = 'def f():\r\n    return 1\r\n\r\n\r\ndef g():\r\n    pass\r\n'
    out = r(crlf, 'f', 'def f():\n    return 2\n    ')
    assert out == 'def f():\r\n    return 2\r\n\r\n\r\ndef g():\r\n    pass\r\n'
    assert r('x = 1\n', 'f', 'def f():\n    pass') == 'x = 1\n\n\ndef f():\n    pass\n'
    assert r('x = 1', 'f', 'def f():\n    pass') == 'x = 1\n\n\ndef f():\n    pass\n'
    with pytest.raises(ValueError):
        r('x = 1\n', 'f', 'def g():\n    pass')
    with pytest.raises(ValueError):
        r('x = 1\n', 'f', 'import os\ndef f():\n    pass')
    with pytest.raises(ValueError):
        r('def f():\n    pass\n\n\ndef f():\n    pass\n', 'f', 'def f():\n    pass')
    methods = 'class C:\n    def f(self):\n        return 1\n\n\ndef h():\n    def f():\n        return 2\n'
    assert r(methods, 'f', 'def f():\n    pass') == methods + '\n\ndef f():\n    pass\n'
    decorated_new = r('def f():\n    pass\n', 'f', '@dec\ndef f():\n    pass')
    assert decorated_new == '@dec\ndef f():\n    pass\n'


def test_decorators_of_old_function_are_replaced_whole():
    src = '@a\n@b\ndef f():\n    pass\nz = 1\n'
    assert subject.replace_function(src, 'f', 'def f():\n    return 1') == 'def f():\n    return 1\nz = 1\n'


def test_context_truncation_keeps_spec():
    task = {'function': 'f', 'file': 'm.py', 'spec': 'SPEC ' * 40}
    big = [('a.py', 'A' * 100000), ('b.py', 'B' * 100000)]
    messages = subject.build_prompt(task, 'def f():\n    pass\n', big, 'E' * 50000, 2048, 512)
    text = messages[1]['content']
    assert task['spec'] in text
    assert 'def f():' in text and 'exactly one top-level Python def named f' in text
    assert len(text) < (2048 - 512) * subject.CHARS_PER_TOKEN
    assert '...[truncated]' in text
    assert text.count('E') < 50000 / 4


def test_preflight_rejects_a_test_judge_that_cannot_run(tmp_path):
    broken = {'id': 'broken', 'writes_test': True, 'test': f'"{PY}" -c "import sys; sys.exit(9)"', 'test_timeout': 30}
    with pytest.raises(ValueError, match='does not run on the unchanged file'):
        subject.preflight_judges([broken], tmp_path)


def test_preflight_accepts_running_judges_and_skips_code_tasks(tmp_path):
    passing = {'id': 'ok', 'writes_test': True, 'test': f'"{PY}" -c "import sys; sys.exit(5)"', 'test_timeout': 30}
    code_task = {'id': 'code', 'writes_test': False, 'test': f'"{PY}" -c "import sys; sys.exit(1)"', 'test_timeout': 30}
    subject.preflight_judges([passing, code_task], tmp_path)


def test_local_model_runs_registry_chat_model_with_ledger_suffix(tmp_path):
    repo = tmp_path / 'repo'
    repo.mkdir()
    (repo / 'm.py').write_bytes(SOURCE.encode())
    test = (f'"{PY}" -c "import sys; sys.path.insert(0, \'.\'); import m; '
            f'sys.exit(0 if m.add(2, 3) == 5 else 1)"')
    task = {'id': 't1', 'file': 'm.py', 'function': 'add', 'spec': 'add two numbers', 'test': test,
            'context_files': [], 'max_tokens': 256, 'test_timeout': 60, 'writes_test': False}
    served, extras, ingested = [], [], []

    @contextlib.contextmanager
    def serving(name, ctx=None, purpose=None):
        served.append((name, ctx))
        yield 'url'

    def complete(url, messages, schema, *, max_tokens, extra):
        extras.append(extra)
        return reply(GOOD)

    fake = SimpleNamespace(get_model=lambda name: SimpleNamespace(kind='chat', ctx=4096, request={'k': 1}, sha256='abc'),
                           serving=serving, complete=complete)
    status = subject.run_local_model('m', [task], repo, tmp_path / 'out', attempts=2, ledger=True, llm=fake,
                                     ingest=lambda path, note=None, kind_suffix='': ingested.append((path.name, note, kind_suffix)),
                                     quiet_gate=lambda: (Deferred, lambda: None), output_directory=lambda out: out)
    assert status == 0 and served == [('m', 4096)] and extras == [{'k': 1}]
    assert [(name.startswith('summary-'), note, suffix) for name, note, suffix in ingested] == [(True, 'local model m', '@m')]
    assert json.loads((tmp_path / 'out/summary.json').read_text())['identity']['engine'] == 'llama.cpp:m'


def test_local_model_refuses_a_non_chat_model(tmp_path):
    fake = SimpleNamespace(get_model=lambda name: SimpleNamespace(kind='embedding', ctx=512, request={}, sha256=None))
    with pytest.raises(ValueError, match='not a chat model'):
        subject.run_local_model('e', [], tmp_path, tmp_path / 'out', attempts=1, ledger=False, llm=fake,
                                quiet_gate=lambda: (Deferred, lambda: None), output_directory=lambda out: out)


class Deferred(Exception):
    pass


def test_local_model_defers_with_exit_3_when_quiet_mode_starts_while_serving(tmp_path, capsys):
    @contextlib.contextmanager
    def serving(name, ctx=None, purpose=None):
        raise Deferred('GPU work is deferred')
        yield 'url'

    fake = SimpleNamespace(get_model=lambda name: SimpleNamespace(kind='chat', ctx=4096, request={}, sha256=None),
                           serving=serving, complete=None)
    repo = tmp_path / 'repo'
    repo.mkdir()
    task = {'id': 't1', 'file': 'm.py', 'function': 'add', 'spec': 's', 'test': 'x', 'context_files': [],
            'max_tokens': 256, 'test_timeout': 60, 'writes_test': False}
    ingested = []
    status = subject.run_local_model('m', [task], repo, tmp_path / 'out', attempts=1, ledger=True, llm=fake,
                                     ingest=lambda *a, **k: ingested.append(a),
                                     quiet_gate=lambda: (Deferred, lambda: None), output_directory=lambda out: out)
    assert status == 3 and ingested == [] and 'deferred' in capsys.readouterr().err


def test_local_model_output_must_pass_the_trial_output_check(tmp_path):
    fake = SimpleNamespace(get_model=lambda name: SimpleNamespace(kind='chat', ctx=4096, request={}, sha256=None))

    def refuse(out):
        raise ValueError('trial output must be inside .cache/local-ai or release-evidence')
    with pytest.raises(ValueError, match='trial output'):
        subject.run_local_model('m', [], tmp_path, tmp_path / 'elsewhere', attempts=1, ledger=False, llm=fake,
                                quiet_gate=lambda: (Deferred, lambda: None), output_directory=refuse)


def test_own_summary_is_ingested_from_a_snapshot_read_once(tmp_path):
    path = tmp_path / 'summary.json'
    seen = []

    def ingest(snapshot, **kwargs):
        path.write_text(json.dumps({'identity': {'engine': '0.2.10'}}), encoding='utf-8')   # replaced meanwhile
        seen.append((json.loads(snapshot.read_text(encoding='utf-8'))['identity']['engine'], kwargs))
    assert not subject.ingest_own_summary(path, lambda engine: True, ingest)
    path.write_text(json.dumps({'identity': {'engine': 'llama.cpp:m'}}), encoding='utf-8')
    assert not subject.ingest_own_summary(path, lambda engine: not engine.startswith('llama.cpp:'), ingest)
    assert subject.ingest_own_summary(path, lambda engine: engine == 'llama.cpp:m', ingest, kind_suffix='@m')
    assert seen == [('llama.cpp:m', {'kind_suffix': '@m'})]
    assert sorted(p.name for p in tmp_path.iterdir()) == ['summary.json']


def test_main_checks_the_output_location_before_removing_an_old_summary(tmp_path, monkeypatch):
    repo = tmp_path / 'repo'
    repo.mkdir()
    (repo / 'm.py').write_text(SOURCE, encoding='utf-8')
    tasks = tmp_path / 'tasks.jsonl'
    tasks.write_text(json.dumps({'id': 't', 'file': 'm.py', 'function': 'add', 'spec': 's', 'test': 'x'}) + '\n',
                     encoding='utf-8')
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    (elsewhere / 'summary.json').write_text('{}', encoding='utf-8')

    def refuse(out):
        raise ValueError('trial output must be inside .cache/local-ai or release-evidence')
    monkeypatch.setattr(subject, '_trial_output', refuse)
    monkeypatch.setattr(subject, 'preflight_judges', lambda tasks, repo: None)
    monkeypatch.setattr(subject, 'local_chat_model', lambda name, llm=None: None)
    assert subject.main([str(tasks), '--repo', str(repo), '--out', str(elsewhere), '--local-model', 'm']) == 2
    assert (elsewhere / 'summary.json').read_text(encoding='utf-8') == '{}'


def test_main_checks_the_local_model_before_removing_an_old_summary(tmp_path, monkeypatch):
    repo = tmp_path / 'repo'
    repo.mkdir()
    (repo / 'm.py').write_text(SOURCE, encoding='utf-8')
    tasks = tmp_path / 'tasks.jsonl'
    tasks.write_text(json.dumps({'id': 't', 'file': 'm.py', 'function': 'add', 'spec': 's', 'test': 'x'}) + '\n',
                     encoding='utf-8')
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'summary.json').write_text('{}', encoding='utf-8')

    def unknown(name, llm=None):
        raise ValueError(f'unknown model {name!r}')
    monkeypatch.setattr(subject, '_trial_output', lambda out: out)
    monkeypatch.setattr(subject, 'preflight_judges', lambda tasks, repo: None)
    monkeypatch.setattr(subject, 'local_chat_model', unknown)
    assert subject.main([str(tasks), '--repo', str(repo), '--out', str(out), '--local-model', 'nope']) == 2
    assert (out / 'summary.json').read_text(encoding='utf-8') == '{}'


def test_a_leftover_ledger_copy_does_not_fail_an_ingested_run(tmp_path, monkeypatch):
    path = tmp_path / 'summary.json'
    path.write_text(json.dumps({'identity': {'engine': 'llama.cpp:m'}}), encoding='utf-8')
    original = Path.unlink

    def refuse(self, missing_ok=False):
        if self.name != 'summary.json':
            raise PermissionError('in use')
        return original(self, missing_ok=missing_ok)
    monkeypatch.setattr(Path, 'unlink', refuse)
    assert subject.ingest_own_summary(path, lambda engine: True, lambda snapshot, **kwargs: None)
