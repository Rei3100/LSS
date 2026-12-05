"""Check unattended updates with fake components and no network, model, or GPU."""
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from contextlib import nullcontext, redirect_stderr
from io import StringIO

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from scripts import strata_pin  # noqa: E402
import strata_update as up  # noqa: E402

ENGINE_HASH = 'ab' * 32
CONTROL_HASH = 'cd' * 32
MANIFEST_HASH = 'ef' * 32
PIN = strata_pin.DEFAULT_PIN


def pair(engine='0.1.52', control='0.1.53', control_hash='01' * 32, manifest='02' * 32):
    return {'engine': {'version': engine, 'folder': f'cuda-{engine}', 'signed': True, 'manifest_sha256': manifest},
            'control': {'version': control, 'folder': control, 'sha256': control_hash}}


def report(*, engine_status='available', control_status='available', sequence=117, before=None):
    before = before or pair()
    return {
        'ok': True, 'feed': {'trusted_by': 'built-in keys', 'sequence': sequence}, 'active': before,
        'engine': {'status': engine_status, 'installed': before['engine'],
                   'offered': {'version': '0.1.56', 'url': 'engine.tar.gz', 'sha256': ENGINE_HASH,
                               'manifest_sha256': MANIFEST_HASH}},
        'control': {'status': control_status, 'installed': before['control']['version'],
                    'offered': {'version': '0.1.57', 'sha256': CONTROL_HASH}},
    }


class FakeOps:
    def __init__(self, **options):
        self.feed = report(**options)
        self.active_pair = copy.deepcopy(self.feed['active'])
        self.calls = []
        self.tag = 'v0.2.23'
        self.engine, self.control = '0.1.56', '0.1.57'
        self.gate_passes = True
        self.admission_error = None
        self.update_error = None
        self.control_hash = CONTROL_HASH
        self.manifest_hash = MANIFEST_HASH

    def latest_tag(self):
        return self.tag

    def check(self, tag):
        self.calls.append('check')
        return self.feed

    def admit_smoke(self):
        if self.admission_error:
            raise up.Deferred(self.admission_error)

    def server_running(self):
        return False

    def require_ready_model(self):
        pass

    def run_update(self, decision):
        self.calls.append('update')
        before = up.versions(self.active_pair)
        after = pair(self.engine, self.control, self.control_hash, self.manifest_hash)
        results = []
        for name in up.COMPONENTS:
            changed = name in decision['packages']
            row = {'component': name, 'installed_before': before[name], 'changed': changed}
            if changed:
                self.active_pair[name] = after[name]
                row['installed_after'] = after[name] if name == 'engine' else after[name]['version']
            results.append(row)
            if self.update_error and name == self.update_error['component']:
                return {'ok': False, 'results': [*results[:-1], self.update_error]}
        return {'ok': True, 'results': results, 'control': {'installed': 'ignored'}}

    def active(self):
        return self.active_pair

    def gate(self, out):
        self.calls.append('smoke')
        return {'passed': self.gate_passes}

    def restore(self, snapshot):
        self.calls.append('restore')
        self.active_pair = copy.deepcopy(snapshot['active'])
        return self.active_pair


def run(tmp_path, ops, pin=PIN, **kwargs):
    saved = []
    result = up.apply_update(ops, pin, tmp_path, tmp_path, save=saved.append, **kwargs)
    return result, saved


def test_existing_pin_format_round_trips(tmp_path, monkeypatch):
    monkeypatch.delenv('DEVENV_STRATA_PIN', raising=False)
    monkeypatch.delenv('LSS_STRATA_PIN', raising=False)
    path = tmp_path / 'pin.json'
    old = strata_pin.load(path)
    new = strata_pin.advance(old, {**old, 'engine': '0.1.54'})
    strata_pin.save(new, path)
    assert strata_pin.load(path) == new
    assert strata_pin.revert(new)['engine'] == old['engine']
    with pytest.raises(ValueError):
        strata_pin.save({**old, 'engine_sha256': 'zz'}, path)


@pytest.mark.parametrize('engine_status,control_status,changed', [
    ('available', 'available', {'engine', 'control'}),
    ('current', 'available', {'control'}),
    ('not-in-feed', 'available', {'control'}),
    ('available', 'current', {'engine'}),
    ('current', 'current', set()),
])
def test_decide_uses_both_component_statuses(engine_status, control_status, changed):
    decision = up.decide(report(engine_status=engine_status, control_status=control_status), PIN)
    assert decision['action'] == ('update' if changed else 'current')
    assert set(decision['packages']) == changed


def test_refuses_unsigned_replayed_and_malformed_feeds():
    for checked in (report(sequence=100), report(sequence=None), report()):
        if checked['feed']['sequence'] == 117:
            checked['feed']['trusted_by'] = 'test key file'
        assert up.decide(checked, PIN)['action'] == 'refuse'
    checked = report(engine_status='current')
    checked['control']['offered']['sha256'] = 'z' * 64
    assert up.decide(checked, PIN)['action'] == 'refuse'


def test_minor_check_uses_active_versions_not_pin():
    checked = report(before=pair(engine='0.2.53'), engine_status='current')
    checked['control']['offered']['version'] = '0.2.0'
    assert up.decide(checked, PIN)['action'] == 'refuse'
    assert up.decide(checked, PIN, allow_minor=True)['action'] == 'update'


def test_apply_records_actual_versions_and_only_saves_after_smoke(tmp_path):
    ops = FakeOps()
    ops.engine, ops.control = '0.1.55', '0.1.56'
    accepted = []

    def save(pin):
        assert ops.calls[-1] == 'smoke'
        accepted.append(pin)

    result = up.apply_update(ops, PIN, tmp_path, tmp_path, save=save)
    assert result['status'] == 'applied'
    final, = accepted
    assert (final['engine'], final['control'], final['release_tag']) == ('0.1.55', '0.1.56', ops.tag)
    assert final['previous']['engine'] == PIN['engine']
    assert final['bench_baseline'] is None
    assert not (tmp_path / 'pending.json').exists()


def test_control_only_keeps_active_engine_and_its_archive(tmp_path):
    result, saved = run(tmp_path, FakeOps(engine_status='not-in-feed'))
    assert result['status'] == 'applied'
    assert saved[0]['engine'] == PIN['engine']
    assert saved[0]['engine_archive'] == PIN['engine_archive']
    assert saved[0]['engine_release_tag'] == PIN['release_tag']
    assert saved[0]['control'] == '0.1.57'


def test_control_only_tracks_a_signed_engine_already_active_outside_the_pin(tmp_path):
    existing = pair(engine='0.1.55')
    result, saved = run(tmp_path, FakeOps(engine_status='not-in-feed', before=existing))
    assert result['status'] == 'applied'
    assert saved[0]['engine'] == '0.1.55' and saved[0]['active']['engine'] == existing['engine']
    assert saved[0]['engine_archive'] is None and saved[0]['engine_sha256'] is None
    with pytest.raises(ValueError, match='signed engine'):
        strata_pin.validate({**saved[0], 'active': None})


def test_failed_smoke_restores_exact_pre_update_pair_even_if_pin_differs(tmp_path):
    before = pair(engine='0.1.54', control='0.1.55')
    ops = FakeOps(before=before)
    ops.gate_passes = False
    result, saved = run(tmp_path, ops)
    assert result['status'] == 'reverted' and result['reverted']
    assert result['restored'] == before == ops.active()
    assert not saved and not (tmp_path / 'pending.json').exists()


def test_failed_smoke_rejects_same_tag_and_hash_but_new_candidates_proceed(tmp_path):
    ops = FakeOps()
    ops.gate_passes = False
    assert run(tmp_path, ops)[0]['status'] == 'reverted'
    history = up.read_json(tmp_path / 'rejected.json')
    assert history['candidates'] == [{
        'tag': ops.tag, 'sha256': {'engine': ENGINE_HASH, 'control': CONTROL_HASH},
        'updater_sha256': up.UPDATER_SHA256,
    }]
    ops.gate_passes = True
    ops.calls.clear()
    assert run(tmp_path, ops)[0]['status'] == 'rejected-candidate'
    assert ops.calls == ['check']
    ops.tag = 'v0.2.24'
    assert run(tmp_path, ops)[0]['status'] == 'applied'


@pytest.mark.parametrize('legacy', [True, False])
def test_rejected_candidate_gets_one_attempt_per_updater_revision(tmp_path, monkeypatch, legacy):
    ops = FakeOps()
    ops.gate_passes = False
    old_hash = '00' * 32
    old_rejection = {'tag': ops.tag, 'sha256': {'engine': ENGINE_HASH, 'control': CONTROL_HASH}}
    if not legacy:
        old_rejection['updater_sha256'] = old_hash
    up.write_state(tmp_path / 'rejected.json', {'candidates': [old_rejection]})
    assert run(tmp_path, ops)[0]['status'] == 'reverted'
    ops.calls.clear()
    assert run(tmp_path, ops)[0]['status'] == 'rejected-candidate'
    assert ops.calls == ['check']
    assert up.read_json(tmp_path / 'rejected.json')['candidates'][0] == old_rejection
    if not legacy:
        monkeypatch.setattr(up, 'UPDATER_SHA256', old_hash)
        assert run(tmp_path, ops)[0]['status'] == 'rejected-candidate'
    monkeypatch.setattr(up, 'UPDATER_SHA256', '11' * 32)
    ops.gate_passes = True
    assert run(tmp_path, ops)[0]['status'] == 'applied'


def test_same_tag_with_changed_signed_hash_is_retried(tmp_path):
    ops = FakeOps(engine_status='current')
    ops.gate_passes = False
    assert run(tmp_path, ops)[0]['status'] == 'reverted'
    ops.control_hash = ops.feed['control']['offered']['sha256'] = '99' * 32
    ops.gate_passes = True
    assert run(tmp_path, ops)[0]['status'] == 'applied'


@pytest.mark.parametrize('deferral', ['a Strata server is running', 'not enough free RAM'])
def test_defers_without_rejecting_or_switching_for_unavailable_resources(tmp_path, deferral):
    ops = FakeOps()
    ops.admission_error = deferral
    with pytest.raises(up.Deferred, match=deferral):
        run(tmp_path, ops)
    assert ops.calls == ['check'] and not list(tmp_path.iterdir())


@pytest.mark.parametrize('code,expected,rejected', [(7, 'deferred', False), (5, 'failed-update', True), (6, 'failed-update', False)])
def test_partial_update_restores_both_and_defers_or_rejects_appropriately(tmp_path, code, expected, rejected):
    ops = FakeOps()
    ops.update_error = {'component': 'control', 'status': 'failed', 'exit_code': code, 'error': 'test failure'}
    result, saved = run(tmp_path, ops)
    assert result['status'] == expected and result['restored'] == pair()
    assert not saved and 'smoke' not in ops.calls
    assert (tmp_path / 'rejected.json').exists() is rejected


@pytest.mark.parametrize('name', ['manifest_hash', 'control_hash'])
def test_hash_mismatch_is_never_smoke_tested_or_saved(tmp_path, name):
    ops = FakeOps()
    setattr(ops, name, '88' * 32)
    result, saved = run(tmp_path, ops)
    assert result['status'] == 'failed-update' and 'hash' in result['reason']
    assert 'smoke' not in ops.calls and not saved
    assert ops.active() == pair()


def test_fails_if_apply_does_not_report_activated_versions(tmp_path):
    ops = FakeOps()

    def missing_versions(decision):
        ops.active_pair = pair('0.1.56', '0.1.57')
        return {'ok': True, 'results': [{'component': 'engine', 'changed': True}]}

    ops.run_update = missing_versions
    result, saved = run(tmp_path, ops)
    assert result['status'] == 'failed-update'
    assert ops.active() == pair() and not saved


def test_rollback_is_not_successful_when_only_the_engine_was_restored(tmp_path):
    ops = FakeOps()
    ops.gate_passes = False
    original_restore = ops.restore
    ops.restore = lambda snapshot: {**pair(), 'control': ops.active()['control']}
    result, saved = run(tmp_path, ops)
    assert result['status'] == 'failed-rollback' and 'reverted' not in result
    assert result['recovery_pending'] is True and not saved
    assert up.read_json(tmp_path / 'pending.json')['before'] == pair()
    ops.restore = original_restore
    assert run(tmp_path, ops)[0]['status'] == 'rejected-candidate'
    assert ops.active() == pair() and not (tmp_path / 'pending.json').exists()


def test_busy_during_smoke_restores_without_rejecting(tmp_path):
    ops = FakeOps()

    def defer(out):
        raise up.Deferred('not enough RAM')

    ops.gate = defer
    result, saved = run(tmp_path, ops)
    assert result['status'] == 'deferred' and result['restored'] == pair()
    assert not saved and not (tmp_path / 'rejected.json').exists()


def test_interrupted_update_recovers_before_reading_newest_feed(tmp_path):
    ops = FakeOps(engine_status='current', control_status='current')
    ops.active_pair = pair('0.1.56', '0.1.57')
    up.write_state(tmp_path / 'pending.json', {'before': pair()})
    assert run(tmp_path, ops)[0]['status'] == 'current'
    assert ops.calls == ['restore', 'check']
    assert ops.active() == pair()


@pytest.mark.parametrize('payload,identifier,passed', [
    ('{"status":"ok","value":42}', 'LSS_CurrentBest_cue_001', True),
    ('{"status":"ok","value":42.0}', 'LSS_CurrentBest_cue_001', False),
    ('{"status":"ok","value":42,"value":42}', 'LSS_CurrentBest_cue_001', False),
    ('{"status":"ok","value":42,"extra":0}', 'LSS_CurrentBest_cue_001', False),
    ('{"status":"ok","value":42}', 'LSS_currentbest_cue_001', False),
])
def test_smoke_checks_strict_schema_and_exact_identifier(payload, identifier, passed):
    replies = iter([payload, identifier])
    bodies = []

    def request(path, body=None):
        if path == '/health':
            return {'status': 'ok'}
        if path == '/v1/models':
            return {'data': [{'id': 'test-model'}]}
        assert path == '/v1/chat/completions' and body['model'] == 'test-model'
        bodies.append(body)
        return {'choices': [{'message': {'content': next(replies)}}]}

    result = up.api_smoke(request)
    assert result['passed'] is passed
    form = bodies[0]['response_format']
    assert form['type'] == 'json_schema' and form['json_schema']['strict'] is True
    assert form['json_schema']['schema']['additionalProperties'] is False


@pytest.fixture
def smoke_ops(tmp_path, monkeypatch):
    ops = up.Ops.__new__(up.Ops)
    ops.home, ops.model = tmp_path, tmp_path / 'coder.gguf'
    ops.dev = SimpleNamespace(PORT=18766, URL='http://127.0.0.1:18766',
                              prepared_profile=lambda *_: 'launch-coder',
                              require_model_files=lambda *_: None)
    ops.admit_smoke = lambda: None
    probe = SimpleNamespace(bind=lambda address: None)
    monkeypatch.setattr(up.socket, 'socket', lambda: nullcontext(probe))
    return ops


@pytest.mark.parametrize('startup', [
    {'ok': True, 'state': 'ready'},
    {'ok': False, 'state': 'starting', 'phase': 'verifying_generation', 'error': 'startup_wait_expired'},
    {'ok': True, 'state': 'ready', 'engine_fallback': {'from': '0.1.73', 'to': '0.1.56'}},
])
def test_gate_waits_for_managed_readiness_before_using_the_api(tmp_path, monkeypatch, smoke_ops, startup):
    steps = []

    def native(action, args, *, runtime, check=True):
        assert runtime == tmp_path / 'smoke-runtime'
        if action == 'smoke-stop':
            steps.append('stop')
            return {'ok': True}
        assert action == 'cli' and not check
        assert args == ['runtime', 'start', '--profile', 'launch-coder', '--wait', '1200', '--output', 'json']
        steps.append('managed-start')
        return SimpleNamespace(stdout=json.dumps(startup), returncode=0 if startup['ok'] else 8)

    def api_smoke(request):
        steps.append('api')
        return {'passed': True}

    smoke_ops.native = native
    smoke_ops.dev.request = object()
    monkeypatch.setattr(up, 'api_smoke', api_smoke)
    if not startup['ok'] or startup.get('engine_fallback'):
        reason = 'verifying_generation, startup_wait_expired' if not startup['ok'] else 'fell back'
        with pytest.raises(RuntimeError, match=reason):
            smoke_ops.gate(tmp_path)
        assert steps == ['managed-start', 'stop']
        assert not (tmp_path / 'smoke.json').exists()
    else:
        assert smoke_ops.gate(tmp_path) == {'passed': True}
        assert steps == ['managed-start', 'api', 'stop']
        assert up.read_json(tmp_path / 'smoke.json')['passed']


@pytest.mark.parametrize('serving', [True, False])
def test_smoke_launch_requires_a_serving_loopback_address(tmp_path, smoke_ops, serving):
    smoke_ops.dev.prepared_profile = lambda *_: None
    smoke_ops.dev.launch_args = lambda *_: ['launch', '--no-tui']
    launch = {'ok': True, 'profile': 'launch-coder'}
    launch.update(urls=[smoke_ops.dev.URL] if serving else [], serving=serving)

    def native(action, args, *, runtime, check):
        assert action == 'cli' and not check
        assert args == ['launch', '--no-tui', '--output', 'json']
        assert runtime == tmp_path
        return SimpleNamespace(stdout=json.dumps(launch), returncode=0)

    smoke_ops.native = native
    if serving:
        smoke_ops.start_smoke(tmp_path)
    else:
        with pytest.raises(RuntimeError, match='no ready instance reported'):
            smoke_ops.start_smoke(tmp_path)


def test_runner_defer_and_no_windows(tmp_path, monkeypatch):
    def launched(command, **kwargs):
        assert '--defer-if-busy' in command and '--owned-job' in command
        assert '--no-wait-storage' not in command
        assert kwargs['creationflags'] == up.FLAGS and kwargs['stdin'] == up.subprocess.DEVNULL
        up.write_state(tmp_path / 'deferred.json', {'reason': 'GPU lease held'})
        return SimpleNamespace(returncode=3)

    monkeypatch.setattr(up.subprocess, 'run', launched)
    ops = SimpleNamespace(home=tmp_path, model=tmp_path / 'model',
                          dev=SimpleNamespace(study_duty=lambda: 0.1, performance_args=lambda: []))
    result = up.run_admitted(ops, {'command': 'rollback'}, tmp_path)
    assert result == {'status': 'deferred', 'reason': 'GPU lease held'}
    assert up.EXIT_CODES[result['status']] == 3


@pytest.mark.parametrize('free_gb,floor,exit_code,status,reason', [
    pytest.param(40, 30, 0, 'applied', None, id='capacity-available'),
    pytest.param(34, 30, 3, 'deferred', 'free 34.00 GB - reserved 0.00 GB < floor 30 + estimate 5 GB',
                 id='insufficient-capacity'),
    pytest.param(40, -1, 1, 'error', 'floor_gb must be a finite nonnegative number', id='invalid-policy'),
    pytest.param(OSError('disk query failed'), 30, 1, 'error', 'disk query failed', id='io-error'),
])
def test_scheduled_update_storage_admission(tmp_path, monkeypatch, capsys, free_gb, floor, exit_code, status, reason):
    from scripts import gpu_run
    import storage_budget
    import storage_tiers

    receipts = tmp_path / 'updates'
    policy = {'hot_volume': tmp_path.anchor, 'local_state_root': str(tmp_path / 'state'),
              'storage_budget': {'floor_gb': floor, 'default_job_gb': 5}}
    monkeypatch.delenv(storage_budget.TOKEN_ENV, raising=False)
    monkeypatch.setenv('LSS_STORAGE_POLICY_JSON', json.dumps(policy))
    monkeypatch.setattr(gpu_run, '_check_quiet_mode', lambda args: None)
    monkeypatch.setattr(storage_budget.time, 'sleep', lambda _: pytest.fail('storage admission waited'))
    monkeypatch.setattr(storage_budget, 'nudge', lambda **_: pytest.fail('storage admission requested cleanup'))

    def disk_free(_volume):
        if isinstance(free_gb, OSError):
            raise free_gb
        return free_gb

    def launch(command, **_kwargs):
        script, argv = Path(command[1]).name, command[2:]
        if script == 'gpu_run.py':
            with redirect_stderr(StringIO()) as stderr:
                code = gpu_run.main(argv)
            return SimpleNamespace(returncode=code, stderr=stderr.getvalue())
        assert script == 'storage_budget.py'
        return SimpleNamespace(returncode=storage_budget.main(argv))

    def run_reserved(command, reservation):
        assert reservation.required_gb == 5
        with monkeypatch.context() as child:
            child.setenv(storage_budget.TOKEN_ENV, reservation.token)
            return gpu_run.main(command[2:])

    def run_worker(_args, command, _environment):
        assert Path(command[1]).name == 'strata_update.py'
        return up.main(command[2:])

    started = []

    def apply(request, _out):
        started.append(request)
        return {'status': 'applied'}

    ops = SimpleNamespace(
        home=tmp_path, model=tmp_path / 'model', server_running=lambda: False, memory_blocker=lambda: None,
        dev=SimpleNamespace(select_variant=lambda _: None, study_duty=lambda: 0.1, performance_args=lambda: []),
    )
    monkeypatch.setattr(up, 'Ops', lambda: ops)
    monkeypatch.setattr(up, 'RECEIPTS', receipts)
    monkeypatch.setattr(up, 'admitted_work', apply)
    monkeypatch.setattr(up.subprocess, 'run', launch)
    monkeypatch.setattr(storage_tiers, 'free_gb', disk_free)
    monkeypatch.setattr(storage_budget, 'run', run_reserved)
    monkeypatch.setattr(gpu_run, '_run_reserved', run_worker)

    assert up.main(['apply', '--allow-minor']) == exit_code
    result = json.loads(capsys.readouterr().out)
    receipt = up.read_json(next(receipts.glob('*-apply.json')))
    assert result['status'] == receipt['status'] == status
    assert result['reason'] == receipt.get('reason')
    if reason is None:
        assert started == [{'command': 'apply', 'options': {'allow_minor': True, 'force': False}}]
    else:
        assert reason in result['reason']
        assert started == []


@pytest.mark.parametrize('busy,reason', [(True, 'GPU lease held'), (False, 'not enough free RAM or commit headroom')])
def test_strata_gpu_runner_never_waits_for_lease_or_memory(tmp_path, monkeypatch, busy, reason):
    from scripts import gpu_lease, gpu_run

    def acquire(index, *, on_wait, checkpoint):
        if busy:
            on_wait()
            pytest.fail('the launcher continued waiting for a busy GPU')
        return nullcontext()

    monkeypatch.setattr(gpu_lease, 'WindowsMutexLease', lambda: SimpleNamespace(acquire=acquire))
    monkeypatch.setattr(gpu_run, '_check_quiet_mode', lambda *args, **kwargs: None)
    monkeypatch.setattr(gpu_run, 'wait_for_memory', lambda *args, **kwargs: pytest.fail('the launcher waited for RAM'))
    monkeypatch.setattr(gpu_run, '_run_with_lease', lambda *args: pytest.fail('the worker ran'))
    monkeypatch.setattr(gpu_run, 'memory_headroom', lambda: (gpu_run.MIN_COMMIT_GB, gpu_run.MIN_RAM_GB - 1))
    marker = tmp_path / 'deferred.json'
    args = SimpleNamespace(purpose='Strata update', defer_if_busy=True, ignore_owner_load=True, defer_marker=marker)
    assert gpu_run._run_reserved(args, ['unused'], {}) == 3
    assert up.read_json(marker)['reason'] == reason


def test_control_switch_saves_upstream_state(monkeypatch):
    checked = report(engine_status='current')
    decision = up.decide(checked, PIN) | {'before': checked['active']}
    events = []
    state = SimpleNamespace(save=lambda: events.append('save'))
    row = {'component': 'control', 'changed': True, 'installed_after': '0.1.57'}
    updater = SimpleNamespace(idle_gate=lambda ctx: ctx.serving(),
                              update_engine=lambda *args: pytest.fail('unexpected engine switch'),
                              update_control=lambda *args: events.append('control') or row)
    monkeypatch.setattr(up, 'memory_blocker', lambda *args: None)
    ctx = SimpleNamespace(serving=lambda: [])
    feed = SimpleNamespace(sequence=117)
    result = up.apply_components(updater, ctx, state, feed, checked, {'decision': decision, 'memory': (10, 20)})
    assert result['ok'] and result['results'][1] == row
    assert events == ['control', 'save']


def test_changed_signed_package_is_refused_before_either_component_mutates():
    checked = report()
    decision = up.decide(checked, PIN) | {'before': checked['active']}
    now = copy.deepcopy(checked)
    now['control']['offered']['sha256'] = '10' * 32
    with pytest.raises(up.Refused, match='signed control package changed'):
        up.apply_components(None, None, None, SimpleNamespace(sequence=117), now, {'decision': decision})
