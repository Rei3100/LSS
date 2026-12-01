"""Pin/rollback logic of scripts/strata_update.py with fake operations (no network, GPU or Strata process)."""
import copy
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import strata_pin  # noqa: E402
import strata_update as up  # noqa: E402

SHA = 'ab' * 32


def report(offered='0.1.54', installed='0.1.52', status='available', trusted='built-in keys', sequence=117, ok=True):
    return {'ok': ok, 'error': {'message': 'boom'}, 'feed': {'trusted_by': trusted, 'sequence': sequence},
            'engine': {'status': status, 'installed': {'version': installed, 'signed': True},
                       'offered': {'version': offered, 'url': f'strata-engine-{offered}-windows-x86_64-cuda-cuda13.tar.gz',
                                   'sha256': SHA, 'size': 5}},
            'control': {'installed': '0.1.53', 'offered': '0.1.54'}}


def default_pin():
    return strata_pin.load(Path('does-not-exist.json'))


def test_default_pin_matches_first_install_and_validates():
    pin = default_pin()
    assert pin['engine'] == '0.1.52' and pin['release_tag'] == 'v0.2.7'
    strata_pin.validate(pin)


def test_advance_and_revert_round_trip():
    pin = default_pin()
    new = strata_pin.advance(pin, {**{k: pin[k] for k in strata_pin.REQUIRED}, 'engine': '0.1.54', 'release_tag': 'v0.2.8'})
    assert new['previous']['engine'] == '0.1.52' and new['engine'] == '0.1.54'
    back = strata_pin.revert(new)
    assert back['engine'] == '0.1.52' and back['previous'] is None and back['rejected'] == ['0.1.54']
    with pytest.raises(ValueError):
        strata_pin.revert(back)


def test_save_is_atomic_and_rejects_bad_pins(tmp_path):
    path = tmp_path / 'pin.json'
    pin = default_pin()
    strata_pin.save(pin, path)
    assert strata_pin.load(path) == pin
    bad = copy.deepcopy(pin)
    bad['engine_sha256'] = 'zz'
    with pytest.raises(ValueError):
        strata_pin.save(bad, path)


@pytest.mark.parametrize('kwargs,action', [
    ({}, 'update'),
    ({'offered': '0.1.52'}, 'current'),
    ({'status': 'up-to-date'}, 'current'),
    ({'trusted': 'unsigned'}, 'refuse'),
    ({'ok': False}, 'refuse'),
    ({'offered': '0.2.0'}, 'refuse'),
    ({'sequence': 100}, 'refuse'),
    ({'installed': '0.1.50'}, 'refuse'),
])
def test_decide(kwargs, action):
    pin = {**default_pin(), 'feed_sequence': 116}
    assert up.decide(report(**kwargs), pin)['action'] == action


def test_decide_minor_step_and_rejected_versions_need_flags():
    pin = default_pin()
    assert up.decide(report(offered='0.2.0'), pin, allow_minor=True)['action'] == 'update'
    pin['rejected'] = ['0.1.54']
    assert up.decide(report(), pin)['action'] == 'refuse'
    assert up.decide(report(), pin, force=True)['action'] == 'update'


def test_regression_rules():
    base = {'ids_run': ['a', 'b', 'c', 'd'], 'passed_ids': ['a', 'b', 'c'], 'decode_tok_s': 40}
    good = {'smoke_passed': True, 'ids_run': ['a', 'b', 'c', 'd'], 'passed_ids': ['a', 'b', 'd'], 'decode_tok_s': 42}
    assert up.regression(base, good) is None  # one loss is inside the tolerance
    assert 'regression' in up.regression(base, {**good, 'passed_ids': ['a']})
    assert 'smoke' in up.regression(base, {**good, 'smoke_passed': False})
    assert 'speed' in up.regression(base, {**good, 'decode_tok_s': 20})
    assert up.regression(None, good) is None
    # tasks not run now (smaller context) are not counted as losses
    assert up.regression(base, {**good, 'ids_run': ['a'], 'passed_ids': ['a']}) is None


class FakeOps:
    def __init__(self, gate=None, held=False, update_ok=True, archive=None, installed='0.1.54'):
        self.calls, self.held, self.update_ok = [], held, update_ok
        self._gate = gate or {'smoke_passed': True, 'ids_run': ['a', 'b'], 'passed_ids': ['a', 'b'], 'decode_tok_s': 40}
        self.archive = archive
        self.installed = installed
        self.saved = []

    def latest_tag(self):
        return 'v0.2.8'

    def check(self, tag):
        self.calls.append('check')
        return report()

    def lease_held(self):
        return self.held

    def server_running(self):
        return False

    def run_admitted(self, pin, out, **options):
        result = up.apply_update(self, pin, out, save=self.saved.append, **options)
        return up.APPLY_EXIT.get(result['status'], 1), result

    def require_ready_model(self):
        pass

    def run_update(self, tag):
        self.calls.append('update')
        return {'ok': self.update_ok, 'error': {'message': 'no'},
                'results': [{'component': 'control', 'installed': '0.1.53', 'installed_after': '0.1.54'}]}

    def installed_engine(self):
        self.calls.append('installed')
        return self.installed

    def archive_sha(self, name):
        return self.archive

    def gate(self, label, out, candidate):
        self.calls.append('gate')
        return self._gate

    def rollback(self):
        self.calls.append('rollback')
        return {'ok': True}


def run(tmp_path, ops, **kwargs):
    pin = {**default_pin(), 'bench_baseline': {'ids_run': ['a', 'b'], 'passed_ids': ['a', 'b'], 'decode_tok_s': 40}}
    code, receipt = up.do_apply(ops, pin, directory=tmp_path, **kwargs)
    return code, receipt, ops.saved, pin


def test_apply_success_moves_pin_one_step_and_keeps_previous(tmp_path):
    ops = FakeOps()
    code, receipt, saved, pin = run(tmp_path, ops)
    assert code == 0 and receipt['status'] == 'applied'
    assert ops.calls == ['check', 'update', 'installed', 'gate']
    final = saved[-1]
    assert final['engine'] == '0.1.54' and final['control'] == '0.1.54' and final['release_tag'] == 'v0.2.8'
    assert final['previous']['engine'] == '0.1.52' and final['bench_baseline']['ids_run'] == ['a', 'b']
    assert json.loads(next(tmp_path.glob('*-apply.json')).read_text())['status'] == 'applied'


def test_apply_reverts_on_quality_regression(tmp_path):
    ops = FakeOps(gate={'smoke_passed': True, 'ids_run': ['a', 'b'], 'passed_ids': [], 'decode_tok_s': 40})
    code, receipt, saved, pin = run(tmp_path, ops)
    assert code == 1 and receipt['status'] == 'reverted' and 'rollback' in ops.calls
    assert saved[-1]['engine'] == '0.1.52' and saved[-1]['rejected'] == ['0.1.54']


def test_apply_reverts_when_smoke_fails(tmp_path):
    code, receipt, saved, _ = run(tmp_path, FakeOps(gate={'smoke_passed': False}))
    assert code == 1 and receipt['reason'] == 'smoke failed' and saved[-1]['engine'] == '0.1.52'


def test_gate_uses_the_existing_lease_and_candidate_pin(monkeypatch, tmp_path):
    def launch(command, **kwargs):
        assert Path(command[1]).name == 'strata_dev.py'
        assert command[2:4] == ['smoke', '--worker']
        gate_pin = Path(kwargs['env']['LSS_STRATA_PIN'])
        assert json.loads(gate_pin.read_text()) == default_pin()
        return up.subprocess.CompletedProcess(command, 3)

    monkeypatch.setattr(up.subprocess, 'run', launch)
    gate = up.Ops.gate(None, 'test', tmp_path, default_pin())
    assert gate == {'smoke_passed': False, 'exit': 3}


def test_apply_rolls_back_when_validation_exits_three(tmp_path):
    ops = FakeOps(gate={'smoke_passed': True, 'ids_run': ['a'], 'exit': 3})
    code, receipt, saved, _ = run(tmp_path, ops)
    assert code == 1 and receipt['status'] == 'reverted'
    assert 'rollback' in ops.calls and saved[-1]['rejected'] == ['0.1.54']


def test_apply_defers_when_gpu_lease_is_held_and_changes_nothing(tmp_path):
    ops = FakeOps(held=True)
    code, receipt, saved, _ = run(tmp_path, ops)
    assert code == 3 and receipt['status'] == 'deferred' and not saved and ops.calls == []


@pytest.mark.parametrize('blocker', ['owner_load', 'busy_lease', 'ram'])
def test_apply_defers_before_checking_the_feed_or_updating(monkeypatch, tmp_path, blocker):
    from scripts import gpu_run, pc_state
    from workers.separation.an_separation import gpu_lease

    ops = FakeOps()
    ops.home, ops.model = tmp_path, tmp_path / 'model' / 'coder.gguf'
    ops.dev = SimpleNamespace(study_duty=lambda: 0.1, performance_args=list)
    ops.run_admitted = up.Ops.run_admitted.__get__(ops)
    monkeypatch.setattr(up, 'Ops', lambda: ops)
    # The real worker saves the normal pin after validation.
    pin_path = tmp_path / 'pin.json'
    monkeypatch.setenv('LSS_STRATA_PIN', str(pin_path))
    strata_pin.save(strata_pin.DEFAULT_PIN)
    monkeypatch.setattr(gpu_run, 'wait_for_memory', lambda *args, **kwargs: None)
    monkeypatch.setattr(gpu_run, '_check_quiet_mode', lambda *args, **kwargs: None)

    def check(needs, **kwargs):
        assert set(needs) == {'gpu', 'gpu-memory', 'cpu', 'disk'}
        return pc_state.DEFERRED if blocker == 'owner_load' else 0

    def acquire(device, *, on_wait, checkpoint):
        assert blocker == 'busy_lease'
        on_wait()
        pytest.fail('update waited for the busy GPU lease')

    monkeypatch.setattr(pc_state, 'check', check)
    monkeypatch.setattr(gpu_lease, 'WindowsMutexLease', lambda: SimpleNamespace(acquire=acquire))
    launch_count = 0
    ops.dev.memory_blocker = lambda profile, variant=None: 'low RAM' if launch_count == 1 and blocker == 'ram' else None
    ops.dev.launch_variant = lambda profile, command='smoke': 'hardware-max'

    def launch(command, **kwargs):
        nonlocal launch_count
        launch_count += 1
        marker = Path(command[command.index('--defer-marker') + 1])
        needs = pc_state.parse_needs(command[command.index('--needs') + 1])
        worker = command[command.index('--') + 3:]
        if launch_count == 1 and blocker != 'ram':
            args = SimpleNamespace(purpose='Strata update', needs=needs, defer_marker=marker,
                                   defer_if_lease_held='--defer-if-lease-held' in command)
            code = gpu_run._run_reserved(args, worker, {})
        else:
            code = up.main(worker)
        return up.subprocess.CompletedProcess(command, code)

    monkeypatch.setattr(up.subprocess, 'run', launch)
    code, receipt = up.do_apply(ops, strata_pin.load(), directory=tmp_path)
    assert (code, receipt['status']) == (3, 'deferred')
    assert ops.calls == [] and strata_pin.load() == strata_pin.DEFAULT_PIN
    assert not list(tmp_path.rglob('gate-pin.json'))
    code, receipt = up.do_apply(ops, strata_pin.load(), directory=tmp_path)
    assert (code, receipt['status']) == (0, 'applied')
    assert ops.calls == ['check', 'update', 'installed', 'gate']
    assert strata_pin.load()['engine'] == '0.1.54'


def test_apply_failed_update_keeps_pin(tmp_path):
    code, receipt, saved, _ = run(tmp_path, FakeOps(update_ok=False, installed='0.1.52'))
    assert code == 1 and receipt['status'] == 'failed-update' and not saved


def test_apply_failed_update_after_the_switch_is_not_rolled_back(tmp_path):
    ops = FakeOps(update_ok=False, installed='0.1.54')
    code, receipt, saved, _ = run(tmp_path, ops)
    assert code == 1 and receipt['status'] == 'failed-update' and receipt['reverted'] is False
    assert receipt['installed_engine_after'] == '0.1.54'
    assert not saved and 'rollback' not in ops.calls and 'gate' not in ops.calls


@pytest.mark.parametrize('installed', ['0.1.52', '0.1.55'])
def test_apply_requires_the_offered_engine_even_when_the_updater_returns_ok(tmp_path, installed):
    ops = FakeOps(installed=installed)
    code, receipt, saved, _ = run(tmp_path, ops)
    assert code == 1 and receipt['installed_engine_after'] == installed
    assert 'expected engine 0.1.54' in receipt['reason']
    assert not saved and 'gate' not in ops.calls
    # An incomplete update is reported, not rolled back automatically.
    assert receipt['status'] == 'failed-update' and receipt['reverted'] is False
    assert 'rollback' not in ops.calls


@pytest.mark.parametrize('previous_absent', [False, True])
def test_manual_rollback_without_previous_refuses_before_switching(monkeypatch, capsys, previous_absent):
    ops = FakeOps(installed=strata_pin.DEFAULT_PIN["engine"])
    monkeypatch.setattr(up, 'Ops', lambda: ops)
    monkeypatch.setattr(up, 'single_instance', nullcontext)
    pin = copy.deepcopy(strata_pin.DEFAULT_PIN)
    if previous_absent:
        del pin['previous']
    monkeypatch.setattr(strata_pin, 'load', lambda: pin)
    assert up.main(['rollback']) == 2
    assert 'no previous version' in capsys.readouterr().err
    assert "rollback" not in ops.calls


def test_apply_reverts_on_archive_hash_mismatch(tmp_path):
    ops = FakeOps(archive='cd' * 32)
    code, receipt, saved, _ = run(tmp_path, ops)
    assert code == 1 and 'hash' in receipt['reason'] and 'rollback' in ops.calls and 'gate' not in ops.calls


def test_apply_is_idempotent_when_current(tmp_path):
    ops = FakeOps()
    ops.check = lambda tag: report(offered='0.1.52')
    code, receipt, saved, _ = run(tmp_path, ops)
    assert code == 0 and receipt['status'] == 'current' and 'update' not in ops.calls and not saved


def test_apply_error_after_update_restores_previous_pin(tmp_path):
    ops = FakeOps()
    ops.gate = lambda *args: (_ for _ in ()).throw(RuntimeError('crash'))
    code, receipt, saved, pin = run(tmp_path, ops)
    assert code == 1 and receipt['status'] == 'error' and receipt['reverted'] and not saved


def test_dry_run_changes_nothing(tmp_path):
    ops = FakeOps()
    code, receipt, saved, _ = run(tmp_path, ops, dry_run=True)
    assert code == 0 and receipt['status'] == 'dry-run' and ops.calls == ['check']


def test_gate_without_bench_result_reverts_and_empty_baseline_is_no_baseline():
    import strata_update
    assert 'no result' in strata_update.regression(None, {'smoke_passed': True, 'exit': 120})
    empty = {'label': None, 'ids_run': None, 'passed_ids': None, 'decode_tok_s': None}
    assert strata_update.regression(empty, {'smoke_passed': True, 'ids_run': ['a'], 'passed_ids': ['a']}) is None


def test_update_admission_uses_the_validation_launch_requirements(monkeypatch):
    import strata_dev
    monkeypatch.setattr(strata_dev, "ACTIVE_VARIANT", "standard")
    monkeypatch.setattr(strata_dev, "study_admission", lambda: (99, 99))
    assert strata_dev.admission_requirements("coder", "hardware-max") == (99, 99)
    assert strata_dev.admission_requirements("coder") != (99, 99)


def test_a_failed_query_after_a_failed_update_does_not_roll_back(tmp_path):
    ops = FakeOps(update_ok=False, installed='0.1.54')
    ops.installed_engine = lambda: (_ for _ in ()).throw(TimeoutError('query'))
    code, receipt, saved, _ = run(tmp_path, ops)
    assert code == 1 and receipt['status'] == 'failed-update' and receipt['reverted'] is False
    assert not saved and 'rollback' not in ops.calls


def test_a_failed_query_after_a_successful_update_still_validates(tmp_path):
    ops = FakeOps()
    ops.installed_engine = lambda: (_ for _ in ()).throw(TimeoutError('query'))
    code, receipt, saved, _ = run(tmp_path, ops)
    assert (code, receipt['status']) == (0, 'applied') and receipt['installed_engine_after'] is None
    assert 'gate' in ops.calls and saved[-1]['engine'] == '0.1.54'


@pytest.mark.parametrize('with_previous', [False, True])
@pytest.mark.parametrize('engine_after, expected', [('0.1.53', 0), ('0.1.54', 1)])
def test_manual_rollback_recovers_an_engine_that_differs_from_the_pin(
        monkeypatch, engine_after, expected, with_previous):
    ops = FakeOps()
    engines = iter(['0.1.54', engine_after])
    ops.installed_engine = lambda: next(engines)
    monkeypatch.setattr(up, 'Ops', lambda: ops)
    monkeypatch.setattr(up, 'single_instance', nullcontext)
    monkeypatch.setattr(up, 'write_receipt', lambda receipt: None)
    pin = copy.deepcopy(strata_pin.DEFAULT_PIN)
    pin.pop('previous', None)
    if with_previous:
        pin['previous'] = {**copy.deepcopy(strata_pin.DEFAULT_PIN), 'engine': '0.1.52'}
    pin['engine'] = '0.1.53'
    saved = []
    monkeypatch.setattr(strata_pin, 'load', lambda: pin)
    monkeypatch.setattr(strata_pin, 'save', saved.append)
    assert up.main(['rollback']) == expected
    assert 'rollback' in ops.calls and saved == []
