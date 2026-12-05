"""Development Strata rejects unsafe acquisition and startup before ownership."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import socket
import sys
from unittest.mock import Mock

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('strata_dev', SCRIPTS / 'strata_dev.py')
strata = importlib.util.module_from_spec(spec)
spec.loader.exec_module(strata)


@pytest.fixture(autouse=True)
def strata_state(tmp_path, monkeypatch, former_state_names_only):
    state = tmp_path / '.state'
    state.mkdir()
    monkeypatch.setenv('LSS_DEV_STATE', str(state))
    monkeypatch.setattr(strata, 'ROOT', tmp_path)
    return state


@pytest.fixture
def general_weights(tmp_path, strata_state, monkeypatch):
    runtime = tmp_path / 'runtime'
    managed_models = tmp_path / 'managed-models'
    monkeypatch.setattr(strata, 'load_policy', lambda: {
        'llama_runtime_root': runtime / 'llama', 'local_ai_hot_models': managed_models})
    directory = tmp_path / 'existing weights'
    directory.mkdir()
    (strata_state / 'strata-development.json').write_text(json.dumps({'model_dirs': {'general': str(directory)}}))
    profile = strata.PROFILES['general']
    monkeypatch.setitem(profile, 'files', [(name, digest, 3) for name, digest, _ in profile['files']])
    return runtime / 'strata', managed_models, [directory / name for name, _, _ in profile['files']]


def test_configured_general_weights_are_used_for_serving(general_weights, monkeypatch):
    home, managed_models, weights = general_weights
    for weight in weights:
        weight.write_bytes(b'ggf')
    cli = Mock(return_value=argparse.Namespace(returncode=0))
    monkeypatch.setattr(strata, 'cli', cli)
    monkeypatch.setattr(strata, 'ACTIVE_VARIANT', 'standard')

    assert strata.paths('general') == (home, weights[0])
    assert strata.paths('coder') == (home, managed_models / 'strata/coder' / strata.PROFILES['coder']['files'][0][0])
    strata.start_ready(*strata.paths('general'), 'general')
    args = cli.call_args.args
    assert args[args.index('--model-path') + 1] == str(weights[0])


@pytest.mark.parametrize('second_shard', [None, b'partial'])
def test_unusable_general_second_shard_refuses_to_start(general_weights, monkeypatch, second_shard):
    _, _, weights = general_weights
    weights[0].write_bytes(b'ggf')
    if second_shard is not None:
        weights[1].write_bytes(second_shard)
    cli = Mock()
    monkeypatch.setattr(strata, 'cli', cli)

    with pytest.raises(RuntimeError) as error:
        strata.start_ready(*strata.paths('general'), 'general')

    assert weights[1].name in str(error.value)
    assert ('model_dirs.general' if second_shard is None else '3 bytes') in str(error.value)
    cli.assert_not_called()


def test_configured_model_directory_must_be_absolute(strata_state, monkeypatch):
    monkeypatch.setattr(strata, 'load_policy', lambda: {'llama_runtime_root': 'runtime'})
    (strata_state / 'strata-development.json').write_text(json.dumps({'model_dirs': {'general': 'weights'}}))
    with pytest.raises(RuntimeError, match=r'model_dirs\.general.*absolute'):
        strata.paths('general')


def test_install_reuses_configured_weights_without_acquiring_them(general_weights, monkeypatch):
    import dev_hot_paths
    home, _, weights = general_weights
    terminal = home / 'terminal/current/strata.py'
    terminal.parent.mkdir(parents=True)
    terminal.touch()
    for weight in weights:
        weight.write_bytes(b'ggf')
    monkeypatch.setattr(dev_hot_paths, 'require_hot', Mock())
    monkeypatch.setattr(strata, 'ENGINE_NAME', None)
    monkeypatch.setattr(strata, 'PIN', dict(strata.PIN, active={'engine': {'folder': 'installed'}}))
    monkeypatch.setattr(strata, 'cli', Mock())
    download = Mock()
    monkeypatch.setattr(strata, 'download', download)
    monkeypatch.setenv('LSS_STORAGE_RESERVATION', 'test')
    monkeypatch.setattr(sys, 'argv', ['strata_dev.py', 'install', '--profile', 'general'])

    assert strata.main() == 0

    download.assert_not_called()
    receipt = json.loads((home / 'lss-install-general.json').read_text())
    assert receipt['model'] == str(weights[0])
    assert receipt['model_verification'] == 'size'


def test_existing_unexpected_model_is_retained_without_download(tmp_path, monkeypatch):
    target = tmp_path / 'model.gguf'
    target.write_bytes(b'user bytes')
    run = Mock()
    monkeypatch.setattr(strata.subprocess, 'run', run)
    with pytest.raises(RuntimeError, match='retained'):
        strata.download('https://example.invalid/model', target, '0' * 64)
    assert target.read_bytes() == b'user bytes'
    run.assert_not_called()


def test_failed_checksum_never_promotes_partial(tmp_path, monkeypatch):
    target = tmp_path / 'model.gguf'
    partial = tmp_path / 'model.gguf.partial'
    partial.write_bytes(b'truncated')
    monkeypatch.setattr(strata.subprocess, 'run', Mock())
    with pytest.raises(RuntimeError, match='SHA256 mismatch'):
        strata.download('https://example.invalid/model', target, '0' * 64)
    assert not target.exists()
    assert partial.read_bytes() == b'truncated'


def test_completed_download_is_verified_before_promotion(tmp_path, monkeypatch):
    target = tmp_path / 'model.gguf'
    (tmp_path / 'model.gguf.partial').write_bytes(b'complete')
    monkeypatch.setattr(strata.subprocess, 'run', Mock())
    strata.download('https://example.invalid/model', target, hashlib.sha256(b'complete').hexdigest())
    assert target.read_bytes() == b'complete'
    assert not target.with_name('model.gguf.partial').exists()


def test_insufficient_ram_never_starts_or_stops_server(tmp_path, monkeypatch):
    import gpu_run
    monkeypatch.setattr(gpu_run, 'memory_headroom', lambda: (80, 13))
    cli = Mock()
    monkeypatch.setattr(strata, 'cli', cli)
    with pytest.raises(RuntimeError, match='14 GB'):
        strata.worker(tmp_path, tmp_path / 'model', argparse.Namespace(command='smoke', profile='qwen36'))
    cli.assert_not_called()


def test_occupied_port_never_starts_or_stops_server(tmp_path, monkeypatch):
    import gpu_run
    monkeypatch.setattr(gpu_run, 'memory_headroom', lambda: (80, 28))
    cli = Mock()
    monkeypatch.setattr(strata, 'cli', cli)
    with socket.socket() as occupied:
        occupied.bind(('127.0.0.1', 0))
        monkeypatch.setattr(strata, 'PORT', occupied.getsockname()[1])
        with pytest.raises(OSError):
            strata.worker(tmp_path, tmp_path / 'model', argparse.Namespace(command='smoke', profile='qwen36'))
    cli.assert_not_called()


def test_failed_launch_stops_owned_partial_start(tmp_path, monkeypatch):
    import gpu_run
    monkeypatch.setattr(gpu_run, 'memory_headroom', lambda: (80, 28))
    with socket.socket() as unused:
        unused.bind(('127.0.0.1', 0))
        monkeypatch.setattr(strata, 'PORT', unused.getsockname()[1])
    cli = Mock(side_effect=[RuntimeError('launch failed'), None])
    monkeypatch.setattr(strata, 'cli', cli)
    with pytest.raises(RuntimeError, match='launch failed'):
        strata.worker(tmp_path, tmp_path / 'model', argparse.Namespace(command='smoke', profile='qwen36'))
    assert cli.call_args_list[-1].args == (tmp_path, 'launch', '--stop')


def test_environment_does_not_inherit_python_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv('PYTHONPATH', 'unrelated-site-packages')
    monkeypatch.setenv('STRATA_PROFILE_DIR', 'unrelated-profiles')
    env = strata.environment(tmp_path)
    assert env['PYTHONPATH'] == ''
    assert env['STRATA_PROFILE_DIR'] == str(tmp_path / 'profiles')
    assert env['STRATA_RUNTIME_DIR'] == str(tmp_path / 'runtime')
    assert env['STRATA_INSTALL_DIR'] == str(tmp_path / 'install')
    assert env['LOCALAPPDATA'] == str(tmp_path / 'user-state')
    assert env['STRATA_ROUTE_TAIL_SKIP'] == '0'


def test_quiet_variant_preserves_context_and_isolates_state(tmp_path, monkeypatch):
    monkeypatch.setattr(strata, 'ACTIVE_VARIANT', 'quiet-exact')
    env = strata.environment(tmp_path)
    assert env['STRATA_PROFILE_DIR'] == str(tmp_path / 'variants/quiet-exact/profiles')
    assert env['STRATA_COMPONENTS_DIR'] == str(tmp_path / 'components')
    args = strata.launch_args(tmp_path / 'model.gguf')
    assert args[args.index('--context') + 1] == '8k'
    assert args[args.index('--kv') + 1] == 'fp16'
    assert 'resident-budget-gib=6' in args
    assert 'prefill=512' in args
    assert 'vram-reserve-mib=2048' in args


def test_profile_reuse_rejects_a_different_model(tmp_path):
    source = tmp_path / 'user-state' / 'Strata' / 'launch' / 'iq1_m-8k.json'
    source.parent.mkdir(parents=True)
    model = tmp_path / 'wanted.gguf'
    source.write_text(json.dumps({'args': ['--native', str(tmp_path / 'other.gguf'), '--max-context', '8192'],
                                  'mtp': False}))
    profile = tmp_path / 'profiles' / 'launch-iq1_m-8k.json'
    profile.parent.mkdir()
    profile.write_text(json.dumps({'source_config': str(source),
                                   'overrides': {'host': '127.0.0.1', 'parallel': 1, 'port': strata.PORT}}))
    assert strata.prepared_profile(tmp_path, model, 'coder') is None


def test_async_start_avoids_synchronous_launch_for_valid_profile(tmp_path, monkeypatch):
    cli = Mock()
    monkeypatch.setattr(strata, 'require_model_files', Mock())
    monkeypatch.setattr(strata, 'prepared_profile', lambda *args: 'launch-iq1_m-8k')
    monkeypatch.setattr(strata, 'cli', cli)
    monkeypatch.setattr(strata, 'request', lambda route: {'status': 'ok'})
    strata.start_ready(tmp_path, tmp_path / 'wanted.gguf', 'coder')
    cli.assert_called_once_with(tmp_path, 'runtime', 'start', '--profile', 'launch-iq1_m-8k', '--wait', '0')


def test_first_launch_rpc_timeout_recovers_only_with_valid_profile(tmp_path, monkeypatch):
    profiles = iter([None, 'launch-iq1_m-8k'])
    monkeypatch.setattr(strata, 'require_model_files', Mock())
    monkeypatch.setattr(strata, 'prepared_profile', lambda *args: next(profiles))
    cli = Mock(side_effect=[argparse.Namespace(returncode=6), argparse.Namespace(returncode=0)])
    monkeypatch.setattr(strata, 'cli', cli)
    monkeypatch.setattr(strata, 'request', lambda route: {'status': 'ok'})
    strata.start_ready(tmp_path, tmp_path / 'wanted.gguf', 'coder')
    assert cli.call_args_list[0].kwargs == {'check': False}
    assert cli.call_args_list[1].args == (tmp_path, 'runtime', 'start', '--profile', 'launch-iq1_m-8k', '--wait', '0')


def test_bounded_variant_limits_memory_without_reducing_precision(tmp_path, monkeypatch):
    monkeypatch.setattr(strata, 'ACTIVE_VARIANT', 'quiet-bounded')
    args = strata.launch_args(tmp_path / 'model.gguf')
    assert args[args.index('--context') + 1] == '8k'
    assert args[args.index('--kv') + 1] == 'fp16'
    assert args[args.index('--mtp') + 1] == 'off'
    assert 'resident-budget-gib=4' in args
    assert 'conversation-cache-mib=0' in args
    assert 'prompt-cache=2' in args
    assert strata.environment(tmp_path)['STRATA_ROUTE_TAIL_SKIP'] == '0'
    assert 'quiet-bounded' in strata.environment(tmp_path)['STRATA_RUNTIME_DIR']


def test_full_speed_policy_requires_reason_and_safe_output_tag(strata_state):
    assert strata.study_duty() == .1
    path = strata_state / 'strata-development.json'
    path.write_text(json.dumps({'process_duty': 1, 'run_tag': 'r2-full'}))
    with pytest.raises(ValueError, match='authorization'):
        strata.development_policy()
    path.write_text(json.dumps({'process_duty': 1, 'run_tag': 'r2-full', 'reason': 'User lifts quiet mode'}))
    assert strata.study_duty() == 1
    assert strata.study_output('protocol').name.endswith('r2-full')
    path.write_text(json.dumps({'process_duty': 1, 'run_tag': '../escape', 'reason': 'User lifts quiet mode'}))
    with pytest.raises(ValueError, match='run tag'):
        strata.development_policy()


def test_official_profile_without_overrides_uses_verified_source_settings(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(strata, 'ACTIVE_VARIANT', 'standard')
    monkeypatch.setattr(strata, 'development_policy', lambda: {'process_duty': .1, 'run_tag': 'r1'})  # no machine overrides
    source = tmp_path / 'user-state/Strata/launch/iq1_m-8k.json'
    source.parent.mkdir(parents=True)
    model = tmp_path / 'model.gguf'
    source.write_text(json.dumps({'args': ['--native', str(model), '--max-context', '8192'],
                                 'mtp': False, 'host': '127.0.0.1', 'port': strata.PORT, 'parallel': 1}))
    profile = tmp_path / 'profiles/launch-iq1_m-8k.json'
    profile.parent.mkdir()
    profile.write_text(json.dumps({'source_config': str(source), 'overrides': {}}))
    assert strata.prepared_profile(tmp_path, model, 'coder') == 'launch-iq1_m-8k'
    profile.write_text(json.dumps({'source_config': str(source), 'overrides': {'port': 9999}}))
    assert strata.prepared_profile(tmp_path, model, 'coder') is None


def test_hardware_variant_cannot_replace_model_or_precision_flags(strata_state, monkeypatch):
    monkeypatch.setattr(strata, 'ACTIVE_VARIANT', 'hardware-max')
    path = strata_state / 'strata-development.json'
    path.write_text(json.dumps({'hardware_args': {'--prefill': 'auto', '--resident-budget-gib': '8', '--vram-reserve-mib': '512'}}))
    assert strata.variant_args()['--prefill'] == 'auto'
    assert strata.variant_args()['--conversation-cache-mib'] == '0'
    path.write_text(json.dumps({'hardware_args': {'--native': 'another-model.gguf'}}))
    with pytest.raises(ValueError, match='only measured'):
        strata.variant_args()


def test_image_encoder_threads_use_explicit_pc_capacity_and_reject_invalid_count(strata_state, monkeypatch):
    monkeypatch.setattr(strata.os, 'cpu_count', lambda: 16)
    path = strata_state / 'strata-development.json'
    path.write_text(json.dumps({'process_duty': 1, 'reason': 'User requests PC maximum', 'vision_threads': 8}))
    assert strata.vision_thread_count() == 8
    path.write_text(json.dumps({'vision_threads': 0}))
    with pytest.raises(ValueError, match='Vision CPU threads'):
        strata.vision_thread_count()


def test_hf_request_accepts_only_pinned_huggingface_file_urls():
    rev = 'a' * 40
    assert strata.hf_request(f'https://huggingface.co/o/r/resolve/{rev}/IQ1_M/x.gguf') == ('o/r', rev, 'IQ1_M/x.gguf')
    assert strata.hf_request('https://huggingface.co/o/r/resolve/main/x.gguf') is None
    assert strata.hf_request('https://github.com/o/r/releases/download/v1/x.tar.gz') is None


def test_active_profile_env_selects_named_serving_profile(monkeypatch):
    monkeypatch.setenv('LSS_STRATA_PROFILE', 'qwen36')
    assert strata.active_profile() == 'qwen36'


def test_active_profile_rejects_unknown_env_profile(monkeypatch):
    monkeypatch.setenv('LSS_STRATA_PROFILE', 'nope')
    with pytest.raises(ValueError, match='Unknown Strata profile'):
        strata.active_profile()


def test_active_profile_without_env_or_policy_serves_the_coder(monkeypatch):
    monkeypatch.delenv('LSS_STRATA_PROFILE', raising=False)
    monkeypatch.setattr(strata, 'development_policy', lambda: {'process_duty': .1, 'run_tag': 'r1'})
    assert strata.active_profile() == 'coder'


def test_profile_engine_args_engine_profiles_sets_only_the_listed_model(monkeypatch):
    monkeypatch.setattr(strata, 'development_policy', lambda: {
        'process_duty': .1, 'run_tag': 'r1',
        'engine_profiles': {'qwen36': {'--prefill': '512'}}})
    assert strata.profile_engine_args('qwen36') == {'--prefill': '512'}
    assert strata.profile_engine_args('coder') == {}


def test_profile_engine_args_rejects_engine_profiles_outside_measured_settings(monkeypatch):
    monkeypatch.setattr(strata, 'development_policy', lambda: {
        'process_duty': .1, 'run_tag': 'r1',
        'engine_profiles': {'qwen36': {'--max-context': '9'}}})
    with pytest.raises(ValueError, match='only measured'):
        strata.profile_engine_args('qwen36')


def test_a_deferred_launch_waits_and_retries(monkeypatch):
    from pc_state import DEFERRED
    strata_dev = strata

    import json as json_module
    reasons = iter(["sustained owner load on requested resources", "sustained owner load", None])
    sleeps = []

    def call(command, **kwargs):
        reason = next(reasons)
        if reason is None:
            return 0
        marker = Path(command[command.index("--defer-marker") + 1])
        marker.write_text(json_module.dumps({"reason": reason}), encoding="utf-8")
        return DEFERRED

    monkeypatch.setattr(strata_dev.subprocess, "call", call)
    monkeypatch.setattr(strata_dev.time, "sleep", sleeps.append)
    assert strata_dev.call_until_started(["python", "gpu_run.py", "--", "x"]) == 0
    assert sleeps == [60, 60]
    # Quiet mode is not waited out: the deferral returns to the caller, as before.
    reasons = iter(["quiet mode"])
    sleeps.clear()
    assert strata_dev.call_until_started(["python", "gpu_run.py", "--", "x"]) == DEFERRED
    assert sleeps == []
    # Ctrl+C during the wait returns the deferral, so the caller's failure handling (rollback) runs.
    reasons = iter(["sustained owner load on requested resources"])

    def interrupted(seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(strata_dev.time, "sleep", interrupted)
    assert strata_dev.call_until_started(["python", "gpu_run.py", "--", "x"]) == DEFERRED


def test_qwen4_launch_uses_strata_format_and_per_layer_embeddings(tmp_path, monkeypatch):
    monkeypatch.setattr(strata, 'ACTIVE_VARIANT', 'standard')
    monkeypatch.setattr(strata, 'development_policy', lambda: {'launch_profiles': {'qwen4': {'context': '16k'}}})
    args = strata.launch_args(tmp_path / 'Qwen4-35B-A3B-Compact.strata', 'qwen4')
    assert args[args.index('--family') + 1] == 'qwen4-35b-a3b'
    assert args[args.index('--model') + 1] == 'Compact'
    assert args[args.index('--ple') + 1] == 'q4'
    assert args[args.index('--context') + 1] == '16k'
    assert [name for name, _digest, _size in strata.PROFILES['qwen4']['files']] == [
        'Qwen4-35B-A3B-Compact.strata', 'Qwen4-35B-A3B-PLE-Q4.gguf']
