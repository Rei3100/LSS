"""Apply the latest signed Strata engine and Control and keep the last smoke-tested pin.

    python scripts/strata_update.py check
    python scripts/strata_update.py apply --allow-minor
    python scripts/strata_update.py rollback

Exit 3 defers work when a server, the GPU lease, or memory is unavailable,
or when apply --allow-minor has insufficient SSD capacity.
Receipts, interrupted updates, and rejected candidates use development state.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from uuid import uuid4

try:
    from scripts import strata_pin
    from scripts.dev_state import dev_state_root
except ModuleNotFoundError:  # Direct execution outside the checkout root.
    import strata_pin
    from dev_state import dev_state_root

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from pc_state import DEFERRED, write_state  # noqa: E402

REPO = 'https://github.com/Niko1221/Strata'
RECEIPTS = dev_state_root(ROOT) / 'strata-updates'
FLAGS = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
COMPONENTS = ('engine', 'control')
UPDATER_SHA256 = hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


class Refused(RuntimeError):
    """The update was refused before acceptance."""


class Deferred(RuntimeError):
    """A resource was unavailable and the same candidate may be tried later."""


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8-sig'))


def valid_hash(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def version(value):
    return value.get('version') if isinstance(value, dict) else value


def decide(report: dict, pin: dict, *, allow_minor=False) -> dict:
    if not report.get('ok'):
        return {'action': 'refuse', 'reason': report_error(report)}
    feed = report['feed']
    if feed.get('trusted_by') != 'built-in keys':
        return {'action': 'refuse', 'reason': 'the feed was not verified with the built-in keys'}
    sequence = feed.get('sequence')
    if type(sequence) is not int or sequence < (pin.get('feed_sequence') or 0):
        return {'action': 'refuse', 'reason': 'feed sequence is missing or went backwards'}
    decision = {'action': 'current', 'feed_sequence': sequence, 'packages': {}}
    for name in COMPONENTS:
        entry = report[name]
        if entry['status'] not in ('available', 'failed-before', 'skipped'):
            continue
        offered = entry['offered']
        old, new = version(entry['installed']), version(offered)
        if old and strata_pin.version_tuple(new) <= strata_pin.version_tuple(old):
            continue
        if old and not allow_minor and strata_pin.version_tuple(new)[:2] != strata_pin.version_tuple(old)[:2]:
            return {**decision, 'action': 'refuse', 'reason': f'{name} {old} -> {new} requires --allow-minor'}
        if not valid_hash(offered.get('sha256')):
            return {**decision, 'action': 'refuse', 'reason': f'{name} has no SHA256 in the signed feed'}
        if name == 'engine' and not valid_hash(offered.get('manifest_sha256')):
            return {**decision, 'action': 'refuse', 'reason': 'engine has no manifest SHA256 in the signed feed'}
        decision['packages'][name] = offered
    if decision['packages']:
        decision['action'] = 'update'
    return decision


def versions(pair: dict) -> dict:
    return {name: version(pair[name]) for name in COMPONENTS}


def applied_versions(report: dict, before: dict) -> dict:
    """Official rows use an engine object and a Control version string."""
    actual = versions(before)
    seen = set()
    for row in report['results']:
        name = row['component']
        if name not in COMPONENTS:
            continue
        if name in seen:
            raise Refused(f'duplicate {name} result')
        seen.add(name)
        if row.get('changed'):
            actual[name] = version(row.get('installed_after'))
            if not actual[name]:
                raise Refused(f'no activated {name} version in the apply result')
        elif version(row.get('installed_before')) != actual[name]:
            raise Refused(f'apply reported an unexpected pre-update {name} version')
    if seen != set(COMPONENTS):
        raise Refused('the apply result does not account for both components')
    return actual


def step_pin(pin, decision, actual, active, installed_package=None):
    tag = decision['tag']
    engine = decision['packages'].get('engine')
    if engine and actual['engine'] != version(decision['before']['engine']):
        archive = engine['url']
        sha = engine['sha256']
        engine_tag = tag
    elif installed_package:
        archive, sha, engine_tag = installed_package['url'], installed_package['sha256'], tag
    else:
        known = next((entry for entry in (pin, pin.get('previous')) if entry and entry['engine'] == actual['engine']
                      and (not entry.get('active') or entry['active']['engine'] == active['engine'])), None)
        archive = known['engine_archive'] if known else None
        sha = known['engine_sha256'] if known else None
        engine_tag = known.get('engine_release_tag', known['release_tag']) if archive else None
    installer_tag = (strata_pin.DEFAULT_PIN['release_tag'] if pin['install_sha256'] == strata_pin.DEFAULT_PIN['install_sha256']
                     else pin['release_tag'])
    return strata_pin.advance(pin, {
        **actual, 'release_tag': tag, 'terminal': pin.get('terminal'),
        'engine_archive': archive, 'engine_sha256': sha, 'engine_release_tag': engine_tag,
        'install_sha256': pin['install_sha256'],
        'install_release_tag': pin.get('install_release_tag', installer_tag),
        'feed_sequence': decision['feed_sequence'], 'active': active,
        'pinned_utc': utc_now(),
    })


def report_error(report):
    errors = [row['error'] for row in report.get('results', []) if row.get('error')]
    error = report.get('error', {})
    return error.get('message') or ('; '.join(errors) if errors else 'Strata returned no successful result')


def busy(report):
    return report.get('error', {}).get('code') == 7 or any(
        row.get('exit_code') == 7 for row in report.get('results', []))


# Run in Strata's bundled Python so verification uses the installed Control's own keys and package rules.
BOOTSTRAP = '''
import runpy, sys
from pathlib import Path
bundle, script, action, argument = sys.argv[1:]
sys.path[:0] = [bundle, str(Path(script).parent)]
runpy.run_path(script)['component_command'](action, argument)
'''


def component_command(action, argument):
    class HiddenPopen(subprocess.Popen):
        def __init__(self, args, *positional, **options):
            if os.name == 'nt':
                options['creationflags'] = options.get('creationflags', 0) | FLAGS
                if isinstance(args, (list, tuple)) and Path(args[0]).stem.lower() in ('powershell', 'pwsh'):
                    shell_options = {arg.lower() for arg in args[1:] if isinstance(arg, str)}
                    hidden = [] if '-windowstyle' in shell_options else ['-WindowStyle', 'Hidden']
                    noninteractive = [] if '-noninteractive' in shell_options else ['-NonInteractive']
                    args = [args[0], *noninteractive, *hidden, *args[1:]]
            super().__init__(args, *positional, **options)

    subprocess.Popen = HiddenPopen
    if action == 'cli':
        from strata_cli.cli import main
        raise SystemExit(main(json.loads(argument)))
    if action == 'smoke-stop':
        from strata_control import runtime
        instances = runtime.active_managed_instances()
        stopped = [runtime.stop(item['profile'], timeout=180) for item in instances]
        print(json.dumps({'ok': all(item.get('ok') for item in stopped)}))
        return

    from strata_control import engine_component as ec, feed, signing, updater
    root = ec.components_dir()
    request = json.loads(argument)
    ctx = updater.Context(components=root, source=request.get('source', ''),
                          trusted=signing.load_trusted_keys(), hardware=updater.detect_hardware(),
                          force=True, wait=0, emit=lambda event: None)
    try:
        with updater.update_lock(root):
            state = updater.State(root)
            if action in ('apply', 'restore'):
                recover_stale_runtimes()
            if action == 'restore':
                result = restore_components(updater, ec, ctx, state, request)
            else:
                before = active_components(updater, ec, ctx)
                if action == 'active':
                    result = {'active': before}
                else:
                    verified = updater.open_feed(ctx, state)
                    state.save()  # Keep upstream's highest accepted feed sequence across rollback.
                    result = inspect_feed(updater, ctx, state, verified, before)
                    if action == 'apply':
                        result = apply_components(updater, ctx, state, verified, result, request)
        print(json.dumps({'ok': True, **result}))
    except (updater.UpdateError, feed.FeedError, signing.SignatureError, Refused, Deferred) as exc:
        print(json.dumps({'ok': False, 'error': {
            'code': 7 if isinstance(exc, Deferred) else getattr(exc, 'exit_code', 5), 'message': str(exc)}}))


def recover_stale_runtimes():
    from strata_control import profiles, runtime

    for item in runtime.active_managed_instances():
        if item['state'] == 'stale':
            try:
                runtime._recover_stale(item['profile'], wait=5)
            except (profiles.ProfileError, OSError) as exc:
                raise Deferred(f"cannot verify that a stale Strata runtime is idle: {exc}") from exc


def active_components(updater, ec, ctx):
    engine, _ = updater.installed_engine(ctx.components, ctx.hardware)
    engine_view = {'version': engine.version, 'folder': engine.root.name, 'signed': bool(engine.signature),
                   'manifest_sha256': updater._manifest_sha(engine.root)} if engine else None
    control = updater.active_control(ctx.components)
    return {'engine': engine_view, 'control': control or {'version': ec.runtime_version(), 'folder': None}}


def inspect_feed(updater, ctx, state, feed, before):
    engine = updater.decide_engine(feed, ctx, state)
    control = updater.decide_control(feed, ctx, state)
    package = next((p for p in feed.control if p.platform == ctx.hardware['platform']), None)
    control['offered'] = {'version': package.version, 'sha256': package.sha256} if package else None
    offered = engine.get('offered')
    installed_package = (offered if offered and before['engine']
                         and before['engine']['manifest_sha256'] == offered['manifest_sha256'] else None)
    return {'active': before, 'engine': engine, 'control': control, 'installed_package': installed_package,
            'feed': {'sequence': feed.sequence, 'trusted_by': 'built-in keys'}}


def apply_components(updater, ctx, state, feed, checked, request):
    expected = request['decision']
    if checked['active'] != expected['before'] or feed.sequence != expected['feed_sequence']:
        raise Deferred('the active components or signed feed changed before apply')
    for name, offer in expected['packages'].items():
        if checked[name]['offered'] != offer:
            raise Refused(f'the signed {name} package changed between check and apply')
    serving = ctx.serving

    def check_resources():
        if reason := memory_blocker(*request['memory']):
            raise Deferred(reason)
        return serving()

    ctx.serving = check_resources  # Upstream also checks this after downloading and before switching.
    updater.idle_gate(ctx)
    results = []
    for name, apply in (('engine', updater.update_engine), ('control', updater.update_control)):
        installed = checked[name]['installed']
        if name not in expected['packages']:
            results.append({'component': name, 'changed': False, 'installed_before': installed})
            continue
        try:
            results.append(apply(ctx, feed, state))
        except updater.UpdateError as exc:
            results.append({'component': name, 'status': 'failed', 'error': str(exc),
                            'exit_code': 7 if getattr(exc, 'busy', False) else exc.exit_code,
                            'candidate_failed': isinstance(exc, updater.TestStartFailed) and not exc.busy})
            break
        finally:
            state.save()
    return {'ok': all(not row.get('exit_code') for row in results), 'results': results}


def restore_components(updater, ec, ctx, state, request):
    from strata_control import engine_library

    current = active_components(updater, ec, ctx)
    target = request.get('active')
    if target is None:  # Older pins record versions only.
        engine = engine_library.find_entry(engine_library.list_engines(ctx), request['engine'], 'qwen')
        control = current['control']
        if control['version'] != request['control']:
            control = state.section('control').get('previous')
        if not control or control['version'] != request['control']:
            raise Refused('the previous Control pointer is unavailable')
        target = {'engine': {'folder': engine['folder'], 'version': request['engine']}, 'control': control}
    if current == target:
        return {'target': target}
    updater.idle_gate(ctx)
    if current['engine'] != target['engine']:
        engine_library.use_qwen_unlocked(ctx, state, target['engine']['folder'])
    if current['control'] != target['control']:
        pointer = updater.control_dir(ctx.components) / 'active.json'
        if target['control']['folder']:
            write_state(pointer, target['control'])
        else:
            pointer.unlink(missing_ok=True)
    return {'target': target}


class Ops:
    def __init__(self):
        import strata_dev
        self.dev = strata_dev
        self.home, self.model = strata_dev.paths('coder')

    def latest_tag(self) -> str:
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args, **kwargs):
                return None
        import ssl
        try:
            import certifi
        except ImportError:
            cafile = None
        else:
            cafile = certifi.where()
        https = urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile=cafile))
        opener = urllib.request.build_opener(NoRedirect, https)
        try:
            with opener.open(urllib.request.Request(f'{REPO}/releases/latest', method='HEAD'), timeout=60):
                pass
        except urllib.error.HTTPError as exc:
            tag = exc.headers.get('Location', '').rsplit('/releases/tag/', 1)[-1]
            if exc.code in (301, 302, 303, 307, 308) and re.fullmatch(r'v\d+(\.\d+){1,3}', tag):
                return tag
        raise Refused('could not read the latest Strata release tag')

    def bundle(self, control=None) -> Path:
        base = self.home / 'components' / 'control'
        if control is None:
            pointer = base / 'active.json'
            control = read_json(pointer) if pointer.exists() else {}
        folder = control.get('folder')
        bundle = base / folder if folder else self.home / 'terminal' / 'current'
        if folder and (bundle.resolve().parent != base.resolve()
                       or (bundle / 'VERSION').read_text(encoding='utf-8-sig').strip() != control['version']):
            raise Refused('the active Control pointer does not identify its installed bundle')
        if not (bundle / 'strata.py').is_file() or not (bundle / 'python' / 'python.exe').is_file():
            raise Refused('the Control interpreter or entry point is missing')
        return bundle

    def native(self, action, argument, *, control=None, check=True, runtime=None):
        bundle = self.bundle(control)
        env = self.dev.environment(self.home)
        # The official bundle must use only its built-in trust roots and run without handover.
        env.pop('STRATA_UPDATE_TRUSTED_KEYS', None)
        env['STRATA_HANDOVER'] = '1'
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        if runtime is not None:
            env['STRATA_RUNTIME_DIR'] = str(runtime)
        if action == 'cli' or runtime is not None:
            env['STRATA_NO_ACQUIRE'] = '1'
        command = [str(bundle / 'python' / 'python.exe'), '-c', BOOTSTRAP,
                   str(bundle), str(Path(__file__).resolve()), action, json.dumps(argument)]
        proc = subprocess.run(command, env=env, capture_output=True, text=True, encoding='utf-8', errors='replace',
                              timeout=3600 if action == 'apply' else 1500, creationflags=FLAGS, stdin=subprocess.DEVNULL)
        if action == 'cli':
            if check and proc.returncode:
                raise RuntimeError(f'Strata {argument[0]} exited {proc.returncode}: {proc.stderr[-500:]}')
            return proc
        try:
            return json.loads(proc.stdout.strip().splitlines()[-1])
        except (IndexError, ValueError):
            raise RuntimeError(f'Strata {action} produced no result (exit {proc.returncode}): {proc.stderr[-500:]}') from None

    def active(self):
        return require_ok(self.native('active', {}))['active']

    def check(self, tag):
        return self.native('check', {'source': f'{REPO}/releases/download/{tag}'})

    def run_update(self, decision):
        return self.native('apply', {'source': f"{REPO}/releases/download/{decision['tag']}", 'decision': decision,
                                     'memory': self.dev.admission_requirements('coder')})

    def restore(self, snapshot):
        target = snapshot.get('active')
        control = target['control'] if target else None
        restored = require_ok(self.native('restore', snapshot, control=control))['target']
        actual = self.active()
        if (versions(actual) != versions(restored) or actual['control'] != restored['control']
                or actual['engine']['folder'] != restored['engine']['folder']
                or ('manifest_sha256' in restored['engine'] and actual['engine'] != restored['engine'])):
            raise Refused('the active engine and Control do not match the saved pair')
        return actual

    def server_running(self):
        with socket.socket() as probe:
            probe.settimeout(1)
            return probe.connect_ex(('127.0.0.1', self.dev.PORT)) == 0

    def memory_blocker(self):
        return memory_blocker(*self.dev.admission_requirements('coder'))

    def admit_smoke(self):
        if self.server_running():
            raise Deferred('a Strata server is running')
        if reason := self.memory_blocker():
            raise Deferred(reason)

    def require_ready_model(self):
        from dev_hot_paths import require_hot
        require_hot(self.home, 'Strata runtime')
        require_hot(self.model, 'Strata model')
        for name, _digest, size in self.dev.PROFILES['coder']['files']:
            path = self.model.parent / name
            if not path.is_file() or path.stat().st_size != size:
                raise Refused('install the Coder model before running the update smoke')

    def start_smoke(self, runtime):
        def run(*args):
            proc = self.native('cli', [*args, '--output', 'json'], check=False, runtime=runtime)
            try:
                report = json.loads(proc.stdout.strip().splitlines()[-1])
            except (IndexError, ValueError):
                report = None
            if not isinstance(report, dict):
                raise RuntimeError(f'Strata {args[0]} produced no startup result (exit {proc.returncode})')
            return proc.returncode, report

        self.dev.require_model_files(self.model, 'coder')
        profile = self.dev.prepared_profile(self.home, self.model, 'coder')
        if profile is None:
            code, report = run(*self.dev.launch_args(self.model, 'coder'))
            if code == 0 and report.get('ok') and self.dev.URL in report.get('urls', []):
                return
            if code == 6:  # A launch can save a valid profile before its synchronous startup fails.
                profile = self.dev.prepared_profile(self.home, self.model, 'coder')
        if profile is not None:
            # The HTTP listener opens before Control has verified a first token from this managed instance.
            code, report = run('runtime', 'start', '--profile', profile, '--wait', '1200')
            if report.get('engine_fallback'):
                raise RuntimeError('Strata fell back to the previous engine during the smoke start')
            if code == 0 and report.get('ok') and report.get('state') == 'ready':
                return
        error = report.get('error') or report.get('engine_problem') or report.get('message')
        if isinstance(error, dict):
            error = error.get('message') or error.get('code')
        phase = report.get('phase') or report.get('state')
        detail = ', '.join(str(value) for value in (phase, error) if value)
        raise RuntimeError(f"Strata smoke startup failed (exit {code}): {detail or 'no ready instance reported'}")

    def gate(self, out):
        self.admit_smoke()
        with socket.socket() as probe:
            try:
                probe.bind(('127.0.0.1', self.dev.PORT))
            except OSError as exc:
                if exc.errno in (48, 98, 10048) or getattr(exc, 'winerror', None) == 10048:
                    raise Deferred('a Strata server is using the smoke port') from exc
                raise
        # Reuse the profile settings, with an isolated runtime so cleanup cannot stop another server.
        runtime = out / 'smoke-runtime'
        started = False
        try:
            try:
                self.start_smoke(runtime)
                started = True
                report = api_smoke(self.dev.request)
                write_state(out / 'smoke.json', report)
                return report
            finally:
                if not self.native('smoke-stop', {}, runtime=runtime)['ok']:
                    raise Deferred('the smoke runtime is still stopping')
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            if not started and not isinstance(exc, Deferred):
                self.admit_smoke()  # After cleanup, classify a port race or memory pressure as a deferral.
            raise


def api_smoke(request):
    health = request('/health')
    models = request('/v1/models')
    model_id = models['data'][0]['id']
    if not isinstance(model_id, str) or not model_id:
        raise ValueError('the API returned no model identifier')
    token = 'LSS_CurrentBest_cue_001'
    expected = {'status': 'ok', 'value': 42}
    schema = {'type': 'object', 'properties': {'status': {'type': 'string', 'enum': ['ok']},
              'value': {'type': 'integer', 'enum': [42]}},
              'required': ['status', 'value'], 'additionalProperties': False}

    def reply(prompt, **options):
        result = request('/v1/chat/completions', {
            'model': model_id, 'messages': [{'role': 'user', 'content': prompt}],
            'max_tokens': 256, 'temperature': 0, 'chat_template_kwargs': {'enable_thinking': False}, **options})
        return result['choices'][0]['message']['content'].strip()

    content = reply('Return an object with status ok and value 42.',
                    response_format={'type': 'json_schema',
                                     'json_schema': {'name': 'strata_smoke', 'strict': True, 'schema': schema}})
    try:
        data = json.loads(content, object_pairs_hook=unique_object)
        json_ok = data == expected and type(data['value']) is int
    except ValueError:
        json_ok = False
    identifier_ok = reply(f'Output exactly this identifier, unchanged: {token}') == token
    return {'health': health, 'model': model_id, 'json_schema': json_ok,
            'identifier': identifier_ok, 'passed': json_ok and identifier_ok}


def memory_blocker(required_ram, required_commit):
    from gpu_run import memory_headroom
    commit, ram = memory_headroom()
    if ram < required_ram or commit < required_commit:
        return (f'Strata smoke needs {required_ram:g} GB free RAM and {required_commit:g} GB commit headroom'
                f' (available {ram:.1f} and {commit:.1f} GB)')


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('duplicate JSON property')
    return result


def require_ok(report):
    if not report.get('ok'):
        error = report_error(report)
        if busy(report):
            raise Deferred(error)
        raise Refused(error)
    return report


def do_check(ops, pin, *, allow_minor=False):
    tag = ops.latest_tag()
    report = ops.check(tag)
    if busy(report):
        raise Deferred(report_error(report))
    return {**decide(report, pin, allow_minor=allow_minor), 'tag': tag,
            'before': report.get('active'), 'installed_package': report.get('installed_package')}


def utc_now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def write_receipt(receipt, directory):
    path = directory / f"{receipt['started_utc'].replace(':', '')}-{receipt['id']}-{receipt['command']}.json"
    write_state(path, {**receipt, 'updated_utc': utc_now()})
    return path


@contextlib.contextmanager
def single_instance(directory=RECEIPTS):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'apply.lock').open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            lock.seek(0)
            acquire = lambda: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            acquire = lambda: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            acquire()
        except OSError as exc:
            raise Deferred('another Strata update is running') from exc
        yield


def apply_update(ops, pin, out, directory, *, allow_minor=False, force=False, save=strata_pin.save):
    pending = directory / 'pending.json'
    rejected = directory / 'rejected.json'
    result = {}

    def finish(status, **details):
        return {**result, 'status': status, **details}

    def recover(transaction):
        if transaction.get('pin_after') != pin:
            restored = ops.restore({'active': transaction['before']})
            if restored != transaction['before']:
                raise Refused('the active engine and Control do not match the saved pair')
            result['restored'] = restored
        pending.unlink()

    if pending.exists():
        recover(read_json(pending))

    decision = result['decision'] = do_check(ops, pin, allow_minor=allow_minor)
    if decision['action'] != 'update':
        return finish('refused', reason=decision['reason']) if decision['action'] == 'refuse' else finish('current')
    key = {'tag': decision['tag'], 'sha256': {name: pkg['sha256'] for name, pkg in decision['packages'].items()},
           'updater_sha256': UPDATER_SHA256}
    history = read_json(rejected) if rejected.exists() else {'candidates': []}
    # A legacy entry has no updater hash and therefore records a failure from before this revision.
    if key in history['candidates'] and not force:
        return finish('rejected-candidate', reason='this release and package combination already failed')
    before = decision['before']
    if not before or not (before['engine'] or {}).get('signed') or not version(before['control']):
        return finish('refused', reason='the active signed engine and Control could not be saved')
    ops.admit_smoke()
    ops.require_ready_model()
    transaction = {'before': before, 'candidate': key}
    write_state(pending, transaction)

    def revert(status, reason, *, reject=False):
        if reject and key not in history['candidates']:
            history['candidates'].append(key)
            write_state(rejected, history)
        try:
            if ops.server_running():
                raise Deferred('a Strata server is running')
            recover(transaction)
        except Deferred as exc:
            return finish('deferred', reason=str(exc), recovery_pending=True, update_failure=reason)
        except Exception as exc:
            return finish('failed-rollback', reason=reason, rollback_error=str(exc), recovery_pending=True)
        return finish(status, reason=reason, reverted=True)

    try:
        update = result['update'] = ops.run_update(decision)
        if not update.get('ok'):
            error = report_error(update)
            if busy(update):
                return revert('deferred', error)
            rejected_package = update.get('error', {}).get('code') == 5 or any(
                row.get('exit_code') == 5 or row.get('candidate_failed') for row in update.get('results', []))
            return revert('failed-update', error, reject=rejected_package)
        actual = applied_versions(update, before)
        active = result['active_after'] = ops.active()
        if actual != versions(active):
            raise Refused('the apply result disagrees with the active components')
        for name in COMPONENTS:
            if active[name] != before[name] and name not in decision['packages']:
                raise Refused(f'the unrequested {name} changed')
        if active == before:
            pending.unlink()
            return finish('current')
        control = decision['packages'].get('control')
        if control and active['control'] != before['control'] and active['control'].get('sha256') != control['sha256']:
            raise Refused('the active Control hash differs from the signed feed')
        engine = decision['packages'].get('engine')
        if engine and active['engine'] != before['engine'] and active['engine'].get('manifest_sha256') != engine['manifest_sha256']:
            raise Refused('the active engine manifest hash differs from the signed feed')
        if not active['engine'].get('signed'):
            raise Refused('the active engine is unsigned')
        candidate = step_pin(pin, decision, actual, active, decision['installed_package'])
    except Deferred as exc:
        return revert('deferred', str(exc))
    except Refused as exc:
        return revert('failed-update', str(exc), reject=True)
    except Exception as exc:
        return revert('failed-update', f'{type(exc).__name__}: {exc}')

    try:
        gate = result['gate'] = ops.gate(out)
        if not gate.get('passed'):
            return revert('reverted', 'smoke failed', reject=True)
        if ops.active() != active:
            raise Deferred('the active components changed during smoke')
        write_state(pending, {**transaction, 'pin_after': candidate})
        save(candidate)
    except Deferred as exc:
        return revert('deferred', str(exc))
    except Exception as exc:
        return revert('reverted', f'{type(exc).__name__}: {exc}', reject='gate' not in result)
    pending.unlink()
    return finish('applied', pin_after=candidate)


EXIT_CODES = {'applied': 0, 'current': 0, 'rolled-back': 0, 'dry-run': 0, 'rejected-candidate': 0,
              'deferred': DEFERRED, 'refused': 2}


def admitted_work(request, out):
    ops = Ops()
    ops.dev.select_variant('coder')
    command, pin = request['command'], strata_pin.load()
    if ops.server_running():
        raise Deferred('a Strata server is running')
    if command == 'rollback':
        target = pin.get('previous') or pin
        restored = ops.restore(target)
        if versions(restored) != versions(target):
            raise Refused('the active components did not return to the requested pin')
        if target is not pin:
            strata_pin.save({**target, 'previous': None})
        return {'status': 'rolled-back', 'restored': restored}
    return apply_update(ops, pin, out, out.parent, **request['options'])


def update_worker(request, out):
    try:
        result = admitted_work(read_json(request), out)
    except Deferred as exc:
        result = {'status': 'deferred', 'reason': str(exc)}
    except (OSError, ValueError, RuntimeError) as exc:
        result = {'status': 'error', 'reason': f'{type(exc).__name__}: {exc}'}
    write_state(out / 'result.json', result)
    return EXIT_CODES.get(result['status'], 1)


def run_admitted(ops, request, out):
    plan = out / 'request.json'
    marker = out / 'deferred.json'
    write_state(plan, request)
    python = Path(sys.executable)
    if python.name.lower() == 'pythonw.exe':
        python = python.with_name('python.exe')
    storage_args = ['--no-wait-storage'] if request['command'] == 'apply' and request['options']['allow_minor'] else []
    command = [str(python), str(ROOT / 'scripts' / 'gpu_run.py'), '--purpose', 'Strata update',
               '--needs', 'cpu,disk', '--owned-job', '--defer-if-busy', '--defer-marker', str(marker),
               *storage_args,
               '--duty', str(ops.dev.study_duty()), *ops.dev.performance_args(),
               '--protect', str(ops.home), '--protect', str(ops.model.parent), '--protect', str(out),
               '--', str(python), str(Path(__file__).resolve()), '_update-worker',
               '--request', str(plan), '--out', str(out)]
    process = subprocess.run(command, creationflags=FLAGS, stdin=subprocess.DEVNULL, capture_output=True,
                             text=True, encoding='utf-8', errors='replace')
    result = out / 'result.json'
    if result.exists():
        return read_json(result)
    if process.returncode == DEFERRED:
        reason = read_json(marker)['reason'] if marker.exists() else process.stderr.strip()
        return {'status': 'deferred', 'reason': reason or 'admission deferred'}
    return {'status': 'error', 'reason': f'update worker exit {process.returncode}: {process.stderr[-500:]}'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['check', 'apply', 'rollback', '_update-worker'])
    parser.add_argument('--allow-minor', action='store_true')
    parser.add_argument('--force', action='store_true', help='retry a previously rejected release/package combination')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--tolerance', type=int, help=argparse.SUPPRESS)  # Legacy callers may still pass it.
    parser.add_argument('--request', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--out', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.command == '_update-worker':
        return update_worker(args.request, args.out)
    ops = Ops()
    if args.command == 'check' or args.dry_run:
        try:
            decision = do_check(ops, strata_pin.load(), allow_minor=args.allow_minor)
        except Deferred as exc:
            print(str(exc), file=sys.stderr)
            return DEFERRED
        print(json.dumps(decision, indent=2))
        return {'current': 0, 'update': 0 if args.dry_run else 10, 'refuse': 2}[decision['action']]
    receipt = {'command': args.command, 'started_utc': utc_now(), 'id': uuid4().hex, 'status': 'running'}
    out = RECEIPTS / receipt['id']
    try:
        with single_instance(RECEIPTS):
            write_receipt(receipt, RECEIPTS)
            if ops.server_running():
                raise Deferred('a Strata server is running')
            ops.dev.select_variant('coder')
            if args.command == 'apply' and (reason := ops.memory_blocker()) and not (RECEIPTS / 'pending.json').exists():
                raise Deferred(reason)
            request = {'command': args.command, 'options': {'allow_minor': args.allow_minor, 'force': args.force}}
            receipt.update(run_admitted(ops, request, out))
    except Deferred as exc:
        receipt.update(status='deferred', reason=str(exc))
    except (OSError, ValueError, RuntimeError) as exc:
        receipt.update(status='error', reason=f'{type(exc).__name__}: {exc}')
    write_receipt(receipt, RECEIPTS)
    print(json.dumps({k: receipt.get(k) for k in ('status', 'reason', 'decision')}, indent=2))
    return EXIT_CODES.get(receipt['status'], 1)


if __name__ == '__main__':
    raise SystemExit(main())
