"""Signed, side-by-side, gated and reversible Strata updates for the development runtime.

    python scripts/strata_update.py check            # signed feed vs pin; exit 0 current, 10 update available
    python scripts/strata_update.py apply            # one signed step, smoke + fixed bench, revert on failure
    python scripts/strata_update.py rollback         # manual: components rollback + previous pin

Rules (every one is a refusal, never a silent skip, and writes a receipt to `.state/strata-updates/`):
- Only the signed feed (built-in keys, `ok`, status `available`) of the release tag GitHub names as latest is used;
  never an unsigned `latest` file, and the feed's replay-protection sequence may not go backwards.
- One step: a single `strata update`; the engine must go up within the same 0.N series unless --allow-minor; a version
  that was reverted before (`rejected` in the pin) needs --force.
- The official updater installs the new engine/Control beside the old one and test-starts it; the engine archive hash
  must equal the signed feed's SHA256 when the archive is kept on disk.
- Gate: `strata_dev.py smoke --bench` (exact JSON/identifier controls plus the generic coding bench). Fewer previously
  passing tasks than the baseline minus the tolerance, a failed smoke or a decode-speed drop below 70% reverts with
  `strata components rollback` and the previous pin.
- GPU lease, quiet mode, and sustained GPU, GPU memory, CPU and disk load are checked before the signed feed check
  for `apply`. If the start is deferred (exit 3), Strata is unchanged. Update and validation share that GPU lease.
  The schedule is the user-level agent kit's task "Agent Kit DevTools Update" (every 15 min, at logon and at session
  start; `strata` entry of ~/.agent-kit/updaters.json runs `apply` and treats exit 3 as blocked).
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from uuid import uuid4

try:
    from scripts.dev_state import dev_state_root
except ModuleNotFoundError:  # Direct execution outside the checkout root.
    from dev_state import dev_state_root


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import strata_pin  # noqa: E402
from pc_state import DEFERRED, read_state, write_state  # noqa: E402

REPO = 'https://github.com/Niko1221/Strata'
RECEIPTS = dev_state_root(ROOT) / 'strata-updates'
FLAGS = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
GATE_TASKS = ('parse_duration,split_csv_line,merge_intervals,shortest_path,find_duplicate_files,safe_join,LRUCache,'
              'extract_semver,toposort,fix_rolling_average,write_test_slugify,longctx_add_trimmed_mean,longctx_fix_quantiles')
SPEED_FLOOR = 0.70
APPLY_EXIT = {'current': 0, 'dry-run': 0, 'applied': 0, 'refused': 2, 'deferred': DEFERRED}


class Refused(RuntimeError):
    """The update is not applied; the message is the receipt's reason."""


# ---------------------------------------------------------------- pure decisions (unit-tested with fakes)

def decide(report: dict, pin: dict, *, allow_minor=False, force=False) -> dict:
    """Turn `strata update --check --output json` into an action: current / update / refuse (+reason)."""
    if not report.get('ok'):
        return {'action': 'refuse', 'reason': f"feed check failed: {report.get('error', {}).get('message', report)}"}
    feed = report.get('feed', {})
    if feed.get('trusted_by') != 'built-in keys':
        return {'action': 'refuse', 'reason': f"feed is not signed by the built-in keys ({feed.get('trusted_by')!r})"}
    engine = report.get('engine', {})
    offered, installed = engine.get('offered'), engine.get('installed')
    base = {'feed_sequence': feed.get('sequence'), 'installed_engine': (installed or {}).get('version'),
            'offered_engine': (offered or {}).get('version'), 'control_offered': report.get('control', {}).get('offered'),
            'control_installed': report.get('control', {}).get('installed')}
    if not offered or engine.get('status') != 'available':
        return {'action': 'current', **base, 'reason': f"engine status {engine.get('status')!r}"}
    if not installed or not installed.get('signed', False):
        return {'action': 'refuse', **base, 'reason': 'installed engine is not a signed package'}
    sha = offered.get('sha256', '')
    if len(sha) != 64:
        return {'action': 'refuse', **base, 'reason': 'offered engine has no SHA256 in the signed feed'}
    new, old = strata_pin.version_tuple(offered['version']), strata_pin.version_tuple(pin['engine'])
    if new <= old:
        return {'action': 'current', **base, 'reason': 'offered engine is not newer than the pin'}
    if new[:2] != old[:2] and not allow_minor:
        return {'action': 'refuse', **base, 'reason': f"{pin['engine']} -> {offered['version']} is not one patch step (use --allow-minor)"}
    if offered['version'] in pin.get('rejected', []) and not force:
        return {'action': 'refuse', **base, 'reason': f"{offered['version']} was reverted before (use --force)"}
    if base['installed_engine'] != pin['engine']:
        return {'action': 'refuse', **base, 'reason': f"installed engine {base['installed_engine']} differs from the pin {pin['engine']}; resolve first"}
    sequence = pin.get('feed_sequence') or 0
    if (feed.get('sequence') or 0) < sequence:
        return {'action': 'refuse', **base, 'reason': 'feed sequence went backwards (replayed feed)'}
    return {'action': 'update', **base, 'engine_archive': offered['url'], 'engine_sha256': sha,
            'download_bytes': offered.get('size')}


def regression(baseline: dict | None, result: dict, tolerance=1) -> str | None:
    """Reason to revert, or None. `baseline`/`result` hold passed_ids, ids_run and decode_tok_s."""
    if not result.get('smoke_passed', False):
        return 'smoke failed'
    if not result.get('ids_run'):
        return f"coding bench produced no result (gate exit {result.get('exit')})"
    if result.get('exit', 0) != 0:
        return f"validation failed (gate exit {result['exit']})"
    if baseline and baseline.get('ids_run'):
        common = set(baseline.get('ids_run') or []) & set(result.get('ids_run') or [])
        lost = sorted((set(baseline.get('passed_ids', [])) & common) - set(result.get('passed_ids', [])))
        if len(lost) > tolerance:
            return f'quality regression: {len(lost)} previously passing tasks now fail ({", ".join(lost)})'
        speed, base = result.get('decode_tok_s'), baseline.get('decode_tok_s')
        if speed and base and speed < SPEED_FLOOR * base:
            return f'decode speed {speed} tok/s is below {SPEED_FLOOR:.0%} of baseline {base}'
    return None


def step_pin(pin: dict, decision: dict, tag: str, control: str, baseline: dict | None) -> dict:
    new = {'release_tag': tag, 'terminal': tag.lstrip('v'), 'control': control, 'engine': decision['offered_engine'],
           'engine_archive': decision['engine_archive'], 'engine_sha256': decision['engine_sha256'],
           'install_sha256': pin['install_sha256'], 'feed_sequence': decision['feed_sequence'],
           'bench_baseline': baseline, 'pinned_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    return strata_pin.advance(pin, new)


# ---------------------------------------------------------------- real operations (replaced by fakes in tests)

class Ops:
    def __init__(self):
        import strata_dev
        self.dev = strata_dev
        self.home, self.model = strata_dev.paths('coder')

    def latest_tag(self) -> str:
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args, **kwargs):
                return None
        # Python's own Windows store load misses issuers Schannel fetches on demand (CERTIFICATE_VERIFY_FAILED on
        # github.com); the venv's certifi bundle verifies, as in lss/acquisition/provider.py.
        import ssl
        import certifi
        https = urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile=certifi.where()))
        opener = urllib.request.build_opener(NoRedirect, https)
        try:
            opener.open(urllib.request.Request(f'{REPO}/releases/latest', method='HEAD'), timeout=60)
        except urllib.error.HTTPError as exc:
            location = exc.headers.get('Location', '')
            if exc.code in (301, 302, 303, 307, 308) and '/releases/tag/' in location:
                return location.rsplit('/', 1)[1]
        raise Refused('could not read the latest release tag from GitHub')

    def cli_json(self, *args, timeout=3600):
        terminal = self.home / 'terminal' / 'current'
        proc = subprocess.run([str(terminal / 'python' / 'python.exe'), str(terminal / 'strata.py'), *args],
                              env=self.dev.environment(self.home), capture_output=True, text=True, timeout=timeout,
                              creationflags=FLAGS, stdin=subprocess.DEVNULL)
        try:
            return json.loads(proc.stdout.strip().splitlines()[-1]) if proc.stdout.strip() else {'ok': False, 'error': {'message': proc.stderr[-500:]}}
        except ValueError:
            return {'ok': False, 'error': {'message': (proc.stdout + proc.stderr)[-500:]}}

    def check(self, tag: str) -> dict:
        return self.cli_json('update', '--check', '--output', 'json', '--feed', f'{REPO}/releases/download/{tag}')

    def lease_held(self) -> bool:
        api = ctypes.WinDLL('kernel32', use_last_error=True)
        api.CreateMutexW.restype = ctypes.c_void_p
        api.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        api.ReleaseMutex.argtypes = api.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = api.CreateMutexW(None, False, 'Local\\LSS-CUDA-Device-0-v1')
        if not handle:
            return True
        try:
            state = api.WaitForSingleObject(handle, 0)
            if state in (0, 0x80):
                api.ReleaseMutex(handle)
                return False
            return True
        finally:
            api.CloseHandle(handle)

    def server_running(self) -> bool:
        with socket.socket() as probe:
            probe.settimeout(1)
            return probe.connect_ex(('127.0.0.1', self.dev.PORT)) == 0

    def run_admitted(self, pin: dict, out: Path, **options) -> tuple[int, dict]:
        """Admit the update and its gate together, using the gate's configured process duty."""
        request = out / 'request.json'
        marker = out / 'start.defer.json'
        result = out / 'result.json'
        worker = [sys.executable, str(Path(__file__).resolve()), '_update-worker',
                  '--request', str(request.resolve()), '--out', str(out.resolve())]
        command = [sys.executable, str(ROOT / 'scripts' / 'gpu_run.py'), '--needs', 'cpu,disk',
                   '--purpose', 'Strata update', '--owned-job', '--defer-if-lease-held',
                   '--duty', str(self.dev.study_duty()),
                   *self.dev.performance_args(), '--defer-marker', str(marker.resolve()),
                   '--protect', str(self.home), '--protect', str(self.model.parent), '--protect', str(out), '--', *worker]
        write_state(request, {'pin_before': pin, 'options': options})
        try:
            code = subprocess.run(command, creationflags=FLAGS, stdin=subprocess.DEVNULL).returncode
        finally:
            request.unlink(missing_ok=True)
        if result.exists():
            return code, json.loads(result.read_text(encoding='utf-8'))
        deferred = read_state(marker) if code == DEFERRED else None
        marker.unlink(missing_ok=True)
        if isinstance(deferred, dict) and deferred.get('reason'):
            return DEFERRED, {'status': 'deferred', 'reason': deferred['reason']}
        return 1, {'status': 'error', 'reason': f'update worker produced no result (exit {code})'}

    def require_ready_model(self) -> None:
        self.dev.require_ready_model(self.home, self.model, 'coder')

    def run_update(self, tag: str) -> dict:
        self.dev.recover_stale(self.home)  # a dead launch's record otherwise blocks the engine step as "serving"
        return self.cli_json('update', '--output', 'json', '--wait', '0', '--feed', f'{REPO}/releases/download/{tag}')

    def archive_sha(self, name: str) -> str | None:
        for root in (self.home / 'components', self.home / 'downloads'):
            for candidate in root.rglob(name) if root.exists() else []:
                with candidate.open('rb') as stream:
                    return hashlib.file_digest(stream, 'sha256').hexdigest()
        return None

    def gate(self, label: str, out: Path, candidate: dict) -> dict:
        """Smoke and bench run directly under the update worker's existing GPU lease."""
        smoke = out / 'smoke.json'
        gate_pin = (out / 'gate-pin.json').resolve()
        write_state(gate_pin, candidate)
        code = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'strata_dev.py'), 'smoke', '--worker',
                               '--out', str(smoke), '--bench', label, '--bench-only', GATE_TASKS],
                              creationflags=FLAGS, stdin=subprocess.DEVNULL,
                              env={**os.environ, 'LSS_STRATA_PIN': str(gate_pin)}).returncode
        result = {'smoke_passed': False, 'exit': code}
        with contextlib.suppress(OSError, ValueError):
            result['smoke_passed'] = bool(json.loads(smoke.read_text(encoding='utf-8')).get('passed'))
        with contextlib.suppress(OSError, ValueError):
            result.update(bench_digest(json.loads((out / 'bench' / f'{label}.json').read_text(encoding='utf-8'))))
        return result

    def rollback(self) -> dict:
        return self.cli_json('components', 'rollback', '--output', 'json')

    def installed_engine(self) -> str | None:
        report = self.cli_json('components', 'engine', '--output', 'json')
        return (report.get('engine') or {}).get('version') if report.get('ok') else None


def bench_digest(bench: dict) -> dict:
    rows = [r for r in bench['rows'] if r.get('status') != 'skipped-context']
    summary = bench['summary']
    return {'ids_run': [r['id'] for r in rows], 'passed_ids': [r['id'] for r in rows if r.get('passed')],
            'decode_tok_s': summary.get('decode_tok_s_median'), 'label': summary.get('label')}


# ---------------------------------------------------------------- orchestration

def write_receipt(receipt: dict, directory: Path = RECEIPTS) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    receipt['updated_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    path = directory / f"{receipt['started_utc'].replace(':', '')}-{receipt['command']}.json"
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temp.replace(path)
    return path


@contextlib.contextmanager
def single_instance(directory: Path = RECEIPTS):
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / 'apply.lock'
    if lock.exists():
        try:
            pid = int(lock.read_text())
            alive = pid != os.getpid() and subprocess.run(['tasklist', '/FI', f'PID eq {pid}', '/NH'], capture_output=True,
                                                          text=True, creationflags=FLAGS).stdout.count(str(pid)) > 0
        except ValueError:
            alive = False
        if alive:
            raise Refused(f'another Strata update (pid {pid}) is running')
    lock.write_text(str(os.getpid()))
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            lock.unlink()


def do_check(ops, pin, **options) -> dict:
    tag = ops.latest_tag()
    decision = decide(ops.check(tag), pin, **options)
    decision['tag'] = tag
    return decision


def do_apply(ops, pin, *, directory: Path = RECEIPTS, allow_minor=False, force=False, tolerance=1,
             dry_run=False) -> tuple[int, dict]:
    started = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    receipt = {'command': 'apply', 'started_utc': started, 'pin_before': pin, 'status': 'running'}
    out = directory / f"{started.replace(':', '')}-{uuid4().hex}"
    write_receipt(receipt, directory)

    def finish(code, status, **extra):
        receipt.update(status=status, **extra)
        write_receipt(receipt, directory)
        return code, receipt

    try:
        options = {'allow_minor': allow_minor, 'force': force, 'tolerance': tolerance}
        if dry_run:
            result = apply_update(ops, pin, out, dry_run=True, **options)
            return finish(APPLY_EXIT.get(result['status'], 1), **result)
        if ops.lease_held() or ops.server_running():
            return finish(DEFERRED, 'deferred', reason='GPU lease held or a Strata server is running')
        code, result = ops.run_admitted(pin, out, **options)
        return finish(code, **result)
    except Refused as exc:
        return finish(2, 'refused', reason=str(exc))
    except Exception as exc:  # unattended: retain the cause in the receipt
        return finish(1, 'error', reason=f'{type(exc).__name__}: {exc}')


def apply_update(ops, pin, out, *, allow_minor=False, force=False, tolerance=1,
                 dry_run=False, save=strata_pin.save) -> dict:
    """Apply one signed step after admission. Keep the normal pin until the gate passes."""
    result = {}
    changed = False

    def revert(reason, rejected_pin=None):
        nonlocal changed
        changed = False  # a second rollback would switch back to the candidate
        rolled = result['rollback'] = ops.rollback()
        if not rolled.get('ok', True):
            return dict(result, status='error', reason=f'{reason}; engine rollback failed', reverted=False)
        if rejected_pin is not None:
            save(rejected_pin)
        return dict(result, status='reverted', reason=reason, reverted=True)

    try:
        decision = result['decision'] = do_check(ops, pin, allow_minor=allow_minor, force=force)
        if decision['action'] == 'current':
            return dict(result, status='current')
        if decision['action'] == 'refuse':
            return dict(result, status='refused', reason=decision['reason'])
        if dry_run:
            return dict(result, status='dry-run')
        ops.require_ready_model()
        update = result['update'] = ops.run_update(decision['tag'])
        steps = {row['component']: row for row in update.get('results', [])}
        # A failed or incomplete update is not rolled back automatically: Strata may not have saved its
        # rollback target yet, and an automatic rollback would move its next target onto the candidate.
        # The pin stays, and a manual rollback restores the pinned engine. Only a validated switch reverts.
        # The engine query only adds evidence: when it fails, the update's own report decides, as on main.
        installed = None
        with contextlib.suppress(Exception):
            installed = ops.installed_engine()
        result['installed_engine_after'] = installed
        if not update.get('ok'):
            why = str(update.get('error', update))[:500]
            return dict(result, status='failed-update', reason=why, reverted=False)
        if installed is not None and installed != decision['offered_engine']:
            why = f"expected engine {decision['offered_engine']} after the update, found {installed}"
            return dict(result, status='failed-update', reason=why, reverted=False)
        changed = True
        kept = ops.archive_sha(decision['engine_archive'])
        if kept is not None and kept != decision['engine_sha256']:
            return revert('installed engine archive hash differs from the signed feed')
        control_step = steps.get('control', {})
        control = control_step.get('installed_after') or control_step.get('installed_before') or control_step.get('installed')
        control = control or (update.get('control') or {}).get('installed') or decision.get('control_installed') or pin['control']
        candidate = step_pin(pin, decision, decision['tag'], str(control), pin.get('bench_baseline'))
        gate = result['gate'] = ops.gate(f"update-{decision['offered_engine']}", out, candidate)
        why = regression(pin.get('bench_baseline'), gate, tolerance)
        if why:
            return revert(why, strata_pin.revert(candidate))
        baseline = {k: gate.get(k) for k in ('label', 'ids_run', 'passed_ids', 'decode_tok_s')}
        final = {**candidate, 'bench_baseline': baseline}
        save(final)
        return dict(result, status='applied', pin_after=final)
    except Refused as exc:
        return dict(result, status='refused', reason=str(exc))
    except Exception as exc:
        reverted = False
        if changed:
            with contextlib.suppress(Exception):
                rolled = result['rollback'] = ops.rollback()
                reverted = rolled.get('ok', True)
        return dict(result, status='error', reason=f'{type(exc).__name__}: {exc}', reverted=reverted)


def update_worker(request: Path, out: Path) -> int:
    plan = json.loads(request.read_text(encoding='utf-8'))
    ops = Ops()
    if ops.server_running():
        reason = 'a Strata server is running'
    else:
        # Admit with the requirements of the validation launch, which runs without --variant.
        reason = ops.dev.memory_blocker('coder', ops.dev.launch_variant('coder', 'smoke'))
    if reason:
        result = {'status': 'deferred', 'reason': reason}
    else:
        result = apply_update(ops, plan['pin_before'], out, **plan['options'])
    write_state(out / 'result.json', result)
    return APPLY_EXIT.get(result['status'], 1)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['check', 'apply', 'rollback', '_update-worker'])
    parser.add_argument('--allow-minor', action='store_true')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--tolerance', type=int, default=1, help='previously passing bench tasks that may fail before reverting')
    parser.add_argument('--request', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    if args.command == '_update-worker':
        if args.request is None or args.out is None:
            parser.error('_update-worker requires --request and --out')
        return update_worker(args.request, args.out)
    ops = Ops()
    if args.command == 'check':
        decision = do_check(ops, strata_pin.load(), allow_minor=args.allow_minor, force=args.force)
        print(json.dumps(decision, indent=2))
        return {'current': 0, 'update': 10}.get(decision['action'], 2)
    with single_instance():
        pin = strata_pin.load()
        if args.command == 'rollback':
            # An engine that an interrupted update left different from the pin is recovered to the pin,
            # which stays; otherwise the rollback moves engine and pin to the previous version.
            if ops.installed_engine() in (None, pin['engine']):
                try:
                    previous = strata_pin.revert(pin)
                except ValueError as exc:
                    print(str(exc), file=sys.stderr)
                    return 2
            else:
                previous = None
            if ops.lease_held() or ops.server_running():
                print('GPU lease held or a Strata server is running', file=sys.stderr)
                return DEFERRED
            rolled = ops.rollback()
            ok = rolled.get('ok', True)
            if ok and previous is None:
                ok = ops.installed_engine() == pin['engine']
                rolled = dict(rolled, recovered_to_pin=ok)
            elif ok:
                strata_pin.save(previous)
            write_receipt({'command': 'rollback', 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                           'status': 'rolled-back' if ok else 'failed-rollback', 'result': rolled})
            return 0 if ok else 1
        code, receipt = do_apply(ops, pin, allow_minor=args.allow_minor, force=args.force, tolerance=args.tolerance,
                                 dry_run=args.dry_run)
        print(json.dumps({k: receipt.get(k) for k in ('status', 'reason', 'decision')}, indent=2))
        return code


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Refused as exc:
        print(f'strata_update: {exc}', file=sys.stderr)
        raise SystemExit(2)
