"""Keep the Claude allocation on pace during a long run; standard library only.

    allocation_guard.py statusline   # statusLine command: records rate_limits, prints a short line
    allocation_guard.py stop         # Stop hook: blocks one stop when work should continue

During a long run, use about 99% of each Claude 5-hour window without reaching the limit. Also use spare
weekly allowance near its reset when the 5-hour window has room. The hook checks both windows and can
prompt Claude to start the next independent unit when work would otherwise pause.

Usage comes from the statusLine JSON (``rate_limits.five_hour`` and ``seven_day``: ``used_percentage`` 0-100,
``resets_at`` Unix seconds), which Claude Code sends only to the statusLine command. The statusline mode writes
it to ``claude-usage.json`` in the development state directory; the stop mode and ``whatsnext.py`` read it.

The stop mode acts only while ``long-run.json`` in the same directory names a future ``until`` (UTC ISO 8601).
For a run that uses spare weekly allowance, set ``until`` to the weekly reset so Claude can return to
coordinating with minimal usage. Override the weekly defaults of 5 hours before reset and 10 percentage
points remaining with ``DEVENV_CLAUDE_WEEKLY_RESET_HOURS`` and ``DEVENV_CLAUDE_WEEKLY_MIN_REMAINING_PERCENT``.
It blocks at most once per stop: when Claude Code is already continuing because of this hook
(``stop_hook_active``), the next stop is allowed, so a turn that really must end (the owner asked only a
question, or every useful action is blocked) ends with one more stop. Any error allows the stop.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

TARGET = 99.0          # percent of a window the owner wants used by its reset
SLACK = 10.0           # percentage points behind the straight line before the hook pushes
WINDOWS = {'five_hour': timedelta(hours=5), 'seven_day': timedelta(days=7)}
WEEKLY_RESET_HOURS = 5.0
WEEKLY_MIN_REMAINING_PERCENT = 10.0
FRESH = timedelta(minutes=15)
JST = timezone(timedelta(hours=9))
USAGE_FILE = 'claude-usage.json'
LONG_RUN_FILE = 'long-run.json'
STOP_EVENT_FILE = 'claude-stop-event.json'


def state_dir():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from dev_state import dev_state_root
    return dev_state_root()


def window_pace(window, used, resets_at, now):
    """Expected use on a straight line to TARGET at the reset, and whether `used` is behind it by more than SLACK."""
    length = WINDOWS[window]
    left = max(timedelta(0), datetime.fromtimestamp(resets_at, timezone.utc) - now)
    elapsed = min(1.0, max(0.0, 1 - left / length))
    line = TARGET * elapsed
    # Pushing needs a clear lag (SLACK); holding back needs only being past the line (compared unrounded).
    return {'window': window, 'used': used, 'expected': round(line, 1), 'behind': used < line - SLACK,
            'ahead': used > line, 'resets_jst': datetime.fromtimestamp(resets_at, JST).strftime('%m-%d %H:%M'),
            'minutes_left': int(left.total_seconds() // 60)}


def allocation_setting(name, default, maximum):
    try:
        value = float(os.environ.get(name, default))
    except ValueError:
        return default
    return value if 0 < value <= maximum else default


def pace(usage, now):
    """Per-window pace from a recorded usage document, or None when it is missing or stale.

    Windows whose reset has passed are skipped. A weekly push requires a fresh 5-hour reading for headroom."""
    if not isinstance(usage, dict):
        return None
    try:
        recorded = datetime.fromisoformat(usage['recorded_at'])
    except (KeyError, TypeError, ValueError):
        return None
    if recorded.tzinfo is None:
        return None
    rows = {}
    for window in WINDOWS:
        item = (usage.get('rate_limits') or {}).get(window)
        if not isinstance(item, dict):
            continue
        # A window carried over from an earlier statusLine report keeps the time it was measured.
        try:
            measured = datetime.fromisoformat(item['recorded_at']) if 'recorded_at' in item else recorded
        except (TypeError, ValueError):
            continue
        if measured.tzinfo is None or now - measured > FRESH:
            continue
        used, resets = item.get('used_percentage'), item.get('resets_at')
        if type(used) not in (int, float) or type(resets) not in (int, float) or resets <= now.timestamp():
            continue
        rows[window] = window_pace(window, float(used), resets, now)
    if not rows:
        return None
    short = rows.get('five_hour')
    weekly = rows.get('seven_day')
    near_limit = any(r['used'] >= TARGET - 2 for r in rows.values())
    short_wanted = bool(short and short['behind'] and not (weekly and weekly['ahead']))
    weekly_wanted = False
    if short and weekly and not near_limit:
        reset_hours = allocation_setting('DEVENV_CLAUDE_WEEKLY_RESET_HOURS', WEEKLY_RESET_HOURS, 7 * 24)
        min_remaining = allocation_setting('DEVENV_CLAUDE_WEEKLY_MIN_REMAINING_PERCENT',
                                           WEEKLY_MIN_REMAINING_PERCENT, 100)
        seconds_left = usage['rate_limits']['seven_day']['resets_at'] - now.timestamp()
        weekly_wanted = seconds_left <= reset_hours * 3600 and 100 - weekly['used'] >= min_remaining
    return {'windows': rows, 'more_wanted': weekly_wanted or (short_wanted and not near_limit),
            'weekly_wanted': weekly_wanted, 'near_limit': near_limit}


def recorded_near_limit(usage, now):
    """True when any recorded window that has not reset yet is within 2 points of the target, however old the
    record is: usage only grows until the reset, so a stale near-limit reading still holds."""
    limits = usage.get('rate_limits') if isinstance(usage, dict) else None
    for item in (limits or {}).values():
        if not isinstance(item, dict):
            continue
        used, resets = item.get('used_percentage'), item.get('resets_at')
        if type(used) in (int, float) and type(resets) in (int, float) and resets > now.timestamp()                 and used >= TARGET - 2:
            return True
    return False


def valid_record(usage):
    if not isinstance(usage, dict):
        return False
    try:
        recorded = datetime.fromisoformat(usage['recorded_at'])
    except (KeyError, TypeError, ValueError):
        return False
    limits = usage.get('rate_limits')
    if recorded.tzinfo is None or not isinstance(limits, dict):
        return False
    for item in limits.values():   # every recorded window must hold a valid percentage and reset time
        if not isinstance(item, dict):
            return False
        used, resets = item.get('used_percentage'), item.get('resets_at')
        if type(used) not in (int, float) or not 0 <= used <= 100 or type(resets) not in (int, float):
            return False
    return True


def long_run_active(state, now):
    try:
        data = json.loads((Path(state) / LONG_RUN_FILE).read_text(encoding='utf-8-sig'))
        until = datetime.fromisoformat(data['until'])
    except (OSError, KeyError, TypeError, ValueError):
        return False
    return until.tzinfo is not None and now < until


def describe(rows):
    return ', '.join(f"{r['window']} {r['used']:.0f}% used (straight line {r['expected']:.0f}%, resets {r['resets_jst']} JST)"
                     for r in rows.values())


def stop_decision(event, state, now):
    """The reason to block this stop, or None to allow it."""
    if event.get('stop_hook_active') or not long_run_active(state, now):
        return None
    try:
        usage = json.loads((Path(state) / USAGE_FILE).read_text(encoding='utf-8'))
    except FileNotFoundError:
        usage = None   # the statusLine has not reported: decide by background work alone
    except (OSError, ValueError):
        return None    # an unreadable record is an error, and errors allow the stop
    else:
        if not valid_record(usage):
            return None    # so is a record that cannot be interpreted
    if recorded_near_limit(usage, now):
        return None
    found = pace(usage, now)
    if found and found['near_limit']:
        return None   # within 2 points of the target: never push Claude toward its limit, even when idle
    running = event.get('background_tasks')
    idle = isinstance(running, list) and not running
    if found and found['more_wanted']:
        reason = ('Claude has weekly allowance left near its reset' if found['weekly_wanted']
                  else 'Claude is behind the allocation pace')
        return ('Long run: ' + reason + ' (' + describe(found['windows']) + '). '
                'Do not end the turn waiting on one job: start the next independent unit by dev-loop '
                '(whatsnext.py, PROGRESS.md next steps), in parallel with what is running. '
                'If the owner only asked a question or every useful action is blocked, stop again.')
    if idle:
        detail = f" ({describe(found['windows'])})" if found else ''
        return ('Long run: nothing is running in the background and the turn is ending' + detail + ', so no '
                'notification will resume the work. Start the next unit by dev-loop (whatsnext.py, PROGRESS.md '
                'next steps). If the owner only asked a question or every useful action is blocked, stop again.')
    return None


def record_usage(event, state, now):
    limits = event.get('rate_limits')
    if not isinstance(limits, dict):
        return None
    kept = {}
    for window in WINDOWS:   # only the percentage and reset time, never other fields the harness may add
        item = limits.get(window)
        if isinstance(item, dict):
            used, resets = item.get('used_percentage'), item.get('resets_at')
            if type(used) in (int, float) and 0 <= used <= 100 and type(resets) in (int, float):
                kept[window] = {'used_percentage': used, 'resets_at': resets, 'recorded_at': now.isoformat()}
    path = Path(state) / USAGE_FILE
    # The statusLine may send only one window; keep the other's earlier reading until it resets.
    try:
        earlier = json.loads(path.read_text(encoding='utf-8'))
        previous = earlier.get('rate_limits') or {}
        earlier_at = earlier.get('recorded_at')
    except (OSError, ValueError, AttributeError):
        previous, earlier_at = {}, None
    for window in WINDOWS:
        item = previous.get(window) if isinstance(previous, dict) else None
        if window not in kept and isinstance(item, dict) and type(item.get('resets_at')) in (int, float)                 and item['resets_at'] > now.timestamp() and type(item.get('used_percentage')) in (int, float):
            measured = item.get('recorded_at', earlier_at)
            if isinstance(measured, str):   # without a measurement time the carried reading could pass as fresh
                kept[window] = {'used_percentage': item['used_percentage'], 'resets_at': item['resets_at'],
                                'recorded_at': measured}
    doc = {'recorded_at': now.isoformat(), 'rate_limits': kept}
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(doc), encoding='utf-8')
    os.replace(temp, path)
    return doc


def record_stop_event(event, state, now):
    """Keep the field names (never the values) of the last Stop input, so the idle rule's reliance on
    ``background_tasks`` can be checked against what the harness really sends."""
    tasks = event.get('background_tasks')
    doc = {'recorded_at': now.isoformat(), 'keys': sorted(event),
           'background_tasks': len(tasks) if isinstance(tasks, list) else None}
    path = Path(state) / STOP_EVENT_FILE
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(doc), encoding='utf-8')
    os.replace(temp, path)


def status_line(doc, now):
    found = pace(doc, now) if doc else None
    windows = found['windows'] if found else {}
    parts = []
    for window, label in (('five_hour', '5h'), ('seven_day', '7d')):
        row = windows.get(window)
        if row is None:
            parts.append(f'{label} UNKNOWN')
        else:
            parts.append(f"{label} {row['used']:.0f}%/{row['expected']:.0f}% ->{row['resets_jst'][-5:]}")
    return ' | '.join(parts)


def main(argv=None, now=None):
    mode = (argv or sys.argv[1:] or [''])[0]
    now = now or datetime.now(timezone.utc)
    try:
        event = json.loads(sys.stdin.buffer.read(1024 * 1024) or b'{}')
        state = state_dir()
        if mode == 'statusline':
            print(status_line(record_usage(event, state, now), now))
            return 0
        if mode == 'stop':
            record_stop_event(event, state, now)
            reason = stop_decision(event, state, now)
            if reason:
                print(json.dumps({'decision': 'block', 'reason': reason}))
            return 0
    except Exception:  # A broken guard must never trap the session.
        if mode == 'statusline':
            print('usage: unavailable')
        return 0
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
