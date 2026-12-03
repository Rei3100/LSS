import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'hooks'))
import allocation_guard as subject

NOW = datetime(2026, 12, 2, 3, 30, tzinfo=timezone.utc)


def usage(five=None, week=None, recorded=NOW):
    limits = {}
    if five:
        limits['five_hour'] = {'used_percentage': five[0], 'resets_at': (NOW + five[1]).timestamp()}
    if week:
        limits['seven_day'] = {'used_percentage': week[0], 'resets_at': (NOW + week[1]).timestamp()}
    return {'recorded_at': recorded.isoformat(), 'rate_limits': limits}


def state(tmp_path, doc=None, until=NOW + timedelta(hours=8)):
    if until is not None:
        (tmp_path / subject.LONG_RUN_FILE).write_text(json.dumps({'until': until.isoformat()}), encoding='utf-8')
    if doc is not None:
        (tmp_path / subject.USAGE_FILE).write_text(json.dumps(doc), encoding='utf-8')
    return tmp_path


def test_straight_line_marks_a_window_behind_only_past_the_slack():
    # 2.5 h into a 5 h window: the straight line to 99% is 49.5%.
    row = subject.window_pace('five_hour', 40.0, (NOW + timedelta(hours=2.5)).timestamp(), NOW)
    assert row['expected'] == 49.5 and not row['behind'] and row['minutes_left'] == 150
    assert subject.window_pace('five_hour', 39.0, (NOW + timedelta(hours=2.5)).timestamp(), NOW)['behind']
    assert row['resets_jst'] == '12-02 15:00'


def test_more_wanted_when_short_window_behind_and_weekly_not_ahead():
    found = subject.pace(usage((11, timedelta(hours=1)), (56, timedelta(hours=9))), NOW)
    assert found['more_wanted'] and not found['near_limit']
    # A weekly window far ahead of its line holds the short window back.
    found = subject.pace(usage((11, timedelta(hours=1)), (90, timedelta(days=5))), NOW)
    assert not found['more_wanted']
    # Past the weekly line by less than the slack is still ahead: 24 h before reset the line is 84.9%.
    found = subject.pace(usage((11, timedelta(hours=1)), (90, timedelta(hours=24))), NOW)
    assert found['windows']['seven_day']['expected'] == 84.9 and not found['more_wanted']


def test_near_limit_never_pushes():
    found = subject.pace(usage((40, timedelta(hours=1)), (97.5, timedelta(hours=9))), NOW)
    assert found['near_limit'] and not found['more_wanted']


def test_stale_missing_or_expired_usage_is_unknown():
    assert subject.pace(usage((10, timedelta(hours=1)), recorded=NOW - timedelta(hours=1)), NOW) is None
    assert subject.pace(None, NOW) is None
    assert subject.pace({'recorded_at': 'x'}, NOW) is None
    assert subject.pace(usage((10, timedelta(seconds=-1))), NOW) is None


def test_stop_blocks_once_when_behind_even_with_background_work(tmp_path):
    root = state(tmp_path, usage((11, timedelta(hours=1)), (56, timedelta(hours=9))))
    reason = subject.stop_decision({'background_tasks': [{'id': 'b1'}]}, root, NOW)
    assert 'behind the allocation pace' in reason and 'five_hour 11% used' in reason
    assert subject.stop_decision({'background_tasks': [], 'stop_hook_active': True}, root, NOW) is None


def test_stop_blocks_once_for_weekly_allowance_with_five_hour_headroom(tmp_path, monkeypatch, capsys):
    root = state(tmp_path, usage((75, timedelta(hours=1)), (90, timedelta(hours=5))))
    monkeypatch.setattr(subject, 'state_dir', lambda: root)
    event = {'background_tasks': [{'id': 'b1'}]}
    for active in (False, True):
        event['stop_hook_active'] = active
        monkeypatch.setattr(sys, 'stdin', io.TextIOWrapper(io.BytesIO(json.dumps(event).encode())))
        assert subject.main(['stop'], now=NOW) == 0
        output = capsys.readouterr().out
        if active:
            assert output == ''
        else:
            decision = json.loads(output)
            assert decision['decision'] == 'block'
            assert 'weekly allowance left near its reset' in decision['reason']
            assert 'seven_day 90% used' in decision['reason']


@pytest.mark.parametrize(('week', 'recorded'), [
    ((40, timedelta(hours=5, seconds=1)), NOW),
    ((90.1, timedelta(hours=1)), NOW),
    ((40, timedelta(0)), NOW),
    ((0, timedelta(days=7)), NOW),
    ((40, timedelta(hours=1)), NOW - timedelta(minutes=16)),
    (None, NOW),
])
def test_weekly_rule_allows_stop_without_fresh_spare_allowance_near_reset(tmp_path, week, recorded):
    root = state(tmp_path, usage((75, timedelta(hours=1)), week, recorded=recorded))
    assert subject.stop_decision({'background_tasks': [{'id': 'b1'}]}, root, NOW) is None


def test_spending_run_ends_at_weekly_reset(tmp_path):
    root = state(tmp_path, usage((10, timedelta(hours=1)), (0, timedelta(days=7))), until=NOW)
    assert subject.stop_decision({'background_tasks': []}, root, NOW) is None


@pytest.mark.parametrize('five', [(97, timedelta(hours=1)), None])
def test_weekly_rule_requires_confirmed_five_hour_headroom(tmp_path, five):
    root = state(tmp_path, usage(five, (40, timedelta(hours=1))))
    assert subject.stop_decision({'background_tasks': [{'id': 'b1'}]}, root, NOW) is None


def test_stale_five_hour_near_limit_overrides_weekly_and_idle_rules(tmp_path):
    doc = usage((97, timedelta(hours=1)), (40, timedelta(hours=1)))
    doc['rate_limits']['five_hour']['recorded_at'] = (NOW - timedelta(minutes=16)).isoformat()
    assert subject.stop_decision({'background_tasks': []}, state(tmp_path, doc), NOW) is None


def test_weekly_reset_horizon_and_remaining_allowance_are_configurable(tmp_path, monkeypatch):
    root = state(tmp_path, usage((75, timedelta(hours=1)), (92, timedelta(hours=6))))
    event = {'background_tasks': [{'id': 'b1'}]}
    monkeypatch.setenv('DEVENV_CLAUDE_WEEKLY_RESET_HOURS', '6')
    assert subject.stop_decision(event, root, NOW) is None
    monkeypatch.setenv('DEVENV_CLAUDE_WEEKLY_MIN_REMAINING_PERCENT', '8')
    assert 'weekly allowance' in subject.stop_decision(event, root, NOW)
    monkeypatch.setenv('DEVENV_CLAUDE_WEEKLY_RESET_HOURS', 'invalid')
    assert subject.stop_decision(event, root, NOW) is None


def test_stop_blocks_when_idle_without_usage_and_allows_with_background_work(tmp_path):
    root = state(tmp_path)
    assert 'nothing is running' in subject.stop_decision({'background_tasks': []}, root, NOW)
    assert subject.stop_decision({'background_tasks': [{'id': 'b1'}]}, root, NOW) is None
    # Without the field the harness gives no evidence of idleness: allow.
    assert subject.stop_decision({}, root, NOW) is None


def test_stop_allows_outside_a_long_run_or_near_the_limit(tmp_path):
    assert subject.stop_decision({'background_tasks': []}, state(tmp_path, until=None), NOW) is None
    expired = tmp_path / 'expired'
    expired.mkdir()
    assert subject.stop_decision({'background_tasks': []}, state(expired, until=NOW - timedelta(minutes=1)), NOW) is None
    near = tmp_path / 'near'
    near.mkdir()
    root = state(near, usage((98, timedelta(hours=1))))
    assert subject.stop_decision({'background_tasks': []}, root, NOW) is None


def test_statusline_records_usage_and_prints_pace(tmp_path, monkeypatch, capsys):
    event = {'rate_limits': {'five_hour': {'used_percentage': 11, 'resets_at': (NOW + timedelta(hours=4)).timestamp()},
                             'other': {'x': 1}}}
    event['rate_limits']['five_hour']['account_id'] = 'should-not-be-kept'
    doc = subject.record_usage(event, tmp_path, NOW)
    saved = json.loads((tmp_path / subject.USAGE_FILE).read_text(encoding='utf-8'))
    assert saved == doc and saved['rate_limits'] == {'five_hour': {'used_percentage': 11, 'resets_at': event['rate_limits']['five_hour']['resets_at'],
                                                                     'recorded_at': NOW.isoformat()}}
    assert subject.status_line(doc, NOW) == '5h 11%/20% ->16:30 | 7d UNKNOWN'
    assert subject.record_usage({}, tmp_path, NOW) is None
    assert subject.status_line(None, NOW) == '5h UNKNOWN | 7d UNKNOWN'


def test_main_never_fails_and_prints_a_block_decision(tmp_path, monkeypatch, capsys):
    root = state(tmp_path)
    monkeypatch.setattr(subject, 'state_dir', lambda: root)
    monkeypatch.setattr(sys, 'stdin', io.TextIOWrapper(io.BytesIO(b'{"background_tasks": []}')))
    assert subject.main(['stop'], now=NOW) == 0
    assert json.loads(capsys.readouterr().out)['decision'] == 'block'
    seen = json.loads((root / subject.STOP_EVENT_FILE).read_text(encoding='utf-8'))
    assert seen['keys'] == ['background_tasks'] and seen['background_tasks'] == 0
    monkeypatch.setattr(sys, 'stdin', io.TextIOWrapper(io.BytesIO(b'not json')))
    assert subject.main(['stop'], now=NOW) == 0 and capsys.readouterr().out == ''


def test_stale_near_limit_record_still_allows_the_stop(tmp_path):
    root = state(tmp_path, usage((98, timedelta(hours=1)), recorded=NOW - timedelta(minutes=40)))
    assert subject.stop_decision({'background_tasks': []}, root, NOW) is None


def test_unreadable_usage_record_allows_the_stop(tmp_path):
    root = state(tmp_path)
    (root / subject.USAGE_FILE).write_text('{broken', encoding='utf-8')
    assert subject.stop_decision({'background_tasks': []}, root, NOW) is None


def test_weekly_ahead_is_compared_before_rounding():
    # 7 days minus 3.4 h before reset the line is about 97.0%; 2 days in it is a fraction above a rounded value.
    resets = NOW + timedelta(days=7) * (1 - 50 / 99) + timedelta(seconds=1)
    row = subject.window_pace('seven_day', 50.0, resets.timestamp(), NOW)
    assert row['expected'] == 50.0 and row['ahead']


def test_statusline_drops_invalid_values(tmp_path):
    event = {'rate_limits': {'five_hour': {'used_percentage': {'account_id': 'x'}, 'resets_at': 1},
                             'seven_day': {'used_percentage': 30, 'resets_at': (NOW + timedelta(days=1)).timestamp()}}}
    doc = subject.record_usage(event, tmp_path, NOW)
    assert list(doc['rate_limits']) == ['seven_day']


def test_statusline_keeps_the_other_window_until_it_resets(tmp_path):
    soon = (NOW + timedelta(hours=1)).timestamp()
    subject.record_usage({'rate_limits': {'five_hour': {'used_percentage': 98, 'resets_at': soon}}}, tmp_path, NOW)
    week = {'used_percentage': 40, 'resets_at': (NOW + timedelta(days=2)).timestamp()}
    doc = subject.record_usage({'rate_limits': {'seven_day': week}}, tmp_path, NOW)
    assert doc['rate_limits']['five_hour'] == {'used_percentage': 98, 'resets_at': soon, 'recorded_at': NOW.isoformat()}
    later = NOW + timedelta(hours=2)
    doc = subject.record_usage({'rate_limits': {'seven_day': week}}, tmp_path, later)
    assert list(doc['rate_limits']) == ['seven_day']


def test_a_carried_window_keeps_its_measurement_time(tmp_path):
    soon = (NOW + timedelta(hours=1)).timestamp()
    subject.record_usage({'rate_limits': {'five_hour': {'used_percentage': 10, 'resets_at': soon}}}, tmp_path, NOW)
    later = NOW + timedelta(hours=1, minutes=-10)
    week = {'used_percentage': 50, 'resets_at': (NOW + timedelta(days=2)).timestamp()}
    doc = subject.record_usage({'rate_limits': {'seven_day': week}}, tmp_path, later)
    # An hour-old 10% reading must not count as fresh just because the weekly window was reported now.
    result = subject.pace(doc, later)
    assert result is not None and 'five_hour' not in result['windows'] and not result['more_wanted']


def test_uninterpretable_usage_record_allows_the_stop(tmp_path):
    bad_window = json.dumps({'recorded_at': NOW.isoformat(), 'rate_limits': {'five_hour': {'used_percentage': 'unknown', 'resets_at': 1}}})
    negative = json.dumps({'recorded_at': NOW.isoformat(), 'rate_limits': {'five_hour': {'used_percentage': -1, 'resets_at': 1}}})
    for content in ('null', '{}', '{"recorded_at": "x", "rate_limits": {}}', bad_window, negative):
        root = state(tmp_path)
        (root / subject.USAGE_FILE).write_text(content, encoding='utf-8')
        assert subject.stop_decision({'background_tasks': []}, root, NOW) is None
