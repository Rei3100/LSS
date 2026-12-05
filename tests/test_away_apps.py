from contextlib import contextmanager, nullcontext
from dataclasses import replace
import json
from pathlib import Path, PureWindowsPath
import sys
from types import SimpleNamespace

import pytest

from scripts import away_apps, idle_local_ai, local_llm, pc_state, strata_ledger, strata_process_job


class Desktop:
    owner = "owner"

    def __init__(self, state, apps=()):
        self.state = state
        self.candidates = apps
        self.ram = 2
        self.commit = 8
        self.audio = False
        self.received = {}
        self.now = 100.0
        self.running_pids = {app.pid for app in apps}
        self.close_attempts = []
        self.launches = []
        self.refuse_close = set()
        self.refuse_launch = set()
        self.window_delay = 0
        self.launch_checks = []
        self.restarted = {}
        self.events = []
        self.on_close_wait = lambda: None

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds

    def log(self, event, **details):
        self.events.append((event, details))

    def apps(self):
        return self.candidates

    def memory(self):
        return self.commit, self.ram

    def total_ram(self):
        return 16

    def audio_active(self):
        return self.audio

    def io_snapshot(self, apps):
        elapsed = int(self.now - 100)
        return {app.pid: {(app.pid, app.created): 300, (app.pid + 100, 1): elapsed * self.received.get(app.pid, 0)}
                for app in apps}

    def tree_protection(self, app, protected):
        return None

    def allow(self, *patterns, protected=(), threshold=away_apps.DEFAULT_IO_BYTES_PER_MINUTE):
        idle_local_ai.json_write(self.state / away_apps.POLICY_FILE, {
            "closable": list(patterns), "protected": list(protected), "read_bytes_per_minute": threshold,
        })

    def restart_info(self, app):
        return away_apps.Restart(app.pid, app.created, app.exe, ["file with spaces", ""], r"C:\work", self.owner)

    def close(self, app, observe, *, timeout, confirm, before_post):
        assert self.now >= 160 and timeout == 20
        if not confirm():
            raise away_apps.CloseNotSent
        records = json.loads((self.state / away_apps.RESTORE_FILE).read_text())
        assert records[-1]["pid"] == app.pid
        assert records[-1]["exe"] == app.exe
        assert records[-1]["args"] == ["file with spaces", ""]
        assert records[-1]["cwd"] == r"C:\work"
        if not before_post():
            raise away_apps.CloseInterrupted(False)
        self.close_attempts.append(app.name)
        if app.pid in self.refuse_close:
            self.sleep(1)
            self.on_close_wait()
            observe()
            self.sleep(timeout - 1)
            observe()
            return False
        self.running_pids.remove(app.pid)
        self.ram += 3
        return True

    def running(self, record):
        return record.pid in self.running_pids

    def restore_hidden(self, record, mark_requested):
        return False

    def launch(self, record):
        if record.pid in self.refuse_launch:
            raise OSError("fake start failure")
        self.launches.append((record.exe, record.args, record.cwd))
        pid = 1000 + len(self.launches)
        self.running_pids.add(pid)
        self.restarted[pid] = self.now
        return pid, record.created + 1

    def relaunch_visible(self, pid, created, descendants):
        elapsed = self.now - self.restarted[pid]
        self.launch_checks.append(elapsed)
        return elapsed >= self.window_delay

    def controller(self, log=None):
        return away_apps.AwayApps(self.state, self, log or self.log, clock=self.clock, wall_clock=self.clock,
                                  sleep=self.sleep)


def app(pid, name, memory=100, *, title="Example", protected=None):
    return away_apps.App(pid, 1, f"C:\\apps\\{name}", memory, (title,), protected)


def test_filters_protected_apps_and_orders_the_remaining_apps(tmp_path):
    names = ["claude.exe", "Codex.exe", "PGGB-RT.exe", "FanControl.exe", "LegionSpace.exe", "Windhawk.exe",
             "Twinkle Tray.exe", "WindowsTerminal.exe", "cmd.exe", "pwsh.exe", "MsMpEng.exe", "custom.exe"]
    protected = [app(pid, name, 500) for pid, name in enumerate(names, 1)]
    desktop = Desktop(tmp_path, [
        app(60, "small.exe", 40), *protected, app(50, "large.exe", 300),
        app(51, "download.exe", 500), app(52, "asterisk.exe", 500, title="*Untitled"),
        app(53, "dot.exe", 500, title="Settings ●"), app(54, "other-user.exe", protected="different user"),
        app(55, "system.exe", protected="Windows system executable"),
    ])
    desktop.received[51] = 200
    manager = desktop.controller()
    default = manager.policy_settings()
    assert "fancontrol*.exe" in default[0]
    assert json.loads(manager.policy.read_text())["read_bytes_per_minute"] > 0
    desktop.allow(*names, "asterisk.exe", "dot.exe", "download.exe", "small.exe", "C:/APPs/larg?.exe",
                  protected=["CUSTOM.EXE"], threshold=10_000)

    assert manager.reclaim(5, 4, lambda: None, desktop.log)

    assert desktop.close_attempts == ["large.exe"]
    for name in names:
        assert ("skipped", {"app": name, "reason": "protected executable"}) in desktop.events
    for name in ("asterisk.exe", "dot.exe"):
        assert ("skipped", {"app": name, "reason": "unsaved window title"}) in desktop.events
    assert ("skipped", {"app": "download.exe", "reason": "recent download or other disk I/O"}) in desktop.events
    assert ("closed", {"app": "large.exe"}) in desktop.events


@pytest.mark.parametrize("legacy_policy", [False, True])
def test_unlisted_apps_are_observed_but_never_closed(tmp_path, legacy_policy):
    desktop = Desktop(tmp_path, [app(1, "browser.exe", 500), app(2, "game.exe", 400),
                                app(3, "codex.exe"), app(4, "transfer.exe")])
    desktop.received[4] = 20_000
    manager = desktop.controller()
    if legacy_policy:
        original = {"protected": ["Custom.exe"], "read_bytes_per_minute": 1024 * 1024,
                    "custom": {"value": [1, True, None]}}
        idle_local_ai.json_write(manager.policy, original)
        manager.policy_settings()
        assert idle_local_ai.json_read(manager.policy) == {**original, "closable_rules": away_apps.CLOSABLE_RULES}
    else:
        manager.policy_settings()
        policy = idle_local_ai.json_read(manager.policy)
        assert policy["closable"] == []
        note = policy["closable_rules"]
        assert note in " ".join(away_apps.__doc__.split())
        assert all(term in note for term in ("browsers", "editors with in-memory drafts", "games", "Unsaved state"))

    assert not manager.reclaim(5, 4, lambda: None, desktop.log)
    assert desktop.close_attempts == []
    assert not manager.journal.exists()
    assert [details for event, details in desktop.events if event == "would_close"] == [
        {"app": "browser.exe", "working_set_bytes": 500, "reason": "not on the closable list"},
        {"app": "game.exe", "working_set_bytes": 400, "reason": "not on the closable list"},
    ]


def test_help_shows_closable_rules(capsys):
    with pytest.raises(SystemExit) as exc:
        idle_local_ai.main(["--help"])
    assert exc.value.code == 0
    assert away_apps.CLOSABLE_RULES in capsys.readouterr().out


@pytest.mark.parametrize("active_at", [100, 130])
def test_audio_prevents_close_at_start_and_during_sampling(tmp_path, active_at):
    desktop = Desktop(tmp_path, [app(1, "player.exe")])
    desktop.allow("player.exe")
    desktop.audio_active = lambda: desktop.now >= active_at
    manager = desktop.controller()

    assert not manager.reclaim(5, 4, lambda: None, desktop.log)

    assert not desktop.close_attempts
    assert not manager.journal.exists()
    assert desktop.events == [("skipped", {"reason": "active audio session"})]


def test_unavailable_audio_status_blocks_closing(tmp_path):
    desktop = Desktop(tmp_path, [app(1, "player.exe")])
    desktop.allow("player.exe")
    desktop.audio = None

    assert not desktop.controller().reclaim(5, 4, lambda: None, desktop.log)
    assert desktop.events == [("skipped", {"reason": "audio session status unavailable"})]
    assert not desktop.close_attempts


def test_download_started_between_sampling_and_close_is_protected(tmp_path, monkeypatch):
    desktop = Desktop(tmp_path, [app(1, "browser.exe")])
    desktop.allow("browser.exe")
    manager = desktop.controller()
    restart_info = desktop.restart_info

    def start_download(candidate):
        desktop.received[candidate.pid] = 100_000
        return restart_info(candidate)

    monkeypatch.setattr(desktop, "restart_info", start_download)
    assert not manager.reclaim(5, 4, lambda: None, desktop.log)
    assert not desktop.close_attempts
    assert manager.read_journal() == []
    assert ("skipped", {"app": "browser.exe", "reason": "recent download or other disk I/O"}) in desktop.events


@pytest.mark.parametrize(("threshold", "bytes_per_second"), [(256 * 1024, 16 * 1024),
                                                            (1024 * 1024, 16 * 1024),
                                                            (256 * 1024, 4 * 1024),
                                                            (128 * 1024, 4 * 1024)])
def test_closable_app_with_io_is_left_running(tmp_path, threshold, bytes_per_second):
    desktop = Desktop(tmp_path, [app(1, "downloader.exe")])
    desktop.allow("downloader.exe", threshold=threshold)
    desktop.received[1] = bytes_per_second
    manager = desktop.controller()

    assert not manager.reclaim(5, 4, lambda: None, desktop.log)
    assert not desktop.close_attempts
    assert ("skipped", {"app": "downloader.exe", "reason": "recent download or other disk I/O"}) in desktop.events


def test_timeout_keeps_app_running_and_uses_measured_ram(tmp_path):
    desktop = Desktop(tmp_path, [app(1, "stays-open.exe", 900), app(2, "exits.exe", 100)])
    desktop.allow("stays-open.exe", "exits.exe")
    desktop.refuse_close.add(1)
    manager = desktop.controller()

    manager.reclaim(5, 4, lambda: None, desktop.log)

    assert desktop.close_attempts == ["stays-open.exe", "exits.exe"]
    assert desktop.running_pids == {1}
    assert ("skipped", {"app": "stays-open.exe", "reason": "still running after WM_CLOSE"}) in desktop.events
    assert not manager.restore("owner returned", owner_away=False)
    assert desktop.launches == [(r"C:\apps\exits.exe", ["file with spaces", ""], r"C:\work")]
    desktop.sleep(120)
    assert not manager.restore("owner returned", owner_away=False)
    assert [record.pid for record in manager.read_journal()] == [1]


def test_close_records_send_time_after_slow_window_checks(tmp_path):
    desktop = Desktop(tmp_path, [app(1, "stays-open.exe")])
    desktop.allow("stays-open.exe")
    desktop.refuse_close.add(1)
    close = desktop.close

    def slow_close(*args, **kwargs):
        desktop.sleep(125)
        return close(*args, **kwargs)

    desktop.close = slow_close
    manager = desktop.controller()
    assert not manager.reclaim(5, 4, lambda: None, desktop.log)
    assert not manager.restore("owner returned", owner_away=False)
    record, = manager.read_journal()
    assert desktop.now - record.requested_wall_at == 20


def test_impossible_ram_requirement_does_not_close_any_apps(tmp_path):
    desktop = Desktop(tmp_path, [app(1, "example.exe"), app(2, "unlisted.exe")])
    desktop.allow("example.exe")
    assert not desktop.controller().reclaim(17, 4, lambda: None, desktop.log)
    assert not desktop.close_attempts
    assert ("would_close", {"app": "unlisted.exe", "working_set_bytes": 100,
                            "reason": "not on the closable list"}) in desktop.events


def test_app_is_left_running_if_recovery_record_cannot_be_written(tmp_path, monkeypatch):
    desktop = Desktop(tmp_path, [app(1, "example.exe")])
    desktop.allow("example.exe")
    manager = desktop.controller()

    def fail_save(_):
        raise OSError("fake write failure")

    monkeypatch.setattr(manager, "save", fail_save)
    with pytest.raises(OSError, match="fake write failure"):
        manager.reclaim(5, 4, lambda: None, desktop.log)
    assert desktop.running_pids == {1}
    assert not desktop.close_attempts


def test_restart_restores_all_apps_and_keeps_failed_starts(tmp_path):
    desktop = Desktop(tmp_path, [app(1, "first.exe"), app(2, "second.exe")])
    desktop.allow("first.exe", "second.exe")
    manager = desktop.controller()
    manager.reclaim(8, 4, lambda: None, desktop.log)
    desktop.refuse_launch.add(1)

    restarted = desktop.controller()
    assert not restarted.restore("startup", owner_away=True)
    assert [(entry.pid, entry.attempts) for entry in restarted.read_journal()] == [(1, 1)]
    assert ("relaunch_failed", {"app": "first.exe", "reason": "could not start process",
                                "attempt": 1}) in desktop.events
    assert ("relaunched", {"app": "second.exe", "reason": "startup"}) in desktop.events

    desktop.refuse_launch.clear()
    desktop.sleep(60)
    assert desktop.controller().restore("startup", owner_away=True)
    assert restarted.read_journal() == []
    assert len(desktop.launches) == 2


def test_restart_keeps_an_in_flight_close_until_it_can_check_the_outcome(tmp_path):
    desktop = Desktop(tmp_path, [app(1, "interrupted.exe")])
    manager = desktop.controller()
    entry = desktop.restart_info(desktop.candidates[0])
    # Journals written before attempt tracking do not have the new fields.
    idle_local_ai.json_write(manager.journal, [{
        "pid": entry.pid, "created": entry.created, "exe": entry.exe, "args": entry.args,
        "cwd": entry.cwd, "owner": entry.owner, "requested_at": desktop.clock(),
    }])

    desktop.sleep(601)
    restarted = desktop.controller()
    assert not restarted.restore("startup", owner_away=True)
    assert [saved.pid for saved in restarted.read_journal()] == [1]
    assert not desktop.launches
    desktop.running_pids.clear()
    assert restarted.restore("startup", owner_away=True)
    assert len(desktop.launches) == 1
    assert desktop.launch_checks == [0]


def test_relaunch_keeps_retrying_with_persisted_backoff_across_restarts(tmp_path):
    desktop = Desktop(tmp_path)
    desktop.refuse_launch.add(1)
    desktop.controller().save([desktop.restart_info(app(1, "failing.exe"))])

    for attempt, delay in enumerate((60, 300, 900, 3600, 3600), 1):
        manager = desktop.controller()
        assert not manager.restore("startup", owner_away=True)
        record, = manager.read_journal()
        assert record.attempts == attempt and record.relaunched is None
        assert record.retry_at == desktop.now + delay
        desktop.sleep(delay - 1)
        assert not desktop.controller().restore("owner returned", owner_away=False)
        assert manager.read_journal() == [record]
        desktop.sleep(1)

    desktop.refuse_launch.clear()
    manager = desktop.controller()
    assert manager.restore("owner returned", owner_away=False)
    assert manager.read_journal() == []
    assert len(desktop.launches) == 1


def test_running_relaunch_without_a_window_is_kept_and_retried(tmp_path):
    desktop = Desktop(tmp_path)
    desktop.window_delay = 61
    manager = desktop.controller()
    manager.save([desktop.restart_info(app(1, "starting.exe"))])

    assert not manager.restore("startup", owner_away=True)
    assert desktop.launch_checks == list(range(61))
    assert desktop.running_pids == {1001}
    assert not any(event == "relaunched" for event, _ in desktop.events)
    assert ("relaunch_failed", {"app": "starting.exe", "reason": "no visible application window within 60 seconds",
                                "attempt": 1}) in desktop.events
    record, = manager.read_journal()
    assert record.relaunched is None and record.retry_at == desktop.now + 60

    desktop.sleep(60)
    desktop.window_delay = 60
    assert desktop.controller().restore("startup", owner_away=True)
    assert manager.read_journal() == []
    assert len(desktop.launches) == 2
    assert desktop.launch_checks[-1] == 60


@pytest.mark.parametrize("attempts", [0, 170])
def test_runner_restart_restores_an_app_after_eight_days(tmp_path, attempts):
    desktop = Desktop(tmp_path)
    manager = desktop.controller()
    record = desktop.restart_info(app(1, "failing.exe"))
    manager.save([replace(record, requested_wall_at=desktop.now, attempts=attempts,
                          retry_at=desktop.now + 3600 if attempts else None)])
    desktop.sleep(8 * 86400)
    assert desktop.controller().restore("startup", owner_away=True)
    assert manager.read_journal() == []
    assert [launch[0] for launch in desktop.launches] == [record.exe]


def test_runner_restart_resumes_a_relaunch_that_is_already_in_progress(tmp_path):
    desktop = Desktop(tmp_path)
    desktop.window_delay = 5
    manager = desktop.controller()
    record = desktop.restart_info(app(1, "starting.exe"))
    pid, created = desktop.launch(record)
    manager.save([replace(record, attempts=1, relaunched=(pid, created, desktop.clock()))])
    desktop.sleep(3)

    assert desktop.controller().restore("startup", owner_away=True)
    assert desktop.launch_checks == [3, 4, 5]
    assert len(desktop.launches) == 1
    assert manager.read_journal() == []


def test_restore_journal_write_failure_does_not_launch_a_duplicate(tmp_path, monkeypatch):
    desktop = Desktop(tmp_path)
    manager = desktop.controller()
    manager.save([desktop.restart_info(app(1, "starting.exe"))])
    save = manager.save

    def unavailable_after_launch(records):
        if desktop.launches:
            raise PermissionError("sharing violation")
        save(records)

    monkeypatch.setattr(manager, "save", unavailable_after_launch)
    assert not manager.restore("startup", owner_away=True)
    assert len(desktop.launches) == 1

    monkeypatch.setattr(manager, "save", save)
    assert manager.restore("startup", owner_away=True)
    assert manager.read_journal() == []
    assert desktop.launch_checks == [0]
    assert len(desktop.launches) == 1


@pytest.fixture
def fake_windows_close(monkeypatch):
    desktop = object.__new__(away_apps.WindowsDesktop)
    desktop.owner = "owner"
    handle = object()
    calls = []

    @contextmanager
    def process(pid, access):
        assert pid == 1
        assert access & ~0x101000 == 0  # Query and synchronize only.
        yield handle

    def window_pid(hwnd, pid):
        pid._obj.value = 1
        return 1

    monkeypatch.setattr(desktop, "process", process)
    monkeypatch.setattr(desktop, "windows", lambda: {
        1: [(10, "Main", "", True), (11, "Owned dialog", "", False), (12, "Main 2", "", True)]})
    monkeypatch.setattr(desktop, "created", lambda _: 1)
    monkeypatch.setattr(desktop, "sid", lambda _: "owner")
    monkeypatch.setattr(desktop, "window_pid", window_pid, raising=False)
    monkeypatch.setattr(desktop, "post", lambda *values: calls.append(values) or True, raising=False)
    monkeypatch.setattr(desktop, "wait", lambda _, delay: 258 if delay == 0 else 0, raising=False)
    monkeypatch.setattr(desktop, "fullscreen", lambda _: False)
    return desktop, calls


def test_windows_close_posts_only_wm_close_to_main_windows(monkeypatch, fake_windows_close):
    desktop, calls = fake_windows_close
    options = dict(timeout=20, confirm=lambda _: True, before_post=lambda: True)
    assert desktop.close(app(1, "editor.exe"), lambda: None, **options)
    assert calls == [(10, 0x0010, 0, 0), (12, 0x0010, 0, 0)]

    monkeypatch.setattr(desktop, "windows", lambda: {1: [(10, "New changes ●", "", True)]})
    with pytest.raises(away_apps.CloseNotSent):
        desktop.close(app(1, "editor.exe"), lambda: None, **options)
    assert len(calls) == 2


def test_windows_close_rechecks_window_owner_after_post_guards(fake_windows_close, monkeypatch):
    windows, posts = fake_windows_close

    def reassign_window():
        def window_pid(hwnd, pid):
            pid._obj.value = 2
            return 1

        monkeypatch.setattr(windows, "window_pid", window_pid)
        return True

    with pytest.raises(away_apps.CloseNotSent):
        windows.close(app(1, "widget.exe"), lambda: None, timeout=20, confirm=lambda _: True,
                      before_post=reassign_window)
    assert posts == []


def test_policy_revocation_during_observation_stops_wm_close(tmp_path, monkeypatch, fake_windows_close):
    windows, posts = fake_windows_close
    desktop = Desktop(tmp_path, [app(1, "widget.exe")])
    desktop.allow("widget.exe")
    desktop.close = windows.close

    def tick(seconds):
        desktop.now += seconds
        if desktop.now == 130:
            desktop.allow()

    monkeypatch.setattr(desktop, "sleep", tick)
    manager = desktop.controller()
    assert not manager.reclaim(5, 4, lambda: None, desktop.log)
    assert desktop.now == 160
    assert posts == []
    assert manager.read_journal() == []
    assert ("skipped", {"app": "widget.exe", "reason": "app approval changed before WM_CLOSE"}) in desktop.events


@pytest.mark.parametrize("after_one_post", [False, True])
def test_audio_start_after_journal_save_stops_further_wm_close(
        tmp_path, monkeypatch, fake_windows_close, after_one_post):
    windows, posts = fake_windows_close
    desktop = Desktop(tmp_path, [app(1, "widget.exe")])
    desktop.allow("widget.exe")
    desktop.close = windows.close
    manager = desktop.controller()
    save, post = manager.save, windows.post

    def save_then_audio(records):
        save(records)
        if records and not after_one_post:
            desktop.audio = True

    def post_then_audio(*message):
        result = post(*message)
        desktop.audio = True
        return result

    monkeypatch.setattr(manager, "save", save_then_audio)
    monkeypatch.setattr(windows, "post", post_then_audio)
    assert not manager.reclaim(5, 4, lambda: None, desktop.log)
    assert posts == ([(10, 0x0010, 0, 0)] if after_one_post else [])
    assert [record.pid for record in manager.read_journal()] == ([1] if after_one_post else [])


def test_tray_window_is_reshown_after_return_and_verified_across_restart(tmp_path, monkeypatch, fake_windows_close):
    windows, posts = fake_windows_close
    desktop = Desktop(tmp_path, [app(1, "tray.exe")])
    desktop.allow("tray.exe")
    desktop.close = windows.close
    desktop.restore_hidden = windows.restore_hidden
    visible = True
    shown = []
    windows.windows = lambda **_: {1: [(10, "Tray app", "TrayClass", visible), (11, "", "Private", False)]}
    windows.visible = lambda hwnd: hwnd == 10 and visible
    windows.window_class = lambda _, name, size: setattr(name, "value", "TrayClass") or len(name.value)
    windows.show = lambda *args: shown.append(args) or True
    monkeypatch.setattr(away_apps.time, "monotonic", desktop.clock)
    windows.wait = lambda _, milliseconds: desktop.sleep(milliseconds / 1000) or 258
    manager = desktop.controller()
    # The window hides while the process stays alive.
    original_post = windows.post

    def hide(*message):
        nonlocal visible
        visible = False
        return original_post(*message)

    windows.post = hide
    assert not manager.reclaim(5, 4, lambda: None, desktop.log)
    assert posts == [(10, 0x0010, 0, 0)]
    desktop.sleep(121)
    assert not manager.restore("startup", owner_away=True)
    assert shown == []
    assert not manager.restore("owner returned", owner_away=False)
    assert shown == [(10, 4)]
    record, = manager.read_journal()
    assert record.show_requested and record.windows == ((10, "TrayClass"),)

    visible = True
    assert desktop.controller().restore("startup", owner_away=False)
    assert manager.read_journal() == []
    assert desktop.running_pids == {1} and desktop.launches == []


@pytest.mark.parametrize("launcher", [
    "steam.exe", "EpicGamesLauncher.exe", "GalaxyClient.exe", "UbisoftConnect.exe",
    "EADesktop.exe", "Battle.net.exe", "XboxPcApp.exe", "GamingServices.exe",
])
def test_detects_game_launchers_in_process_ancestry(launcher):
    processes = {1: (2, "game.exe"), 2: (3, "bootstrap.exe"), 3: (0, launcher),
                 4: (5, "editor.exe"), 5: (4, "other.exe")}
    assert away_apps.WindowsDesktop.has_game_launcher(1, processes)
    assert not away_apps.WindowsDesktop.has_game_launcher(4, processes)


def test_reclaim_protects_a_game_in_a_custom_folder_and_a_fullscreen_app(tmp_path, monkeypatch):
    game, fullscreen, editor = (app(1, "game.exe"), app(2, "presentation.exe"), app(3, "editor.exe"))
    desktop = Desktop(tmp_path, [game, fullscreen, editor])
    desktop.allow("game.exe", "presentation.exe", "editor.exe")
    windows = object.__new__(away_apps.WindowsDesktop)
    windows.owner = desktop.owner
    windows.system = PureWindowsPath(r"C:\Windows")
    windows.windows = lambda: {candidate.pid: [(candidate.pid, "Main", "", True)]
                               for candidate in desktop.candidates}
    windows.process = nullcontext
    windows.sid = lambda _: windows.owner
    windows.created = lambda _: 1
    windows.mem_info = lambda *_: True
    windows.image = lambda pid, _, path, size: setattr(path, "value", desktop.candidates[pid - 1].exe) or True
    windows.iconic = lambda _: False
    windows.zoomed = lambda _: False
    windows.monitor = lambda *_: 1

    def monitor_info(_, pointer):
        # A secondary monitor to the left of the primary.
        pointer._obj.monitor = away_apps.W.RECT(-1920, 0, 0, 1080)
        pointer._obj.work = away_apps.W.RECT(-1920, 0, 0, 1040)
        return True

    def frame(hwnd, attribute, pointer, size):
        assert attribute == 9
        rect = pointer._obj
        rect.left, rect.top, rect.right = -1920, 0, 0
        rect.bottom = 1080 if hwnd == fullscreen.pid else 1040
        return 0

    windows.monitor_info = monitor_info
    windows.cloak = frame
    desktop.apps = windows.apps
    monkeypatch.setattr(local_llm, "process_table", lambda: {
        1: (50, "game.exe"), 50: (51, "bootstrap.exe"), 51: (0, "epicgameslauncher.exe"),
        2: (0, "presentation.exe"), 3: (0, "editor.exe"),
    })

    assert desktop.controller().reclaim(5, 4, lambda: None, desktop.log)
    assert desktop.close_attempts == ["editor.exe"]
    assert ("skipped", {"app": "game.exe", "reason": "game launcher or descendant"}) in desktop.events
    assert ("skipped", {"app": "presentation.exe", "reason": "fullscreen window"}) in desktop.events


@pytest.mark.parametrize(("child_path", "protected"), [
    (r"C:\tools\codex.exe", ()),
    (r"C:\tools\private\helper.exe", ("C:/tools/private/*",)),
])
@pytest.mark.parametrize("appears_during_close", [False, True])
def test_protected_descendant_blocks_close_even_after_initial_sampling(
        tmp_path, monkeypatch, child_path, protected, appears_during_close):
    editor = app(1, "Code.exe")
    desktop = Desktop(tmp_path, [editor])
    desktop.allow("CODE.EXE", protected=protected)
    windows = object.__new__(away_apps.WindowsDesktop)
    paths = {1: editor.exe, 2: r"C:\apps\helper.exe", 3: child_path}
    processes = {pid: (pid - 1, PureWindowsPath(path).name) for pid, path in paths.items()}
    child_present = not appears_during_close
    monkeypatch.setattr(local_llm, "process_table",
                        lambda: processes if child_present else {1: processes[1], 2: processes[2]})
    windows.process = nullcontext
    windows.created = lambda pid: pid
    windows.image = lambda pid, _, path, size: setattr(path, "value", paths[pid]) or True
    desktop.tree_protection = windows.tree_protection
    restart = desktop.restart_info

    def restart_info(candidate):
        nonlocal child_present
        child_present = True
        return restart(candidate)

    monkeypatch.setattr(desktop, "restart_info", restart_info)

    assert not desktop.controller().reclaim(5, 4, lambda: None, desktop.log)
    assert desktop.close_attempts == []
    assert ("skipped", {"app": "Code.exe", "reason": "protected descendant"}) in desktop.events


def test_fullscreen_window_is_checked_again_before_posting(monkeypatch, fake_windows_close):
    desktop, calls = fake_windows_close
    monkeypatch.setattr(desktop, "fullscreen", lambda hwnd: hwnd == 12)
    with pytest.raises(away_apps.CloseNotSent, match="fullscreen window"):
        desktop.close(app(1, "editor.exe"), lambda: None, timeout=20, confirm=lambda _: True,
                      before_post=lambda: True)
    assert calls == []


def test_windows_launch_uses_exact_arguments_and_normal_window(monkeypatch):
    desktop = object.__new__(away_apps.WindowsDesktop)
    monkeypatch.setattr(desktop, "check_local", lambda _: None)
    calls = []
    def popen(argv, **options):
        calls.append((argv, options))
        return SimpleNamespace(pid=10, _handle=15)

    monkeypatch.setattr(away_apps.subprocess, "Popen", popen)
    monkeypatch.setattr(desktop, "created", lambda handle: handle + 5)
    monkeypatch.setattr(away_apps.subprocess, "STARTUPINFO", lambda: SimpleNamespace(dwFlags=0), raising=False)
    monkeypatch.setattr(away_apps.subprocess, "STARTF_USESHOWWINDOW", 1, raising=False)
    record = away_apps.Restart(1, 1, r"C:\app\example.exe", ["path with spaces", ""], r"C:\work", "owner")

    assert desktop.launch(record) == (10, 20)

    (argv, options), = calls
    assert argv == [record.exe, *record.args]
    assert options["cwd"] == record.cwd and options["executable"] == record.exe
    assert options["startupinfo"].dwFlags & 1 and options["startupinfo"].wShowWindow == 1
    assert not options.get("shell") and not options.get("creationflags")


def test_windows_relaunch_accepts_a_visible_child_after_a_launcher_exits(monkeypatch):
    desktop = object.__new__(away_apps.WindowsDesktop)
    desktop.owner = "owner"
    table = {10: (0, "launcher.exe"), 20: (10, "helper.exe"), 30: (0, "unrelated.exe")}
    created = {10: 100, 20: 110, 30: 120}
    windows = {20: [(2, "Hidden helper", "", False)], 30: [(3, "Unrelated", "", True)]}

    def desktop_windows(*, for_restore):
        assert for_restore
        return windows

    monkeypatch.setattr(local_llm, "process_table", lambda: table)
    monkeypatch.setattr(desktop, "process", nullcontext)
    monkeypatch.setattr(desktop, "created", created.__getitem__)
    monkeypatch.setattr(desktop, "sid", lambda _: "owner")
    monkeypatch.setattr(desktop, "windows", desktop_windows)
    descendants = {}

    assert not desktop.relaunch_visible(10, 100, descendants)
    del table[20]
    del table[10]
    table[40] = (20, "app.exe")
    created[40] = 130
    windows[40] = [(4, "App", "", True)]
    assert desktop.relaunch_visible(10, 100, descendants)
    assert not desktop.relaunch_visible(10, 100, {})

    table[40] = (10, "app.exe")
    assert desktop.relaunch_visible(10, 100, {})
    table[10] = (0, "unrelated.exe")
    created[10] = 125
    assert not desktop.relaunch_visible(10, 100, {})


def test_restore_confirms_changed_wpf_window_class_once(tmp_path, monkeypatch):
    desktop = Desktop(tmp_path)
    windows = object.__new__(away_apps.WindowsDesktop)
    windows.owner = desktop.owner
    windows.process = nullcontext
    windows.created = lambda _: 2
    windows.sid = lambda _: windows.owner
    old_class = "HwndWrapper[example.exe;;a6f0d780-89a8-4264-b4f6-a38efcf27185]"
    new_class = "HwndWrapper[example.exe;;8b8312ad-d264-4d7b-a61f-8a63309fe661]"
    windows.windows = lambda *, for_restore: {1001: [(13, "Example", new_class, True)]}
    desktop.relaunch_visible = windows.relaunch_visible
    monkeypatch.setattr(local_llm, "process_table", lambda: {1001: (0, "example.exe")})
    manager = desktop.controller()
    record = desktop.restart_info(app(1, "example.exe"))
    manager.save([replace(record, windows=((12, old_class),))])

    assert manager.restore("startup", owner_away=True)
    assert manager.read_journal() == []

    desktop.sleep(away_apps.RELAUNCH_SECONDS + away_apps.RELAUNCH_RETRY_SECONDS[0])
    assert desktop.controller().restore("startup", owner_away=False)
    assert len(desktop.launches) == 1
    assert desktop.events.count(("relaunched", {"app": "example.exe", "reason": "startup"})) == 1


@pytest.mark.parametrize("window_class", ["#32770", "CustomError"])
def test_error_only_child_does_not_clear_restore_journal(tmp_path, monkeypatch, window_class):
    desktop = Desktop(tmp_path)
    windows = object.__new__(away_apps.WindowsDesktop)
    windows.owner = desktop.owner
    windows.process = nullcontext
    windows.sid = lambda _: windows.owner
    windows.created = lambda pid: 2 if pid in (1001, 1002) else 3
    windows.enum_callback = lambda callback: callback
    visible_class = window_class

    def visit_window(callback, _):
        return callback(10, 0)

    def window_pid(hwnd, pid):
        pid._obj.value = 2001
        return 1

    windows.enum_windows = visit_window
    windows.window_pid = window_pid
    windows.title = lambda _, value, size: setattr(value, "value", "Startup failed")
    windows.window_class = lambda _, value, size: setattr(value, "value", visible_class)
    windows.cloak = lambda *_: 0
    windows.style = lambda *_: 0
    windows.visible = lambda _: True
    windows.window_owner = lambda *_: 0
    desktop.relaunch_visible = windows.relaunch_visible
    monkeypatch.setattr(local_llm, "process_table", lambda: {
        2001: (1000 + len(desktop.launches), "child.exe"),
    })

    manager = desktop.controller()
    record = desktop.restart_info(app(1, "example.exe"))
    # Legacy records lack a window class. The standard dialog is still rejected.
    if window_class != "#32770":
        record = replace(record, windows=((12, "MainClass"),))
    manager.save([record])
    assert not manager.restore("startup", owner_away=True)
    pending, = manager.read_journal()
    assert pending.attempts == 1 and pending.relaunched is None

    visible_class = "MainClass"
    desktop.sleep(60)
    assert desktop.controller().restore("startup", owner_away=False)
    assert manager.read_journal() == []
    assert len(desktop.launches) == 2


class Lease:
    @contextmanager
    def acquire(self, _device, *, on_wait, checkpoint):
        checkpoint()
        yield


@pytest.fixture(autouse=True)
def closing_enabled(monkeypatch):
    # The closing path is tested as it will run once enabled; the shipped default is off.
    monkeypatch.setattr(away_apps, "CLOSING_ENABLED", True)


@pytest.fixture(autouse=True)
def short_absence_threshold(monkeypatch):
    # Most tests use the runner's 300-second idle threshold; the long-absence rule has its own test.
    monkeypatch.setattr(idle_local_ai, "AWAY_APPS_IDLE_SECONDS", 300)


def make_runner(tmp_path, desktop, model, read_input):
    queue = idle_local_ai.Queue(tmp_path)
    idle_local_ai.json_write(queue.path, [])
    queue.add({"id": "draft", "kind": "test-draft", "engine": "llama.cpp", "model": "fake",
               "input": {"prompt": "fake"}, "outputs": ["test.txt"], "check": {"schema": {}}})
    load = pc_state.Load()
    load.video_decode = load.gpu_3d = load.used_vram_gib = 0
    load.total_vram_gib = 16
    presence = idle_local_ai.PresenceMonitor(lambda: False, lambda: load)
    runner = idle_local_ai.Runner(queue, tmp_path / "ledger.jsonl", model=model, read_input=read_input,
                                  lease=Lease(), admit=lambda: None, presence=presence)
    runner.apps = desktop.controller(runner.log)
    return runner


@pytest.mark.parametrize(("reason", "idle", "audio", "need_ram", "calls", "closes"), [
    ("ram", 300, False, 5, 2, 1),
    ("ram", 300, False, 6, 1, 1),
    ("ram", 300, True, 5, 1, 0),
    ("ram", 299, False, 5, 0, 0),
    ("commit", 300, False, 5, 1, 0),
])
def test_retries_only_ram_admission_once_and_reports_deferrals(tmp_path, capsys, reason, idle, audio,
                                                             need_ram, calls, closes):
    desktop = Desktop(tmp_path, [app(1, "browser.exe")])
    desktop.allow("browser.exe")
    desktop.audio = audio
    attempts = []

    def model(work, checkpoint):
        assert not (work / "admission.json").exists()
        attempts.append(None)
        receipt = {"reason": f"refused: {reason}"}
        if reason == "ram":
            receipt.update(need_ram=need_ram, min_commit=4)
        idle_local_ai.json_write(work / "admission.json", receipt)
        return idle_local_ai.DEFERRED

    runner = make_runner(tmp_path, desktop, model, lambda: idle_local_ai.InputReading(1, idle))
    trial, = runner.queue.jobs()
    assert runner.run_job(trial) == ("deferred" if idle == 300 else "active")
    assert len(attempts) == calls and len(desktop.close_attempts) == closes
    assert runner.queue.jobs() == [trial]
    idle_local_ai.report(runner.queue, runner.ledger)
    output = capsys.readouterr().out
    assert output.count(f"admission_deferred refused: {reason}") == calls
    assert ("closed browser.exe" in output) == bool(closes)


def test_report_summarizes_unlisted_apps_on_each_ram_refusal_including_retry(tmp_path, capsys):
    desktop = Desktop(tmp_path, [app(1, "Editor.exe", 100), app(2, "Browser.exe", 600),
                                app(3, "Widget.exe", 300)])
    desktop.allow("Editor.exe")
    attempts = []

    def model(work, checkpoint):
        attempts.append(None)
        if len(attempts) == 2:
            assert desktop.ram == 5
            desktop.candidates = [app(2, "browser.exe", 800)]
        idle_local_ai.json_write(work / "admission.json", {"reason": "RAM", "need_ram": 5, "min_commit": 4})
        return idle_local_ai.DEFERRED

    runner = make_runner(tmp_path, desktop, model, lambda: idle_local_ai.InputReading(1, 300))
    trial, = runner.queue.jobs()
    assert runner.run_job(trial) == "deferred"
    assert len(attempts) == 2
    assert desktop.close_attempts == ["Editor.exe"]
    rows = list(strata_ledger._rows(runner.ledger))
    assert [(row["attempt"], row["app"], row["working_set_bytes"], row["reason"]) for row in rows
            if row["event"] == "would_close"] == [
        (1, "Browser.exe", 600, "not on the closable list"), (1, "Widget.exe", 300, "not on the closable list"),
        (2, "browser.exe", 800, "not on the closable list"),
    ]
    assert [(row["attempt"], row["working_set_bytes"]) for row in rows
            if row["event"] == "would_close_total"] == [(1, 900), (2, 800)]
    idle_local_ai.report(runner.queue, runner.ledger)
    output = capsys.readouterr().out
    assert "would_close_total (attempt 1) 900 bytes total working set" in output
    assert 0 <= output.find("browser.exe: 800 bytes peak, 2 observations") < output.index(
        "widget.exe: 300 bytes peak, 1 observation")


@pytest.mark.parametrize("operation", ["read", "write", "remove", "cleanup"])
def test_admission_receipt_sharing_violation_leaves_trial_queued(tmp_path, monkeypatch, capsys, operation):
    desktop = Desktop(tmp_path, [app(1, "browser.exe")])
    desktop.allow("browser.exe")
    attempts = []

    def refuse(_):
        raise local_llm.PhysicalRamRefused("RAM", 5, 4)

    monkeypatch.setattr(idle_local_ai.devenv_vars, "get", lambda _: "fake-owned-worker")
    monkeypatch.setattr(strata_process_job, "job_members", lambda _: {idle_local_ai.os.getpid()})
    monkeypatch.setattr(local_llm, "_lease_holder_is_ancestor", lambda: True)
    monkeypatch.setattr(idle_local_ai, "require_gpu_allowed", lambda: None)
    monkeypatch.setattr(idle_local_ai, "model_session", refuse)

    def model(work, checkpoint):
        attempts.append(work)
        return idle_local_ai.model_worker(work)

    target, name = {"read": (Path, "read_text"), "write": (idle_local_ai, "json_write"),
                    "remove": (Path, "unlink"), "cleanup": (idle_local_ai.os, "unlink")}[operation]
    original = getattr(target, name)

    def locked_receipt(path, *args, **kwargs):
        if Path(path).name == "admission.json":
            raise PermissionError(13, "sharing violation", str(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(target, name, locked_receipt)
    runner = make_runner(tmp_path, desktop, model, lambda: idle_local_ai.InputReading(1, 300))
    trial, = runner.queue.jobs()

    assert runner.run_job(trial) == "deferred"
    assert len(attempts) == 1
    assert runner.queue.jobs() == [trial]
    assert runner.queue.records() == []
    idle_local_ai.report(runner.queue, runner.ledger)
    output = capsys.readouterr().out
    assert f"could not {'remove' if operation in ('remove', 'cleanup') else 'read'} the admission receipt" in output
    assert ("during cleanup" in output) == (operation == "cleanup")
    assert "FAIL" not in output


def test_deferral_with_unreadable_model_receipt_leaves_trial_queued(tmp_path, monkeypatch):
    desktop = Desktop(tmp_path)

    def model(work, checkpoint):
        idle_local_ai.json_write(work / "admission.json", {"reason": "RAM", "need_ram": 5, "min_commit": 4})
        idle_local_ai.json_write(work / "receipt.json", {"engine": "fake"})
        return idle_local_ai.DEFERRED

    original = Path.read_text

    def locked_receipt(path, *args, **kwargs):
        if path.name == "receipt.json":
            raise PermissionError(13, "sharing violation", str(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", locked_receipt)
    runner = make_runner(tmp_path, desktop, model, lambda: idle_local_ai.InputReading(1, 300))
    trial, = runner.queue.jobs()
    assert runner.run_job(trial) == "deferred"
    assert runner.queue.jobs() == [trial]
    assert runner.queue.records() == []
    assert any(row.get("event") == "admission_deferred" for row in strata_ledger._rows(runner.ledger))


def test_owner_return_during_ram_observation_survives_a_locked_receipt(tmp_path, monkeypatch):
    desktop = Desktop(tmp_path, [app(1, "widget.exe")])
    desktop.allow()

    def model(work, checkpoint):
        idle_local_ai.json_write(work / "admission.json", {"reason": "RAM", "need_ram": 5, "min_commit": 4})
        idle_local_ai.json_write(work / "receipt.json", {"engine": "fake"})
        return idle_local_ai.DEFERRED

    original = Path.read_text

    def locked_receipt(path, *args, **kwargs):
        if path.name == "receipt.json":
            raise PermissionError(13, "sharing violation", str(path))
        return original(path, *args, **kwargs)

    def read_input():
        return idle_local_ai.InputReading(1, 300) if desktop.now < 130 else idle_local_ai.InputReading(2, 0)

    monkeypatch.setattr(Path, "read_text", locked_receipt)
    runner = make_runner(tmp_path, desktop, model, read_input)
    trial, = runner.queue.jobs()

    assert runner.run_job(trial) == "requeued"
    assert runner.queue.jobs() == [trial]
    record, = runner.queue.records()
    assert record["requeued"] and record["reason"] == "owner returned"
    assert desktop.close_attempts == []


@pytest.mark.parametrize(("when", "returned"), [
    ("confirm", idle_local_ai.InputReading(2, 0)),
    ("enumerate", idle_local_ai.InputReading(2, 0)),
    ("enumerate", idle_local_ai.InputReading(1, 1799)),
    ("post", idle_local_ai.InputReading(2, 0)),
])
def test_owner_input_at_post_time_stops_closing_and_restores_apps(
        tmp_path, monkeypatch, fake_windows_close, when, returned):
    monkeypatch.setattr(idle_local_ai, "AWAY_APPS_IDLE_SECONDS", 1800)
    windows, posts = fake_windows_close
    desktop = Desktop(tmp_path, [app(2, "first.exe", 400), app(1, "second.exe", 300)])
    desktop.allow("first.exe", "second.exe")
    reading = idle_local_ai.InputReading(1, 1800)
    enumerate_windows = windows.windows

    def enumerate_with_input():
        nonlocal reading
        if when == "enumerate":
            reading = returned
        return enumerate_windows()

    def post_with_input(*message):
        nonlocal reading
        posts.append(message)
        reading = returned
        return True

    def model(work, checkpoint):
        idle_local_ai.json_write(work / "admission.json", {"reason": "RAM", "need_ram": 8, "min_commit": 4})
        return idle_local_ai.DEFERRED

    fake_close = desktop.close

    def close(candidate, *args, **kwargs):
        nonlocal reading
        if candidate.pid != 1:
            return fake_close(candidate, *args, **kwargs)
        if when == "confirm":
            reading = returned
        return windows.close(candidate, *args, **kwargs)

    desktop.close = close
    monkeypatch.setattr(windows, "windows", enumerate_with_input)
    monkeypatch.setattr(windows, "post", post_with_input)
    runner = make_runner(tmp_path, desktop, model, lambda: reading)
    trial, = runner.queue.jobs()

    assert runner.run_job(trial) == "requeued"
    assert posts == ([(10, 0x0010, 0, 0)] if when == "post" else [])
    assert [record.pid for record in runner.apps.read_journal()] == ([1] if when == "post" else [])
    assert [launch[0] for launch in desktop.launches] == [r"C:\apps\first.exe"]
    assert runner.queue.jobs() == [trial]


@pytest.mark.parametrize("return_during_trial", [True, False])
def test_runner_restores_on_owner_return_and_when_polling_an_empty_queue(tmp_path, return_during_trial):
    desktop = Desktop(tmp_path, [app(1, "browser.exe")])
    desktop.allow("browser.exe")
    reading = idle_local_ai.InputReading(1, 300)
    attempts = []

    def model(work, checkpoint):
        nonlocal reading
        attempts.append(None)
        if len(attempts) == 1:
            idle_local_ai.json_write(work / "admission.json", {"reason": "RAM", "need_ram": 5, "min_commit": 4})
            return idle_local_ai.DEFERRED
        assert desktop.ram == 5
        if return_during_trial:
            reading = idle_local_ai.InputReading(2, 0)
            checkpoint()
        idle_local_ai.json_write(work / "receipt.json", {"engine": "fake", "model": "fake", "tokens": 1})
        return 0

    runner = make_runner(tmp_path, desktop, model, lambda: reading)
    trial, = runner.queue.jobs()
    assert runner.run_job(trial) == ("requeued" if return_during_trial else "FAIL")
    if not return_during_trial:
        assert not runner.queue.jobs() and not desktop.launches
        reading = idle_local_ai.InputReading(2, 0)
        runner.poll_owner()
    assert len(attempts) == 2
    assert desktop.launches == [(r"C:\apps\browser.exe", ["file with spaces", ""], r"C:\work")]
    assert not runner.apps.read_journal()
    assert any(row.get("event") == "relaunched" for row in strata_ledger._rows(runner.ledger))


def test_new_runner_restores_before_doing_any_work(tmp_path):
    desktop = Desktop(tmp_path, [app(1, "app.exe")])
    desktop.allow("app.exe")
    desktop.controller().reclaim(5, 4, lambda: None, desktop.log)
    runner = make_runner(tmp_path, desktop, lambda *_: pytest.fail("unexpected model start"),
                         lambda: idle_local_ai.InputReading(1, 300))

    runner.poll_owner()

    assert len(desktop.launches) == 1
    assert not runner.apps.read_journal()
    assert any(row.get("reason") == "startup" for row in strata_ledger._rows(runner.ledger))


@pytest.mark.parametrize("exits_during_grace", [True, False])
def test_owner_return_interrupts_close_wait_and_tracks_the_running_app(tmp_path, monkeypatch, exits_during_grace):
    desktop = Desktop(tmp_path, [app(1, "first.exe", 400), app(2, "second.exe", 300), app(3, "third.exe")])
    desktop.allow("first.exe", "second.exe", "third.exe")
    desktop.refuse_close.add(2)
    reading = idle_local_ai.InputReading(1, 300)

    def owner_returns():
        nonlocal reading
        reading = idle_local_ai.InputReading(2, 0)

    def model(work, checkpoint):
        idle_local_ai.json_write(work / "admission.json", {"reason": "RAM", "need_ram": 8, "min_commit": 4})
        return idle_local_ai.DEFERRED

    desktop.on_close_wait = owner_returns
    runner = make_runner(tmp_path, desktop, model, lambda: reading)
    monkeypatch.setattr(idle_local_ai.time, "monotonic", desktop.clock)
    trial, = runner.queue.jobs()

    assert runner.run_job(trial) == "requeued"
    assert desktop.now == 161
    assert desktop.close_attempts == ["first.exe", "second.exe"]
    record, = runner.apps.read_journal()
    assert record.pid == 2
    assert [launch[0] for launch in desktop.launches] == [r"C:\apps\first.exe"]

    desktop.sleep(90)
    reading = idle_local_ai.InputReading(3, 0)
    runner.poll_owner()
    assert runner.apps.read_journal() == [record]
    if exits_during_grace:
        desktop.running_pids.remove(2)
        desktop.sleep(29)
        reading = idle_local_ai.InputReading(4, 0)
    else:
        desktop.sleep(30)
    runner.poll_owner()

    launches = [r"C:\apps\first.exe"]
    if exits_during_grace:
        launches.append(r"C:\apps\second.exe")
    assert [launch[0] for launch in desktop.launches] == launches
    assert runner.apps.read_journal() == ([] if exits_during_grace else [record])


def test_runner_polls_late_exit_while_owner_remains_away(tmp_path, monkeypatch):
    desktop = Desktop(tmp_path, [app(1, "slow.exe")])
    desktop.allow("slow.exe")
    desktop.refuse_close.add(1)

    def model(work, checkpoint):
        idle_local_ai.json_write(work / "admission.json", {"reason": "RAM", "need_ram": 5, "min_commit": 4})
        return idle_local_ai.DEFERRED

    runner = make_runner(tmp_path, desktop, model, lambda: idle_local_ai.InputReading(1, 300))
    monkeypatch.setattr(idle_local_ai.time, "monotonic", desktop.clock)
    trial, = runner.queue.jobs()
    assert runner.run_job(trial) == "deferred"

    desktop.sleep(601)
    runner.poll_owner()
    assert [entry.pid for entry in runner.apps.read_journal()] == [1]
    desktop.running_pids.clear()
    desktop.sleep(idle_local_ai.RETRY_SECONDS)
    runner.poll_owner()
    assert desktop.launch_checks == [0]
    assert runner.apps.read_journal() == []


@pytest.mark.parametrize("seconds_since_close", [119, 121, 241])
def test_late_exit_after_return_survives_runner_restart(tmp_path, seconds_since_close):
    desktop = Desktop(tmp_path, [app(1, "slow.exe")])
    controller = desktop.controller()
    controller.save([replace(desktop.restart_info(desktop.candidates[0]), requested_wall_at=desktop.now,
                             return_deadline=desktop.now + 120)])
    desktop.sleep(seconds_since_close)
    runner = make_runner(tmp_path, desktop, lambda *_: pytest.fail("unexpected model start"),
                         lambda: idle_local_ai.InputReading(1, 0))

    assert not runner.restore_apps("owner returned")
    assert [record.pid for record in controller.read_journal()] == [1]
    desktop.sleep(1)
    desktop.running_pids.remove(1)
    assert desktop.controller().restore("startup", owner_away=False)
    assert controller.read_journal() == []
    assert [launch[0] for launch in desktop.launches] == [r"C:\apps\slow.exe"]


@pytest.mark.parametrize(("idle", "setup_available", "late_exit", "expected"), [
    (300, True, False, 2),
    (0, True, False, 2),
    (0, True, True, 0),
    (0, False, False, 2),
])
def test_once_monitors_late_exit_and_reports_pending_restores(
        tmp_path, monkeypatch, capsys, idle, setup_available, late_exit, expected):
    desktop = Desktop(tmp_path, [app(1, "slow.exe")])
    runner = make_runner(tmp_path, desktop, lambda *_: pytest.fail("unexpected model start"),
                         lambda: idle_local_ai.InputReading(1, idle))
    idle_local_ai.json_write(runner.queue.path, [])
    entry = replace(desktop.restart_info(desktop.candidates[0]), requested_wall_at=desktop.clock())
    controller = runner.apps
    controller.save([entry])
    desktop.sleep(601)
    runner.apps = None
    runner.presence = None

    def sleep(seconds):
        desktop.sleep(seconds)
        if late_exit:
            desktop.running_pids.discard(1)

    def open_desktop():
        if not setup_available:
            raise OSError("desktop unavailable")
        return desktop

    monkeypatch.setattr(idle_local_ai.strata_ledger, "LEDGER", runner.ledger)
    monkeypatch.setattr(idle_local_ai, "Runner", lambda *args, **kwargs: runner)
    monkeypatch.setattr(idle_local_ai, "Lock", lambda _: nullcontext())
    monkeypatch.setattr(idle_local_ai.time, "monotonic", desktop.clock)
    monkeypatch.setattr(idle_local_ai.time, "sleep", sleep)
    monkeypatch.setattr(idle_local_ai.pc_state, "sample_load", lambda: {})
    desktop.foreground_fullscreen = lambda: None
    monkeypatch.setattr(away_apps, "WindowsDesktop", open_desktop)
    monkeypatch.setattr(away_apps, "AwayApps", lambda *args: controller)

    assert idle_local_ai.main(["--once"]) == expected
    assert ("app restore entries are still pending" in capsys.readouterr().err) == bool(expected)
    assert [record.pid for record in controller.read_journal()] == ([1] if expected else [])
    assert [launch[0] for launch in desktop.launches] == ([entry.exe] if late_exit else [])
    assert desktop.now == 701 + (1 if late_exit else idle_local_ai.ONCE_RESTORE_SECONDS if setup_available else 0)


def test_llama_admission_distinguishes_ram_from_commit(monkeypatch):
    model = SimpleNamespace(name="fake", ram_gb=6)
    monkeypatch.setattr(local_llm.gpu_run, "MIN_COMMIT_GB", 4)
    monkeypatch.setattr(local_llm.gpu_run, "memory_headroom", lambda: (4, 9.9))
    with pytest.raises(local_llm.PhysicalRamRefused) as refusal:
        local_llm.admit(model)
    assert (refusal.value.need_ram, refusal.value.min_commit) == (10, 4)
    monkeypatch.setattr(local_llm.gpu_run, "memory_headroom", lambda: (3, 9.9))
    with pytest.raises(local_llm.AdmissionRefused) as refusal:
        local_llm.admit(model)
    assert not isinstance(refusal.value, local_llm.PhysicalRamRefused)


@pytest.mark.parametrize(("commit", "installed", "error"), [
    (8, True, local_llm.PhysicalRamRefused),
    (3, True, idle_local_ai.GPUDeferred),
    (8, False, idle_local_ai.GPUDeferred),
])
def test_strata_admission_requires_enough_commit_and_an_installed_model(tmp_path, monkeypatch, commit,
                                                                      installed, error):
    terminal = tmp_path / "terminal" / "current"
    (terminal / "python").mkdir(parents=True)
    (terminal / "python" / "python.exe").touch()
    (terminal / "strata.py").touch()
    model = tmp_path / "model.gguf"
    if installed:
        model.write_bytes(b"fake")
    runtime = SimpleNamespace(active_profile=lambda: "coder", select_variant=lambda _: "default",
                              admission_requirements=lambda _: (9, 4), paths=lambda _: (tmp_path, model),
                              PROFILES={"coder": {"files": [(model.name, "", 4)]}})
    monkeypatch.setitem(sys.modules, "strata_dev", runtime)
    monkeypatch.setitem(sys.modules, "strata_queue", SimpleNamespace())
    monkeypatch.setattr(idle_local_ai.devenv_vars, "set_both", lambda *_: None)
    monkeypatch.setattr(idle_local_ai.gpu_run, "MIN_RAM_GB", 0)
    monkeypatch.setattr(idle_local_ai.gpu_run, "MIN_COMMIT_GB", 4)
    monkeypatch.setattr(idle_local_ai.gpu_run, "memory_headroom", lambda: (commit, 5))

    with pytest.raises(error) as refusal:
        with idle_local_ai.model_session({"engine": "strata", "model": "coder"}):
            pytest.fail("Strata passed admission with too little RAM")
    if error is local_llm.PhysicalRamRefused:
        assert (refusal.value.need_ram, refusal.value.min_commit) == (9, 4)


def test_worker_reports_ram_only_refusal_and_can_retry_same_work(tmp_path, monkeypatch):
    desktop = Desktop(tmp_path)
    runner = make_runner(tmp_path, desktop, None, None)
    trial, = runner.queue.jobs()
    idle_local_ai.json_write(tmp_path / "job.json", trial)
    monkeypatch.setattr(idle_local_ai.devenv_vars, "get", lambda _: "fake-owned-worker")
    monkeypatch.setattr(strata_process_job, "job_members", lambda _: {idle_local_ai.os.getpid()})
    monkeypatch.setattr(local_llm, "_lease_holder_is_ancestor", lambda: True)
    monkeypatch.setattr(idle_local_ai, "require_gpu_allowed", lambda: None)

    def refuse(_):
        raise local_llm.PhysicalRamRefused("fake RAM refusal", 10, 4)

    monkeypatch.setattr(idle_local_ai, "model_session", refuse)
    assert idle_local_ai.model_worker(tmp_path) == idle_local_ai.DEFERRED
    assert idle_local_ai.json_read(tmp_path / "admission.json") == {
        "reason": "fake RAM refusal", "need_ram": 10, "min_commit": 4}

    def pause(_):
        raise idle_local_ai.GPUDeferred("fake quiet mode")

    monkeypatch.setattr(idle_local_ai, "model_session", pause)
    assert idle_local_ai.model_worker(tmp_path) == idle_local_ai.DEFERRED
    assert idle_local_ai.json_read(tmp_path / "admission.json") == {"reason": "fake quiet mode"}


def test_apps_are_closed_only_after_a_long_absence(tmp_path, monkeypatch):
    monkeypatch.setattr(idle_local_ai, "AWAY_APPS_IDLE_SECONDS", 1800)
    desktop = Desktop(tmp_path, [app(1, "browser.exe")])
    desktop.allow("browser.exe")
    desktop.audio = False

    def model(work, checkpoint):
        idle_local_ai.json_write(work / "admission.json", {"reason": "refused: ram", "need_ram": 5, "min_commit": 4})
        return idle_local_ai.DEFERRED

    runner = make_runner(tmp_path, desktop, model, lambda: idle_local_ai.InputReading(1, 900))
    trial, = runner.queue.jobs()
    assert runner.run_job(trial) == "deferred"
    assert desktop.close_attempts == []


def test_closing_is_off_by_default_even_for_listed_apps(tmp_path, monkeypatch):
    monkeypatch.setattr(away_apps, "CLOSING_ENABLED", False)
    state = tmp_path / "state"
    state.mkdir()
    (state / away_apps.POLICY_FILE).write_text(json.dumps({"protected": [], "closable": ["browser.exe"],
                                                      "read_bytes_per_minute": 0}), encoding="utf-8")
    apps = away_apps.AwayApps(state, None, lambda *a, **k: None)
    _, closable, _ = apps.policy_settings()
    assert closable == set()


def test_maximized_window_with_a_title_bar_is_not_fullscreen():
    windows = object.__new__(away_apps.WindowsDesktop)
    windows.iconic = lambda _: False
    windows.monitor = lambda *_: 1

    def monitor_info(_, pointer):
        pointer._obj.monitor = away_apps.W.RECT(0, 0, 1707, 960)
        return True

    def frame(_, attribute, pointer, size):
        # With an auto-hidden taskbar a maximized window covers the whole monitor.
        rect = pointer._obj
        rect.left, rect.top, rect.right, rect.bottom = 0, 0, 1707, 960
        return 0

    windows.monitor_info = monitor_info
    windows.cloak = frame
    windows.zoomed = lambda _: True
    windows.style = lambda _, index: 0x15C70000 if index == away_apps.GWL_STYLE else 0
    assert windows.fullscreen(1) is False
    # A borderless window covering the monitor (video player, game, browser full screen) still counts.
    windows.style = lambda *_: 0x16000000
    assert windows.fullscreen(1) is True
    windows.zoomed = lambda _: False
    windows.style = lambda *_: 0x15C70000
    assert windows.fullscreen(1) is True
