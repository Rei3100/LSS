"""Exercise the release app through its isolated WebView2 session."""

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from fixtures import ALBUM, ALBUM_POSITIONS, ARTIST, SECONDS, TRACKS, build_fixtures


ROOT = Path(__file__).resolve().parents[2]
GRID = '[role="grid"].track-scroll'
SEARCH = '.search input'
EXPECTED = len(TRACKS)
CTRL = 2  # CDP modifier bit
EXTRACTION_REQUEST = "ボーカルだけ"


class Unverified(Exception):
    pass


class Report:
    def __init__(self, exe_sha256=None):
        self.stages = {}
        self.exe_sha256 = exe_sha256
        self.complete = False
        self.bundle_id = None

    @contextmanager
    def stage(self, name, pass_reason):
        entry = self.stages[name] = {"status": "UNVERIFIED", "reason": "Stage interrupted", "details": {}}
        started = time.monotonic()
        try:
            yield entry["details"]
        except Unverified as exc:
            entry.update(status="UNVERIFIED", reason=str(exc))
        except Exception as exc:
            entry.update(status="FAIL", reason=f"{type(exc).__name__}: {exc}")
        else:
            entry.update(status="PASS", reason=pass_reason)
        finally:
            entry["elapsedSeconds"] = round(time.monotonic() - started, 3)

    def exit_code(self):
        return int(any(entry["status"] == "FAIL" for entry in self.stages.values()))

    def write(self, path):
        path.write_text(json.dumps({"exitCode": self.exit_code(), "stages": self.stages,
                                    "exe_sha256": self.exe_sha256, "bundle_id": self.bundle_id,
                                    "complete": self.complete},
                                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def require(condition, reason):
    if not condition:
        raise AssertionError(reason)


def library_count(page):
    return page.eval(f"""(() => {{
        const n = Number(document.querySelector({json.dumps(GRID)})?.getAttribute('aria-rowcount'));
        return n > 0 ? n - 1 : null;
    }})()""")


def import_library(page, music, archive, details):
    from cdp import wait_for

    # The folder holds a byte-identical copy of the ZIP entry. The catalogue keeps one
    # track for that content and records the folder copy as an additional location.
    for scan_id, (path, total, additional) in enumerate(((archive, 1, 0), (music, 4, 1)), 1):
        sources = page.invoke("scan_paths", paths=[str(path)], scanId=scan_id)
        candidates = [candidate for source in sources for candidate in source["candidates"]]
        ids = [candidate["id"] for candidate in candidates if candidate["classification"] == "new"]
        classes = [candidate["classification"] for candidate in candidates]
        reasons = [candidate.get("reason") for candidate in candidates]
        details[path.suffix or "folder"] = {"classifications": classes, "reasons": reasons}
        registration = page.invoke("register_candidates", ids=ids)
        details[path.suffix or "folder"]["registration"] = registration
        require(len(candidates) == total and len(ids) == total,
                f"Unexpected scan classifications for {path.name}: {classes}")
        require(reasons.count("既にある曲の別の場所") == additional,
                f"Expected {additional} additional locations for {path.name}: {reasons}")
    # Direct commands do not bump the mounted React library's revision.
    page.reload()
    wait_for(lambda: library_count(page) == EXPECTED, f"Library did not render {EXPECTED} tracks")
    details["libraryCount"] = library_count(page)
    rows = page.invoke("list_tracks", offset=0, limit=EXPECTED)["rows"]
    require(sorted((row["title"], row["sampleRate"]) for row in rows)
            == sorted((title, rate) for _, title, rate in TRACKS), "Unexpected library titles or sample rates")


def check_ime(page, details):
    from cdp import wait_for

    if library_count(page) != EXPECTED:
        raise Unverified(f"IME requires the {EXPECTED}-track library")
    page.click(SEARCH)
    require(page.eval("document.activeElement.matches('.search input')"), "Search was not focused")
    page.eval("""window.acceptanceComposition = [];
        const input = document.activeElement;
        for (const type of ['compositionstart', 'compositionupdate', 'compositionend']) {
            input.addEventListener(type, event => window.acceptanceComposition.push([type, event.data]));
        }
        true""")
    try:
        page.call("Input.imeSetComposition", text="とうきょう", selectionStart=5, selectionEnd=5)
        wait_for(lambda: page.eval("document.activeElement.value === 'とうきょう'"),
                 "Composing text did not appear")
        details["compositionCounts"] = []
        for _ in range(8):
            details["compositionCounts"].append(library_count(page))
            time.sleep(0.1)
        page.call("Input.insertText", text="東京")
        wait_for(lambda: library_count(page) == 1, "Committed search did not narrow to one track")
        details["events"] = page.eval("window.acceptanceComposition")
        details["committedCount"] = library_count(page)
        details["committedText"] = page.eval("document.activeElement.value")
        details["matchedTitle"] = wait_for(
            lambda: page.eval("document.querySelector('.track-title')?.textContent"), "Search result row")
        require(all(count == EXPECTED for count in details["compositionCounts"]), "List changed during composition")
        require(details["committedText"] == "東京" and details["matchedTitle"] == "東京の夜"
                and ["compositionupdate", "とうきょう"] in details["events"]
                and ["compositionend", "東京"] in details["events"], "Unexpected IME events or result")
    finally:
        # A reload also clears any composition left open after an error.
        page.reload()
        wait_for(lambda: library_count(page) is not None, "Library did not return after search")


def playback_sample(page):
    return page.eval("""(async () => {
        const state = await window.__TAURI_INTERNALS__.invoke('playback_state');
        return {
            trackId: state.track?.id ?? null, title: state.track?.title ?? null,
            playing: state.playing, positionMs: state.positionMs,
            queueRevision: state.queueRevision,
            barMs: document.querySelector('.seek input')?.valueAsNumber ?? null,
            outputRate: state.outputRate, outputLabel: document.querySelector('.output-status')?.textContent,
            underruns: state.underruns, error: state.error, volume: state.volume,
        };
    })()""")


def start_track(page, track_id):
    from cdp import wait_for

    selector = testid(f"library-track-{track_id}")
    wait_for(lambda: page.eval(f"Boolean(document.querySelector({json.dumps(selector)}))"), "Track row missing")
    revision = playback_sample(page)["queueRevision"]
    page.click(selector, count=2)

    def started():
        state = playback_sample(page)
        if state["error"]:
            raise RuntimeError(state["error"])
        if state["playing"] and state["trackId"] == track_id and state["queueRevision"] != revision:
            return state
        return None

    return wait_for(started, f"Track {track_id} did not start playing")


def check_playback(page, rows, details):
    first = rows[0]["id"]
    start_track(page, first)
    started = time.monotonic()
    samples = details["samples"] = []
    while True:
        state = playback_sample(page)
        elapsed = time.monotonic() - started
        samples.append(dict(state, elapsedSeconds=round(elapsed, 3)))
        if elapsed >= 30:
            break
        time.sleep(min(0.5, 30 - elapsed))
    require(all(s["playing"] and not s["error"] and s["volume"] == 0 for s in samples),
            "Playback stopped, reported an error, or was not muted")
    require(all(s["underruns"] == 0 for s in samples), "Playback reported underruns")
    require(any(s["outputRate"] and "kHz" in (s["outputLabel"] or "") for s in samples),
            "Output rate was never shown")
    require(any(s["trackId"] != first for s in samples), "The next track never started")
    last_progress = samples[0]
    for sample in samples[1:]:
        require(sample["barMs"] is not None, "Elapsed time was missing from the playback bar")
        require(sample["elapsedSeconds"] - last_progress["elapsedSeconds"] < 2,
                "Elapsed time in the playback bar stalled for at least two seconds")
        if last_progress["trackId"] != sample["trackId"] or sample["barMs"] > (last_progress["barMs"] or 0):
            last_progress = sample


def check_zip(page, rows, details):
    from cdp import wait_for

    archived = [page.invoke("get_track_details", trackId=row["id"]) for row in rows]
    archived = [row for row in archived if row and row["archiveEntry"]]
    require(len(archived) == 1, "Expected a single ZIP-backed track")
    track = archived[0]
    details["entry"] = track["archiveEntry"]
    first = details["start"] = start_track(page, track["id"])

    def advancing():
        state = playback_sample(page)
        if state["error"]:
            raise RuntimeError(state["error"])
        if (state["trackId"] == track["id"] and state["playing"] and state["barMs"] is not None
                and state["barMs"] >= (first["barMs"] or 0) + 1000):
            return state
        return None

    details["advanced"] = wait_for(advancing, "ZIP track playback bar did not advance")
    require(details["advanced"]["volume"] == 0, "ZIP playback was not muted")


def check_dpi(page, scale, evidence, details):
    from cdp import wait_for

    count = library_count(page)
    # A full window at this scale, for a person to judge the layout.
    page.call("Emulation.setDeviceMetricsOverride", width=1440, height=900,
              deviceScaleFactor=scale, mobile=False)
    wait_for(lambda: page.eval(f"Math.abs(devicePixelRatio - {scale}) < 0.01 && innerHeight === 900"),
             "Full-size viewport did not take effect")
    page.screenshot(evidence / f"window-{scale}.png")
    # A short viewport forces the list to scroll, so the sticky heading and last row can be checked.
    page.call("Emulation.setDeviceMetricsOverride", width=1100, height=250,
              deviceScaleFactor=scale, mobile=False)
    try:
        wait_for(lambda: page.eval(f"Math.abs(devicePixelRatio - {scale}) < 0.01 && innerHeight === 250"),
                 "Emulated viewport did not take effect")
        if not count:
            raise Unverified("DPI check requires a populated library")
        page.eval("document.querySelector('.track-scroll').scrollTop = 0")
        page.eval("(() => { const grid = document.querySelector('.track-scroll'); "
                  "grid.scrollTop = grid.scrollHeight; })()")
        last = f'.track-row[aria-rowindex="{count + 1}"]'
        title = wait_for(lambda: page.eval(f"""(() => {{
            const row = document.querySelector({json.dumps(last)});
            const title = row?.querySelector('.track-title');
            const header = document.querySelector('.table-header [role="columnheader"]:nth-child(2)');
            if (!title || !header) return null;
            const hit = el => {{
                const r = el.getBoundingClientRect();
                return el.contains(document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2));
            }};
            return hit(title) && hit(header) ? title.textContent : null;
        }})()"""), "Sticky heading and last track are not both visible after scrolling")
        details.update(lastTitle=title, deviceScaleFactor=page.eval("devicePixelRatio"),
                       scrollTop=page.eval("document.querySelector('.track-scroll').scrollTop"))
        require(details["scrollTop"] > 0, "The library did not scroll")
    finally:
        try:
            filename = f"dpi-{scale}.png"
            page.screenshot(evidence / filename)
            details["screenshot"] = filename
        finally:
            page.call("Emulation.clearDeviceMetricsOverride")
            page.pointer_scale = None


def testid(name):
    return f'[data-testid="{name}"]'


def attribute(page, selector, name):
    return page.eval(f"document.querySelector({json.dumps(selector)})?.getAttribute({json.dumps(name)})")


def element_text(page, name):
    return page.eval(f"document.querySelector({json.dumps(testid(name))})?.textContent")


def track_ids(page, prefix, scope):
    selector = f'{testid(scope)} [data-testid^="{prefix}"]'
    return page.eval(f"""Array.from(document.querySelectorAll({json.dumps(selector)}),
        row => Number(row.dataset.testid.slice({len(prefix)}))).filter(Number.isInteger)""")


def library_ids(page):
    return track_ids(page, "library-track-", "library-track-grid")


def queue_ids(page):
    return track_ids(page, "now-queue-track-", "now-queue")


def click_enabled(page, name):
    from cdp import wait_for

    selector = testid(name)
    wait_for(lambda: page.eval(f"document.querySelector({json.dumps(selector)})?.disabled === false"),
             f"The {name} control was unavailable")
    page.click(selector)


def album_ids(rows):
    by_title = {row["title"]: row["id"] for row in rows}
    return [by_title[TRACKS[index][1]] for index in sorted(range(len(ALBUM_POSITIONS)),
                                                        key=ALBUM_POSITIONS.__getitem__)]


def open_album(page, expected):
    from cdp import wait_for

    page.click(testid("library-view-album"))
    cards = testid("album-card")

    def album_card():
        return page.eval(f"""(() => {{
            const cards = [...document.querySelectorAll({json.dumps(cards)})];
            if (cards.length !== 2) return null;
            const [left, right] = cards.map(card => card.getBoundingClientRect());
            if (left.top !== right.top || left.right > right.left) return null;
            const index = cards.findIndex(card => card.querySelector('strong').textContent === {json.dumps(ALBUM)});
            return index < 0 ? null : index + 1;
        }})()""")

    index = wait_for(album_card, "The fixture album did not appear in a grid of two album cards")
    page.click(f"{cards}:nth-child({index})")
    wait_for(lambda: library_ids(page) == expected, "Album tracks did not follow disc and track number")


def check_views(page, rows, details):
    from cdp import wait_for

    album = album_ids(rows)
    open_album(page, album)
    details["albumTrackIds"] = album
    state = start_track(page, album[0])
    require(state["volume"] == 0, "Album playback was not muted")
    page.click(testid("nav-now-playing"))
    wait_for(lambda: queue_ids(page) == album[1:],
             "Double-clicking the album list did not queue its remaining tracks")
    details["upcomingFromAlbum"] = album[1:]
    page.click(testid("nav-library"))
    page.click(testid("library-view-artist"))
    artist = wait_for(lambda: element_text(page, "artist-row"), "The artist list did not load")
    require(artist == f"{ARTIST}{len(rows)} 曲", f"Unexpected artist or track count: {artist}")
    page.click(testid("artist-row"))
    expected = sorted(row["id"] for row in rows)
    wait_for(lambda: library_ids(page) == expected, "The artist list did not show the artist's tracks")
    details["artistTrackIds"] = expected
    page.click(testid("library-view-recent"))
    def recent_tracks():
        recent = library_ids(page)
        return recent if sorted(recent) == expected else None

    details["recentTrackIds"] = wait_for(recent_tracks, "Recently imported did not show all registered tracks")


def check_listening(page, rows, details):
    from cdp import wait_for

    album = album_ids(rows)
    skipped, counted = album[:2]
    open_album(page, album)

    def history(track_id):
        return page.invoke("listening_history", trackId=track_id)

    require(start_track(page, skipped)["volume"] == 0, "The skipped track was not muted")
    before = history(skipped)
    counted_before = history(counted)
    threshold = min(SECONDS * 500, 240_000)
    click_enabled(page, "transport-next")
    started = time.monotonic()

    def new_listen(track_id, previous, outcome, was_counted):
        previous_ids = {entry["id"] for entry in previous["recent"]}
        summary = history(track_id)
        entry = next((entry for entry in summary["recent"] if entry["id"] not in previous_ids
                      and entry["outcome"] == outcome and entry["counted"] == was_counted), None)
        return (summary, entry) if entry else None

    skipped_summary, skipped_entry = wait_for(lambda: new_listen(skipped, before, "skipped", False),
                                              "No uncounted record appeared for the skipped track")
    require(skipped_summary["count"] == before["count"] and skipped_entry["listenedMs"] < threshold,
            "The early skip changed the listen count or reached the threshold")
    details["skipped"] = skipped_entry

    def reached_threshold():
        state = playback_sample(page)
        require(not state["error"] and state["volume"] == 0, "Listening playback errored or was not muted")
        return new_listen(counted, counted_before, "playing", True) if state["trackId"] == counted else None

    summary, entry = wait_for(reached_threshold, "The next track never reached the listening threshold",
                              timeout=SECONDS + 5)
    require(entry["listenedMs"] >= threshold and summary["count"] == counted_before["count"] + 1,
            "The qualifying playback did not add exactly one listen")
    details.update(counted=entry, count=summary["count"], lastAtMs=summary["lastAtMs"],
                   elapsedSeconds=round(time.monotonic() - started, 3))
    page.click(testid("nav-now-playing"))
    expected_time = page.eval(f"new Date({summary['lastAtMs']}).toLocaleString('ja-JP')")
    wait_for(lambda: element_text(page, "now-play-count") == str(summary["count"])
             and element_text(page, "now-last-played") == expected_time,
             "Now playing did not show the listen count and last-played time")
    page.click(testid("nav-library"))
    page.click(testid("library-view-frequent"))
    wait_for(lambda: counted in library_ids(page), "The counted track did not appear in frequently played")
    select_track_row(page, counted)
    page.click(testid("listening-history-tab"))
    timestamp = page.eval(f"new Date({entry['startedAtMs']}).toISOString()")
    history_row = testid("listening-history-row") + f':has(time[datetime="{timestamp}"])'
    wait_for(lambda: page.eval(f"document.querySelector({json.dumps(history_row)})?.textContent"
                               ".includes('1 回と数えた')"),
             "The track provenance did not show the counted listening record")


def check_now_playing(page, rows, details):
    from cdp import wait_for

    album = album_ids(rows)
    open_album(page, album)
    state = start_track(page, album[0])
    require(state["volume"] == 0, "Now playing was not muted")
    page.click(testid("nav-now-playing"))
    wait_for(lambda: element_text(page, "now-title") == state["title"] and queue_ids(page) == album[1:],
             "Now playing did not show the current title and ordered queue")
    details.update(title=state["title"], initialQueue=album[1:])
    click_enabled(page, f"queue-earlier-{album[2]}")
    reordered = [album[2], album[1]]
    wait_for(lambda: queue_ids(page) == reordered, "Moving a queued track did not change the queue order")
    details["reorderedQueue"] = reordered
    click_enabled(page, f"queue-remove-{album[2]}")
    remaining = [album[1]]
    wait_for(lambda: queue_ids(page) == remaining, "Removing a queued track did not leave the expected track")
    details["remainingQueue"] = remaining


def select_track_row(page, track_id, modifiers=0):
    from cdp import wait_for

    selector = testid(f"library-track-{track_id}")
    wait_for(lambda: attribute(page, selector, "aria-selected") is not None, f"Track {track_id} missing")
    page.click(selector, modifiers=modifiers)


def check_tags(page, rows, details):
    from cdp import wait_for

    album = "試験のアルバム"
    first, second = rows[:2]
    ids = sorted([first["id"], second["id"]])
    details["trackIds"] = ids
    select_track_row(page, first["id"])
    select_track_row(page, second["id"], modifiers=CTRL)
    for track_id in ids:
        require(attribute(page, testid(f"library-track-{track_id}"), "aria-selected") == "true",
                f"Track {track_id} was not selected")
    page.click(testid("nav-tags"))
    operation = json.dumps(testid("tag-operation-album"))
    value = json.dumps(testid("tag-value-album"))
    original = wait_for(
        lambda: page.eval(f"document.querySelector({value})?.textContent"), "Original album value missing")
    page.eval(f"""(() => {{
        const select = document.querySelector({operation});
        select.value = 'replace';
        select.dispatchEvent(new Event('change', {{bubbles: true}}));
    }})()""")
    page.click(testid("tag-replacement-album-0"))
    page.key("a", "KeyA", 65, modifiers=CTRL)
    page.call("Input.insertText", text=album)
    page.click(testid("tags-preview"))
    diff = page.eval("""Array.from(document.querySelectorAll(
        '[data-testid="tags-differences"] [data-testid^="tag-diff-track-"]'), row => ({
            id: Number(row.dataset.testid.slice('tag-diff-track-'.length)),
            title: row.querySelector('h3')?.textContent,
            after: Array.from(row.querySelectorAll('.tag-after'), cell => cell.textContent),
        }))""")
    details["preview"] = diff
    require(sorted((row["id"], row["title"], row["after"]) for row in diff)
            == sorted((row["id"], row["title"], [album]) for row in (first, second)),
            "The preview did not show the replacement for exactly the selected tracks")
    page.click(testid("tags-confirm"))
    wait_for(lambda: page.eval(f"document.querySelector({value})?.textContent") == f"同じ値{album}",
             "Saved album did not appear in the tag editor")

    def library_albums(expected):
        for row in rows:
            selector = json.dumps(testid(f"library-track-{row['id']}"))
            if page.eval(f"document.querySelector({selector})?.children[3]?.textContent") != (expected(row) or "—"):
                return False
        return True

    page.click(testid("nav-library"))
    wait_for(lambda: library_albums(lambda row: album if row["id"] in ids else row["album"]),
             "Library did not display the saved albums")
    page.click(testid("library-search"))
    page.call("Input.insertText", text="試験の")
    wait_for(lambda: library_count(page) == 2 and page.eval("""Array.from(
        document.querySelectorAll('[data-testid^="library-track-"]'),
        row => Number(row.dataset.testid.slice('library-track-'.length))).filter(Number.isInteger).sort((a, b) => a - b)""") == ids,
        "Album search did not show exactly the two edited tracks")

    # Committing a new search clears the library selection.
    select_track_row(page, first["id"])
    select_track_row(page, second["id"], modifiers=CTRL)
    page.click(testid("nav-tags"))
    page.key("z", "KeyZ", 90, modifiers=CTRL)
    wait_for(lambda: page.eval(f"document.querySelector({value})?.textContent") == original,
             "Ctrl+Z did not restore the tag editor's original album value")
    page.click(testid("nav-library"))
    wait_for(lambda: library_count(page) == 0, "Undone album still matched the search")
    page.click(testid("nav-library"))  # Clicking the active library clears the search.
    wait_for(lambda: library_count(page) == EXPECTED and library_albums(lambda row: row["album"]),
             "Ctrl+Z did not restore the library albums")


def worker_environment(worker_python, models_dir):
    return {name: str(Path(value).resolve()) for name, value in (
        ("AN_WORKER_PYTHON", worker_python), ("AN_MODELS_DIR", models_dir),
    ) if value}


def require_extraction_configuration(worker, executable, deployed_worker, details):
    details["workerMode"] = "deployed" if deployed_worker else "explicit"
    if deployed_worker:
        # Match worker_paths: the executable is directly inside releases/<version>.
        if executable.parent.parent.name != "releases":
            raise Unverified("Deployed worker requires --exe inside releases/<version>")
        return
    if not all(worker.get(name) for name in ("AN_WORKER_PYTHON", "AN_MODELS_DIR")):
        raise Unverified("Extraction requires both --worker-python and --models-dir (or their environment variables)")


def check_extraction(page, track, details, playing_id=None):
    """Extract from ``track`` while ``playing_id`` (default: the same track) plays muted."""
    from cdp import wait_for

    track_id = track["id"]
    playing_id = track_id if playing_id is None else playing_id
    start_track(page, playing_id)
    select_track_row(page, track_id)
    page.click(testid("extract-open"))
    page.click(testid("extract-preset-0"))
    require(page.eval("document.querySelector('[data-testid=extract-request]').value") == EXTRACTION_REQUEST,
            "The vocal preset did not fill the expected request")
    page.click(testid("extract-submit"))
    wait_for(lambda: attribute(page, testid("extract-submitted"), "data-testid"), "Extraction was not submitted")
    job = max(page.invoke("extraction_queue")["jobs"], key=lambda job: job["id"])
    require(job["trackId"] == track_id and job["request"] == EXTRACTION_REQUEST,
            "The submitted job did not match the source track and request")
    job_id = details["jobId"] = job["id"]
    page.click(testid("extract-close"))
    page.click(testid("nav-jobs"))

    job_selector = testid(f"job-row-{job_id}")
    started = time.monotonic()
    samples = details["playbackSamples"] = []

    def finished():
        state = playback_sample(page)
        match = re.search(r"音切れ (\d+) 回", state["outputLabel"] or "")
        bar_underruns = int(match[1]) if match else None
        job_state = attribute(page, job_selector, "data-job-state")
        samples.append({"elapsedSeconds": round(time.monotonic() - started, 3),
                        "barUnderruns": bar_underruns, "jobState": job_state, **state})
        require(state["playing"] and not state["error"] and state["volume"] == 0
                and state["trackId"] == playing_id, "The muted track stopped playing during extraction")
        require(bar_underruns == state["underruns"] == 0, "Playback bar or engine did not report zero underruns")
        if job_state in {"completed", "failed", "stopped", "resumable"}:
            return job_state
        if state["positionMs"] >= (SECONDS - 5) * 1000:
            page.invoke("seek_player", positionMs=0)
        return None

    details["jobState"] = wait_for(finished, f"Extraction job {job_id} did not finish within 10 minutes",
                                   timeout=600, interval=0.5)
    if details["jobState"] != "completed":
        reason = page.eval("document.querySelector('[data-testid=job-reason]')?.textContent")
        raise AssertionError(f"Extraction ended as {details['jobState']}: {reason}")
    page.click(testid("nav-library"))
    select_track_row(page, track_id)
    page.click(testid("derived-tab"))
    results = wait_for(lambda: page.eval("""Array.from(document.querySelectorAll(
        '[data-testid="derived-results"] [data-testid^="derived-result-"]'), row => ({
            id: Number(row.dataset.testid.slice('derived-result-'.length)),
            status: row.dataset.resultStatus,
            text: row.textContent,
        }))"""), "No extraction result appeared in the source track's derived tab")
    details["results"] = results
    for result in results:
        require(result["status"] in {"done", "none", "held", "unsupported"},
                f"Unexpected derived result status: {result}")
    return job_id


def check_tester_report(page, directory, *, attach_image):
    from cdp import wait_for

    dialog_open = "document.querySelector('.report-dialog')?.open"

    def open_report():
        if page.eval(dialog_open):
            return True
        # The shortcut listener may not have registered yet after launch.
        page.key("B", "KeyB", 66, modifiers=10)  # Ctrl + Shift
        return page.eval(dialog_open)

    wait_for(open_report, "The report keyboard shortcut did not open the dialog", interval=0.5)
    page.eval(f"document.querySelector({json.dumps(testid('report-note'))}).focus()")
    page.call("Input.insertText", text="Acceptance report")
    if attach_image:
        page.click(testid("capture-report-image"))
        wait_for(lambda: page.eval(
            "document.querySelector('[data-testid=report-image]')?.naturalWidth > 0"
        ), "The report image could not be previewed")
        require(page.eval("document.querySelector('[data-testid=report-note]').value")
                == "Acceptance report", "The note changed during image capture")
        preview = base64.b64decode(page.eval(
            "document.querySelector('[data-testid=report-image]').src.split(',')[1]"
        ))
    existing = set(directory.iterdir()) if directory.is_dir() else set()
    page.click(testid("save-report"))

    def saved():
        if directory.is_dir():
            return next((path for path in directory.iterdir()
                         if path not in existing and not path.name.startswith(".") and path.is_dir()), None)
        return None

    folder = wait_for(saved, "No report folder in AN_REPORTS_DIR")
    require((folder / "note.txt").read_text(encoding="utf-8") == "Acceptance report",
            "The saved note differs")
    require((folder / "metadata.json").is_file() and (folder / "logs.jsonl").is_file(),
            "The report metadata or log snapshot is missing")
    image = folder / "window.png"
    if attach_image:
        require(preview.startswith(b"\x89PNG\r\n\x1a\n")
                and image.is_file() and image.read_bytes() == preview,
                "The previewed PNG was not saved")
    else:
        require(not image.exists(), "The report attached an image without being asked")
    return folder.name


def fixture_hashes(music, archive):
    paths = [path for path in music.rglob("*") if path.is_file()] + [archive]
    return {str(path.relative_to(archive.parent)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(paths)}


def executable_sha256(executable):
    try:
        with executable.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError:
        return None


def deployed_bundle_identity(executable):
    release = executable.parent
    marker = release / "bundle.json"
    if not marker.exists():
        return None
    sys.path.insert(0, str(ROOT / "gates"))
    try:
        import deploy_gated as gate
    finally:
        sys.path.pop(0)
    bundle = gate.load(gate.file_at(gate.root_path(release), marker.name))
    identity = gate.bundle_id(bundle)
    # Verify with the layout the bundle was frozen with, read from its source commit, not this checkout's file.
    gate.check_layout_blob(bundle, gate.source_layout_blob(ROOT, bundle["source_commit"]))
    layout = gate.layout_at(ROOT, bundle["deploy_layout_blob"])
    if executable.name != layout["executable"] or release.name != identity or release.parent.name != "releases":
        raise ValueError("Acceptance bundle must use the deployed directory layout")
    gate.verify_release(release.parent.parent, identity, layout=layout)
    return identity


def run(executable, evidence, worker_python=None, models_dir=None, real_input=None, *, deployed_worker=False):
    from hidden_desktop import ELEVATED_REFUSAL, HiddenDesktop, elevated

    if elevated():
        raise RuntimeError(ELEVATED_REFUSAL)

    from cdp import connect, free_port, wait_for

    report = Report(executable_sha256(executable))
    if deployed_worker:
        report.bundle_id = deployed_bundle_identity(executable)
    page = process = temporary = music = archive = None
    originals = None
    muted = False
    worker = {} if deployed_worker else worker_environment(worker_python, models_dir)

    def launch(root, *, diagnostic=False):
        nonlocal page, process
        port = free_port()
        environment = dict(os.environ, AN_STATE_DIR=str(root / "state"),
                           AN_REPORTS_DIR=str(root / "reports"),
                           WEBVIEW2_USER_DATA_FOLDER=str(root / "webview"),
                           WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS=(
                               f"--remote-debugging-port={port} --remote-debugging-address=127.0.0.1"))
        if deployed_worker:
            # Windows environment variable names are case-insensitive.
            for name in list(environment):
                if name.upper() in {"AN_WORKER_PYTHON", "AN_MODELS_DIR"}:
                    del environment[name]
        else:
            environment.update(worker)
        process = HiddenDesktop()
        process.launch(executable, environment, arguments=("--diagnostic",) if diagnostic else ())
        page = connect(port, process)
        page.call("Emulation.setFocusEmulationEnabled", enabled=True)

    def mute():
        # Volume is not kept across launches, so every launch is muted before anything plays.
        page.invoke("set_volume", volume=0)
        wait_for(lambda: page.invoke("playback_state")["volume"] == 0, "Volume did not reach zero")

    def close_app():
        nonlocal page, process
        try:
            if page is not None:
                closing_page, page = page, None
                closing_page.close()
        finally:
            if process is not None:
                closing_process, process = process, None
                closing_process.close()

    def connected():
        if page is None:
            raise Unverified("No connection to the packaged WebView2 page")

    def playable():
        connected()
        if not muted:
            raise Unverified("Playback requires a verified zero volume")
        rows = page.invoke("list_tracks", offset=0, limit=EXPECTED)["rows"]
        if len(rows) != EXPECTED or library_count(page) != EXPECTED:
            raise Unverified(f"Playback requires the rendered {EXPECTED}-track library")
        return rows

    try:
        with report.stage("fixtures", "Generated four silent FLACs and a stored ZIP with ffmpeg") as details:
            temporary = tempfile.TemporaryDirectory(prefix="audio-next-acceptance-")
            ffmpeg = shutil.which("ffmpeg")
            require(ffmpeg, "ffmpeg is missing from PATH")
            details["generator"] = "ffmpeg anullsrc"
            music, archive = build_fixtures(Path(temporary.name), ffmpeg)
            originals = fixture_hashes(music, archive)
        with report.stage("startup", "Connected to the packaged app and observed the empty library") as details:
            if temporary is None:
                raise Unverified("No isolated state directory")
            require(executable.is_file(), f"Release executable missing: {executable}")
            root = Path(temporary.name)
            (root / "state").mkdir()
            started = time.monotonic()
            launch(root)
            wait_for(lambda: library_count(page) == 0, "Empty library did not render")
            details["libraryReadySeconds"] = round(time.monotonic() - started, 3)
        with report.stage("build_version", "Displayed the product name and build revision") as details:
            connected()
            build = page.invoke("build_info")
            product = json.loads((ROOT / "product.json").read_text(encoding="utf-8"))
            revision = build["revision"]
            require(build["displayName"] == product["displayName"], "The product name differs")
            require(7 <= len(revision) <= 40 and all(c in "0123456789abcdef" for c in revision),
                    "The packaged version is not a short commit")
            if report.bundle_id is not None:
                marker = json.loads((executable.parent / "bundle.json").read_text(encoding="utf-8"))
                require(marker["source_commit"].startswith(revision),
                        "The packaged revision differs from the frozen source commit")
            elif deployed_worker:
                require(executable.parent.name == revision, "The packaged revision differs from the deployment folder")
            label = f"{build['displayName']} {revision}"
            wait_for(lambda: page.eval("document.querySelector('[data-testid=build-version]')?.textContent") == label,
                     "The build label never displayed the packaged version")
            details["revision"] = revision
        with report.stage("app_logs", "Created a JSONL startup record in isolated state") as details:
            connected()
            log = root / "state" / "logs" / "app-0.jsonl"
            wait_for(log.is_file, "The application log was not created")
            events = [json.loads(line)["event"] for line in log.read_text(encoding="utf-8").splitlines()]
            require("startup" in events, "The application log has no startup record")
            details["startupLogged"] = True
        with report.stage("tester_report", "Saved a local report in the configured reports directory") as details:
            connected()
            require(not page.invoke("build_info")["diagnostic"], "Normal startup enabled diagnostic mode")
            normal = page.eval("""window.__TAURI_INTERNALS__.invoke('open_devtools')
                .then(() => 'opened', error => String(error))""")
            require(normal == "Start the app in diagnostic mode", "Normal startup allowed developer tools")
            details["normalFolder"] = check_tester_report(page, root / "reports", attach_image=False)
            close_app()
            launch(root, diagnostic=True)
            wait_for(lambda: page.invoke("build_info")["diagnostic"], "Diagnostic startup was not enabled")
            details["diagnosticFolder"] = check_tester_report(page, root / "reports", attach_image=True)
        with report.stage("volume", "Set and observed zero volume before playback"):
            connected()
            page.invoke("set_volume", volume=0)
            wait_for(lambda: page.invoke("playback_state")["volume"] == 0
                     and page.eval("document.querySelector('.volume input')?.valueAsNumber === 0"),
                     "Volume did not reach zero")
            muted = True
        with report.stage("import", "The scan and registration commands produced the expected library") as details:
            connected()
            if music is None:
                raise Unverified("Silent fixtures were unavailable")
            import_library(page, music, archive, details)
        with report.stage("drop", "") as details:
            details["sourceRoute"] = (
                "apps/desktop/src/App.tsx: folder/file picker add() and WebView drop both call "
                "queueScan() with paths; queueScan() invokes scan_paths. Registration uses register_candidates."
            )
            raise Unverified("CDP cannot generate a native Explorer drop")
        with report.stage("ime", "CDP composition held the list steady and committed search narrowed it") as details:
            details["inputMethod"] = "CDP の合成イベントで確認します。Microsoft IME 本体は未確認です。"
            connected()
            check_ime(page, details)
        with report.stage("playback", "Playback advanced for 30 seconds, changed tracks and reported zero underruns") as details:
            check_playback(page, playable(), details)
        with report.stage("zip_playback", "The playback bar advanced for a ZIP-backed track") as details:
            check_zip(page, playable(), details)
        for scale in (1.0, 1.5):
            with report.stage(f"dpi_{scale}", "The table heading and last track were visible after scrolling") as details:
                connected()
                check_dpi(page, scale, evidence, details)
        for name, reason, check in (
            ("views", "Album, artist and recent views showed their tracks and the album supplied the queue", check_views),
            ("listening", "A qualifying listen appeared across the library and details, and an early skip stayed uncounted",
             check_listening),
            ("now_playing", "Now playing showed the track and queue, and moving and removing entries updated the order",
             check_now_playing),
        ):
            with report.stage(name, reason) as details:
                rows = playable()
                try:
                    check(page, rows, details)
                finally:
                    page.click(testid("nav-library"))
                    page.click(testid("library-view-all"))
                    wait_for(lambda: library_count(page) == EXPECTED, "All tracks did not return after the view check")
        with report.stage("tags", "Previewed, saved, searched and undid a two-track album edit") as details:
            connected()
            rows = page.invoke("list_tracks", offset=0, limit=EXPECTED)["rows"]
            if len(rows) != EXPECTED or library_count(page) != EXPECTED:
                raise Unverified(f"Tags require the rendered {EXPECTED}-track library")
            try:
                check_tags(page, rows, details)
            except Exception as error:
                # Leave the next stage an unfiltered library even if the tag check failed.
                try:
                    page.reload()
                    wait_for(lambda: library_count(page) == EXPECTED, "Library did not return after the tag check")
                except Exception as recovery_error:
                    raise error from recovery_error
                raise
        with report.stage("extraction", "Observed the vocal extraction, muted playback and the persisted job") as details:
            require_extraction_configuration(worker, executable, deployed_worker, details)
            rows = playable()
            track = next(row for row in rows if row["title"] == TRACKS[0][1])
            job_id = check_extraction(page, track, details)
            close_app()
            launch(root)
            wait_for(lambda: attribute(page, testid("nav-jobs"), "data-testid"), "Jobs navigation missing after restart")
            mute()
            page.click(testid("nav-jobs"))
            selector = testid(f"job-row-{job_id}")
            wait_for(lambda: attribute(page, selector, "data-job-state") == details["jobState"]
                     and page.eval(f"document.querySelector({json.dumps(selector)})?.querySelector('strong')?.textContent")
                     == EXTRACTION_REQUEST, f"Extraction job {job_id} was missing or changed after restart")
            details["persistedAfterRestart"] = True
        with report.stage("real_extraction", "Extracted vocals from a real recording beside muted fixture playback") as details:
            require_extraction_configuration(worker, executable, deployed_worker, details)
            if real_input is None:
                raise Unverified("No real recording was given (--real-input or AN_ACCEPT_REAL_INPUT)")
            connected()
            mute()
            real_input = Path(real_input)
            before = hashlib.sha256(real_input.read_bytes()).hexdigest()
            sources = page.invoke("scan_paths", paths=[str(real_input)], scanId=99)
            ids = [c["id"] for source in sources for c in source["candidates"] if c["classification"] == "new"]
            require(len(ids) == 1, f"Expected one registrable candidate for the real recording: {sources}")
            page.invoke("register_candidates", ids=ids)
            page.reload()
            wait_for(lambda: library_count(page) == EXPECTED + 1, "The real recording did not appear in the library")
            rows = page.invoke("list_tracks", offset=0, limit=EXPECTED + 1)["rows"]
            known = {title for _, title, _ in TRACKS}
            real = next(row for row in rows if row["title"] not in known)
            silent = next(row for row in rows if row["title"] == TRACKS[0][1])
            check_extraction(page, real, details, playing_id=silent["id"])
            require(any(result["status"] == "done" for result in details["results"]),
                    f"The real recording produced no extracted audio: {details['results']}")
            details["originalUnchanged"] = hashlib.sha256(real_input.read_bytes()).hexdigest() == before
            require(details["originalUnchanged"], "The real recording changed")
        report.complete = True
    finally:
        with report.stage("originals", "All silent fixture files retained their initial SHA-256 hashes") as details:
            if originals is None:
                raise Unverified("Initial fixture hashes were unavailable")
            details["before"] = originals
            details["after"] = fixture_hashes(music, archive)
            require(details["after"] == originals, "Fixture files changed")
        with report.stage("cleanup", "Closed the test process tree and removed temporary files"):
            try:
                close_app()
            finally:
                if temporary is not None:
                    def remove():
                        try:
                            temporary.cleanup()
                        except OSError:
                            return False
                        return True

                    wait_for(remove, "Temporary directory remained after process cleanup")
                    require(not Path(temporary.name).exists(), "Temporary directory still exists")
        if report.exe_sha256 is None:
            report.complete = False
        elif executable_sha256(executable) != report.exe_sha256:
            report.complete = False
            with report.stage("exe_identity", ""):
                raise AssertionError("Could not verify the same EXE before and after acceptance")
        if report.bundle_id is not None:
            with report.stage("bundle_identity", "Same release bundle before and after acceptance"):
                require(deployed_bundle_identity(executable) == report.bundle_id,
                        "Could not verify the same release bundle before and after acceptance")
            report.complete &= report.stages["bundle_identity"]["status"] == "PASS"
        report.write(evidence / "result.json")
    return report.exit_code()


def evidence_directory(base):
    base = Path(base).resolve()
    if base.is_relative_to(ROOT) or any((path / ".git").exists() for path in (base, *base.parents)):
        raise ValueError("Evidence directory must be outside the repository")
    base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="audio-next-acceptance-", dir=base))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=ROOT / "target/release/audio-next.exe")
    parser.add_argument("--evidence-dir", default=os.environ.get("AN_EVIDENCE_DIR"))
    parser.add_argument("--worker-python", type=Path, default=os.environ.get("AN_WORKER_PYTHON") or None)
    parser.add_argument("--models-dir", type=Path, default=os.environ.get("AN_MODELS_DIR") or None)
    parser.add_argument("--deployed-worker", action="store_true",
                        default=os.environ.get("AN_ACCEPT_DEPLOYED_WORKER") == "1",
                        help="Discover the worker and models relative to a deployed executable")
    parser.add_argument("--real-input", type=Path, default=os.environ.get("AN_ACCEPT_REAL_INPUT") or None,
                        help="A real recording, opened read-only, for a full GPU extraction in the app")
    args = parser.parse_args(argv)
    if not args.evidence_dir:
        parser.error("Set AN_EVIDENCE_DIR or pass --evidence-dir")
    return parser, args


def main():
    from hidden_desktop import ELEVATED_REFUSAL, elevated

    # Refuse before preparing the CLI's evidence directory.
    if elevated():
        print(ELEVATED_REFUSAL, file=sys.stderr)
        return 2
    parser, args = parse_args()
    try:
        evidence = evidence_directory(args.evidence_dir)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(evidence, flush=True)
    return run(args.exe.resolve(), evidence, args.worker_python, args.models_dir, args.real_input,
               deployed_worker=args.deployed_worker)


if __name__ == "__main__":
    raise SystemExit(main())
