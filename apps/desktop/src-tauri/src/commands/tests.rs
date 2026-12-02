use serde_json::{Value, json};
use tauri::{
    App, Emitter, Listener, Manager, WebviewWindowBuilder,
    ipc::{CallbackFn, InvokeBody},
    test::{INVOKE_KEY, MockRuntime, get_ipc_response, mock_builder, mock_context, noop_assets},
    webview::InvokeRequest,
};
use tempfile::TempDir;

use super::*;
use crate::player::{EnginePlayer, NoopPlayer, PLAYBACK_EVENT};

struct Fixture {
    window: WebviewWindow<MockRuntime>,
    app: App<MockRuntime>,
    temp: TempDir,
}

impl Fixture {
    fn new(player: impl Player) -> Self {
        Self::with_player(|_, _| player)
    }

    fn with_player<P: Player>(make_player: impl FnOnce(&App<MockRuntime>, &Path) -> P) -> Self {
        let temp = tempfile::tempdir().unwrap();
        let app = with_commands(mock_builder())
            .build(mock_context(noop_assets()))
            .unwrap();
        let state_dir = temp.path().join("state");
        let desktop = Desktop::open(&state_dir, make_player(&app, &state_dir)).unwrap();
        app.manage(desktop);
        let window = WebviewWindowBuilder::new(&app, "main", Default::default())
            .build()
            .unwrap();
        Self { window, app, temp }
    }

    fn invoke(&self, command: &str, body: Value) -> Result<Value, Value> {
        get_ipc_response(
            &self.window,
            InvokeRequest {
                cmd: command.into(),
                callback: CallbackFn(0),
                error: CallbackFn(1),
                url: if cfg!(windows) {
                    "http://tauri.localhost"
                } else {
                    "tauri://localhost"
                }
                .parse()
                .unwrap(),
                body: InvokeBody::Json(body),
                headers: Default::default(),
                invoke_key: INVOKE_KEY.to_owned(),
            },
        )
        .map(|body| body.deserialize().unwrap())
    }

    fn call(&self, command: &str, body: Value) -> Value {
        self.invoke(command, body)
            .unwrap_or_else(|error| panic!("{command}: {error}"))
    }

    fn scan(&self, paths: &[&Path]) -> Value {
        self.call("scan_paths", json!({ "paths": paths, "scanId": 7 }))
    }

    fn wav(&self, relative_path: &str, sample: i16) -> PathBuf {
        self.wav_frames(relative_path, sample, 16)
    }

    fn wav_frames(&self, relative_path: &str, sample: i16, frames: u32) -> PathBuf {
        let path = self.temp.path().join(relative_path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut bytes = b"RIFF".to_vec();
        bytes.extend_from_slice(&(36 + frames * 2).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
        bytes.extend_from_slice(&16_000u32.to_le_bytes());
        bytes.extend_from_slice(&32_000u32.to_le_bytes());
        bytes.extend_from_slice(b"\x02\0\x10\0data");
        bytes.extend_from_slice(&(frames * 2).to_le_bytes());
        for _ in 0..frames {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        fs::write(&path, bytes).unwrap();
        path
    }
}

#[test]
fn commands_page_and_search_a_temporary_catalogue() {
    let fixture = Fixture::new(NoopPlayer);
    let initial = fixture.call("list_tracks", json!({ "offset": 0, "limit": 64 }));
    assert_eq!(initial, json!({ "rows": [], "total": 0 }));

    let progress = Arc::new(Mutex::new(Vec::new()));
    let captured = Arc::clone(&progress);
    fixture.app.listen(SCAN_PROGRESS, move |event| {
        captured
            .lock()
            .unwrap()
            .push(serde_json::from_str::<Value>(event.payload()).unwrap());
    });
    for index in 0..132 {
        fixture.wav(&format!("music/砂の曲{index:03}.wav"), index);
    }
    let scanned = fixture.scan(&[&fixture.temp.path().join("music")]);
    let candidates = scanned[0]["candidates"].as_array().unwrap();
    assert_eq!(candidates.len(), 132);
    assert!(
        candidates
            .iter()
            .all(|item| item["classification"] == "new")
    );
    {
        let events = progress.lock().unwrap();
        assert_eq!(events.first().unwrap()["scanId"], 7);
        assert_eq!(events.first().unwrap()["processed"], 0);
        assert_eq!(events.last().unwrap()["processed"], 132);
        assert_eq!(events.last().unwrap()["finished"], true);
    }
    let selected = candidates
        .iter()
        .map(|item| &item["id"])
        .collect::<Vec<_>>();
    assert_eq!(
        fixture.call("register_candidates", json!({ "ids": selected })),
        json!({ "registered": 132, "alreadyPresent": 0, "alreadyPresentIds": [] })
    );
    let page = fixture.call("list_tracks", json!({ "offset": 0, "limit": 1000 }));
    assert_eq!(page["total"], 132);
    assert_eq!(page["rows"].as_array().unwrap().len(), PAGE_LIMIT as usize);
    let tail = fixture.call("list_tracks", json!({ "offset": 128, "limit": 16 }));
    assert_eq!(tail["total"], 132);
    assert_eq!(tail["rows"].as_array().unwrap().len(), 4);

    for query in ["砂", "砂の曲"] {
        let result = fixture.call(
            "search_tracks",
            json!({ "query": query, "offset": 1, "limit": 1 }),
        );
        assert_eq!(result["total"], 132);
        assert_eq!(result["rows"].as_array().unwrap().len(), 1);
        let row = &result["rows"][0];
        assert_eq!(row["title"], "砂の曲001");
        assert!(row.get("path").is_none());
        let details = fixture.call("get_track_details", json!({ "trackId": row["id"] }));
        assert_eq!(details["id"], row["id"]);
        assert_eq!(details["sampleRate"], 16_000);
        assert!(details["path"].as_str().unwrap().ends_with("砂の曲001.wav"));
    }
    assert_eq!(
        fixture.call("get_track_details", json!({ "trackId": -1 })),
        Value::Null
    );
    assert_eq!(
        fixture.call(
            "search_tracks",
            json!({ "query": "砂", "offset": 999, "limit": 1 })
        ),
        json!({ "rows": [], "total": 132 })
    );
}

#[test]
fn source_group_commands_use_the_selected_root_and_registered_locations() {
    let fixture = Fixture::new(NoopPlayer);
    let nested = fixture.wav("music/disc/first.wav", 1);
    let root = fixture.temp.path().join("music");
    let standalone = fixture.scan(&[&nested]);
    fixture.call(
        "register_candidates",
        json!({ "ids": [standalone[0]["candidates"][0]["id"]] }),
    );
    let scanned = fixture.scan(&[&root]);
    let candidate = &scanned[0]["candidates"][0];
    assert_eq!(candidate["classification"], "new");
    assert_eq!(
        fixture.call("register_candidates", json!({ "ids": [candidate["id"]] }))["registered"],
        1
    );

    let groups = fixture.call("list_source_groups", json!({}));
    assert_eq!(groups.as_array().unwrap().len(), 1);
    let group = &groups[0];
    assert_eq!(group["kind"], "folder");
    assert_eq!(group["path"], json!(root));
    let page = fixture.call(
        "source_group_tracks",
        json!({
            "groupId": group["id"], "query": "first", "offset": 0, "limit": 5
        }),
    );
    assert_eq!(page["total"], 1);
    assert_eq!(
        Path::new(page["rows"][0]["sourceLocation"]["path"].as_str().unwrap()),
        nested
    );
    assert_eq!(page["rows"][0]["sourceLocation"]["subFolder"], Value::Null);
    assert_eq!(
        fixture.scan(&[&root])[0]["candidates"][0]["classification"],
        "identical"
    );
}

#[test]
fn commands_classify_candidates_and_register_only_the_selection() {
    let fixture = Fixture::new(NoopPlayer);
    let original = fixture.wav("first/風.wav", 1);
    let initial = fixture.scan(&[&original]);
    fixture.call(
        "register_candidates",
        json!({ "ids": [initial[0]["candidates"][0]["id"]] }),
    );

    let identical = fixture.wav("another/風のコピー.wav", 1);
    let same_name = fixture.wav("another/風.wav", 2);
    let other = fixture.wav("another/雨.wav", 3);
    let unreadable = fixture.temp.path().join("missing.wav");
    let new_copy = fixture.wav("another/雨のコピー.wav", 3);
    let scans = fixture.scan(&[&identical, &same_name, &other, &unreadable, &new_copy]);
    let original_bytes = fs::read(&same_name).unwrap();
    let candidate = |index: usize| &scans[index]["candidates"][0];
    assert_eq!(candidate(0)["classification"], "new");
    assert_eq!(candidate(0)["reason"], "既にある曲の別の場所");
    assert_eq!(candidate(1)["classification"], "same_name");
    assert_eq!(candidate(2)["classification"], "new");
    assert_eq!(candidate(3)["classification"], "unreadable");

    assert!(
        fixture
            .invoke(
                "register_candidates",
                json!({
                    "ids": [candidate(1)["id"], candidate(3)["id"]]
                })
            )
            .is_err()
    );
    assert_eq!(
        fixture.call("list_tracks", json!({ "offset": 0, "limit": 5 }))["total"],
        1
    );
    assert_eq!(
        fixture.call(
            "register_candidates",
            json!({ "ids": [candidate(1)["id"]] })
        ),
        json!({ "registered": 1, "alreadyPresent": 0, "alreadyPresentIds": [] })
    );
    let rows = fixture.call(
        "search_tracks",
        json!({ "query": "風", "offset": 0, "limit": 5 }),
    );
    assert_eq!(rows["total"], 2);
    assert_eq!(fs::read(&same_name).unwrap(), original_bytes);
    assert_eq!(
        fixture.call(
            "register_candidates",
            json!({ "ids": [candidate(2)["id"], candidate(4)["id"]] })
        ),
        json!({ "registered": 2, "alreadyPresent": 0, "alreadyPresentIds": [] })
    );

    // A copy of known content is offered as registrable; registering it adds a location, not a track.
    let tracks_before =
        fixture.call("list_tracks", json!({ "offset": 0, "limit": 10 }))["total"].clone();
    fixture.call(
        "register_candidates",
        json!({ "ids": [candidate(0)["id"]] }),
    );
    assert_eq!(
        fixture.call("list_tracks", json!({ "offset": 0, "limit": 10 }))["total"],
        tracks_before
    );
}

#[derive(Debug, PartialEq, Eq)]
enum Call {
    Play(i64),
    Pause,
    Seek(u64),
    Queue(Vec<i64>),
}

#[derive(Clone, Default)]
struct RecordingPlayer(Arc<Mutex<Vec<Call>>>);

impl Player for RecordingPlayer {
    fn play(&self, track: &TrackDetails) -> Result<(), String> {
        assert!(matches!(&track.hit.source, Source::File(path) if path.is_file()));
        self.0.lock().unwrap().push(Call::Play(track.hit.track_id));
        Ok(())
    }

    fn pause(&self) -> Result<(), String> {
        self.0.lock().unwrap().push(Call::Pause);
        Ok(())
    }

    fn seek(&self, position_ms: u64) -> Result<(), String> {
        self.0.lock().unwrap().push(Call::Seek(position_ms));
        Ok(())
    }

    fn queue(&self, tracks: &[TrackDetails]) -> Result<(), String> {
        self.0.lock().unwrap().push(Call::Queue(
            tracks.iter().map(|track| track.hit.track_id).collect(),
        ));
        Ok(())
    }
}

#[test]
fn playback_commands_forward_to_the_player() {
    let player = RecordingPlayer::default();
    let fixture = Fixture::new(player.clone());
    let first = fixture.wav("first.wav", 1);
    let second = fixture.wav("second.wav", 2);
    let scan = fixture.scan(&[&first, &second]);
    fixture.call(
        "register_candidates",
        json!({ "ids": [
        scan[0]["candidates"][0]["id"], scan[1]["candidates"][0]["id"]
    ] }),
    );
    let tracks = fixture.call("list_tracks", json!({ "offset": 0, "limit": 2 }));
    let first_id = tracks["rows"][0]["id"].as_i64().unwrap();
    let second_id = tracks["rows"][1]["id"].as_i64().unwrap();

    fixture.call("play_track", json!({ "trackId": first_id }));
    fixture.call("seek_player", json!({ "positionMs": 1 }));
    fixture.call("pause_player", json!({}));
    fixture.call("set_queue", json!({ "trackIds": [second_id, first_id] }));
    assert!(
        fixture
            .invoke("play_track", json!({ "trackId": -1 }))
            .is_err()
    );
    assert_eq!(
        *player.0.lock().unwrap(),
        [
            Call::Play(first_id),
            Call::Seek(1),
            Call::Pause,
            Call::Queue(vec![second_id, first_id]),
        ]
    );
}

fn engine_fixture(
    output: impl an_playback::output::AudioOutput,
) -> (
    Fixture,
    Arc<tauri::AppHandle<MockRuntime>>,
    std::sync::mpsc::Receiver<Value>,
) {
    let mut handle = None;
    let fixture = Fixture::with_player(|app, state_dir| {
        let emitter = Arc::new(app.handle().clone());
        let weak = Arc::downgrade(&emitter);
        handle = Some(emitter);
        EnginePlayer::new(
            an_playback::Player::with_output(Default::default(), output),
            Some(state_dir.join("catalogue.sqlite3")),
            move |state| {
                if let Some(app) = weak.upgrade() {
                    app.emit(PLAYBACK_EVENT, state).unwrap();
                }
            },
        )
    });
    let (send, receive) = std::sync::mpsc::channel();
    fixture.app.listen(PLAYBACK_EVENT, move |event| {
        let _ = send.send(serde_json::from_str::<Value>(event.payload()).unwrap());
    });
    (fixture, handle.unwrap(), receive)
}

#[test]
fn saved_region_commands_check_the_track_and_stop_at_the_saved_end() {
    let (fixture, _handle, events) = engine_fixture(an_playback::NullSink::default());
    let source = fixture.wav_frames("source.wav", 1, 16_000);
    let other = fixture.wav_frames("other.wav", 2, 16_000);
    let scanned = fixture.scan(&[&source, &other]);
    fixture.call(
        "register_candidates",
        json!({ "ids": [scanned[0]["candidates"][0]["id"], scanned[1]["candidates"][0]["id"]] }),
    );
    let rows = fixture.call("list_tracks", json!({ "offset": 0, "limit": 2 }));
    let source = &rows["rows"][0]["id"];
    let other = &rows["rows"][1]["id"];
    assert!(
        fixture
            .invoke(
                "save_region",
                json!({ "trackId": source, "startSample": 0, "endSample": 16001 })
            )
            .is_err()
    );
    let region = fixture.call(
        "save_region",
        json!({ "trackId": source, "startSample": 1603, "endSample": 8011 }),
    );
    assert_eq!(region["sampleRate"], 16_000);
    assert_eq!(region["startSample"], 1603);
    assert_eq!(region["endSample"], 8011);
    assert_eq!(
        fixture.call("list_regions", json!({ "trackId": source })),
        json!([region])
    );
    assert_eq!(
        fixture.call("list_regions", json!({ "trackId": other })),
        json!([])
    );
    let region_id = &region["id"];
    assert!(
        fixture
            .invoke(
                "play_region",
                json!({ "trackId": other, "regionId": region_id })
            )
            .is_err()
    );
    fixture.call(
        "play_region",
        json!({ "trackId": source, "regionId": region_id }),
    );
    fixture.call("enqueue_track", json!({ "trackId": other }));
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut started = false;
    loop {
        let state = events
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .unwrap();
        assert!(state["error"].is_null(), "{state}");
        assert_eq!(&state["track"]["id"], source);
        if state["playing"] == true && !started {
            assert_eq!(state["positionMs"], 100);
            started = true;
        }
        if started && state["playing"] == false {
            assert_eq!(state["positionMs"], 500);
            assert_eq!(state["upcoming"], 1);
            assert!(state["outputRate"].is_null());
            break;
        }
    }
}

#[test]
fn playback_view_commands_emit_engine_state_with_null_sink() {
    let (fixture, _handle, receive) = engine_fixture(an_playback::NullSink::default());
    let earlier = fixture.wav_frames("aa earlier.wav", 1, 48_000);
    let first = fixture.wav_frames("aa selected.wav", 2, 48_000);
    let skipped = fixture.wav_frames("other.wav", 3, 48_000);
    let second = fixture.wav_frames("aa later.wav", 4, 48_000);
    let scan = fixture.scan(&[&earlier, &first, &skipped, &second]);
    let ids: Vec<_> = scan
        .as_array()
        .unwrap()
        .iter()
        .map(|source| &source["candidates"][0]["id"])
        .collect();
    fixture.call("register_candidates", json!({ "ids": ids }));

    let rows = fixture.call(
        "search_tracks",
        json!({ "query": "aa", "offset": 0, "limit": 8 }),
    );
    let rows = rows["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 3);
    let first_id = rows[1]["id"].as_i64().unwrap();
    let second_id = rows[2]["id"].as_i64().unwrap();
    let wait = |predicate: &dyn Fn(&Value) -> bool| {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let state = receive
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .unwrap();
            assert!(state["error"].is_null(), "{state}");
            if predicate(&state) {
                break state;
            }
        }
    };
    fixture.call("play_view", json!({ "trackId": first_id, "query": "aa" }));
    let started = wait(&|state| state["playing"] == true && state["track"]["id"] == first_id);
    assert_eq!(started["outputRate"], 16_000);
    assert_eq!(started["track"]["durationMs"], 3000);
    assert_eq!(started["upcoming"], 1);
    let advanced = wait(&|state| state["positionMs"].as_u64().unwrap() >= 100);
    assert_eq!(advanced["track"]["id"], first_id);

    fixture.call("pause_player", json!({}));
    wait(&|state| state["playing"] == false);
    fixture.call("seek_player", json!({ "positionMs": 900 }));
    wait(&|state| state["positionMs"] == 900 && state["playing"] == false);
    fixture.call("set_volume", json!({ "volume": 0.5 }));
    wait(&|state| state["volume"] == 0.5);
    fixture.call("resume_player", json!({}));
    wait(&|state| state["playing"] == true);
    fixture.call("next_track", json!({}));
    wait(&|state| state["track"]["id"] == second_id && state["playing"] == true);
    fixture.call("previous_track", json!({}));
    wait(&|state| state["track"]["id"] == first_id && state["playing"] == true);
    fixture.call("seek_player", json!({ "positionMs": 2800 }));
    wait(&|state| state["track"]["id"] == second_id && state["playing"] == true);
    fixture.call("seek_player", json!({ "positionMs": 2800 }));
    let ended = wait(&|state| state["playing"] == false && state["positionMs"] == 3000);
    assert!(ended["outputRate"].is_null());
}

#[test]
fn recent_view_queue_edits_and_listening_history_work_through_ipc() {
    let (fixture, _handle, receive) = engine_fixture(an_playback::NullSink::default());
    let a = fixture.wav_frames("first.wav", 0, 1601);
    let b = fixture.wav_frames("second.wav", 0, 3200);
    let c = fixture.wav_frames("third.wav", 0, 480_000);
    image::RgbImage::from_pixel(8, 8, image::Rgb([40, 50, 60]))
        .save(fixture.temp.path().join("cover.png"))
        .unwrap();
    let scan = fixture.scan(&[&a, &b, &c]);
    fixture.call("register_candidates", json!({ "ids": [
        scan[0]["candidates"][0]["id"], scan[1]["candidates"][0]["id"], scan[2]["candidates"][0]["id"]
    ] }));
    let view = json!({ "kind": "recent" });
    let page = fixture.call(
        "library_view_page",
        json!({ "view": view, "query": "", "offset": 0, "limit": 3 }),
    );
    assert_eq!(page["total"], 3);
    let rows = page["rows"].as_array().unwrap();
    let upcoming =
        |offset, limit| fixture.call("upcoming_page", json!({ "offset": offset, "limit": limit }));
    let [current, second, last] = [
        rows[0]["id"].clone(),
        rows[1]["id"].clone(),
        rows[2]["id"].clone(),
    ];
    let groups = fixture.call(
        "library_groups",
        json!({ "albums": true, "query": "", "offset": 0, "limit": 1 }),
    );
    let art_id = &groups["rows"][0]["artworkTrackId"];
    let cover = fixture.call("cover_thumbnail", json!({ "trackId": art_id }));
    assert!(
        cover
            .as_str()
            .unwrap()
            .starts_with("data:image/png;base64,")
    );
    let wait = |predicate: &dyn Fn(&Value) -> bool| {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let event = receive
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .unwrap();
            assert!(event["error"].is_null(), "{event}");
            if predicate(&event) {
                break event;
            }
        }
    };
    fixture.call(
        "play_view",
        json!({ "trackId": current, "query": "", "view": view }),
    );
    let started = wait(&|state| state["playing"] == true && state["track"]["id"] == current);
    assert_eq!(started["outputChannels"], 1);
    assert_eq!(started["outputEncoding"], "32-bit float");
    assert_eq!(upcoming(0, 1)[0]["id"], second);
    assert_eq!(upcoming(1, 1)[0]["id"], last);
    fixture.call(
        "move_queued_track",
        json!({ "trackId": last, "earlier": true }),
    );
    wait(&|state| state["queueRevision"].as_u64() > started["queueRevision"].as_u64());
    assert_eq!(upcoming(0, 1)[0]["id"], last);
    fixture.call("remove_queued_track", json!({ "trackId": second }));
    wait(&|state| state["upcoming"] == 1);
    fixture.call("next_track", json!({}));
    wait(&|state| state["track"]["id"] == last && state["playing"] == true);
    let skipped = fixture.call("listening_history", json!({ "trackId": current }));
    assert_eq!(skipped["count"], 0);
    assert_eq!(skipped["recent"][0]["outcome"], "skipped");
    wait(&|state| state["track"]["id"] == last && state["playing"] == false);
    let finished = fixture.call("listening_history", json!({ "trackId": last }));
    assert_eq!(finished["count"], 1);
    assert_eq!(finished["recent"][0]["outcome"], "ended");
}

#[test]
fn output_open_failure_reaches_the_desktop_without_a_device() {
    struct UnavailableOutput;
    impl an_playback::output::AudioOutput for UnavailableOutput {
        fn open(
            &mut self,
            _: an_playback::AudioFormat,
        ) -> Result<Box<dyn an_playback::output::OutputStream>, an_playback::Error> {
            Err(an_playback::Error::Output(
                "test endpoint is unavailable".into(),
            ))
        }
    }

    let (fixture, _handle, receive) = engine_fixture(UnavailableOutput);
    let track = fixture.wav("silent.wav", 0);
    let scan = fixture.scan(&[&track]);
    fixture.call(
        "register_candidates",
        json!({ "ids": [scan[0]["candidates"][0]["id"]] }),
    );
    let rows = fixture.call("list_tracks", json!({ "offset": 0, "limit": 1 }));
    fixture.call(
        "play_view",
        json!({ "trackId": rows["rows"][0]["id"], "query": "" }),
    );
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let state = receive
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .unwrap();
        if !state["error"].is_null() {
            assert_eq!(state["error"], "WASAPI: test endpoint is unavailable");
            assert_eq!(state["playing"], false);
            assert!(state["outputRate"].is_null());
            break;
        }
    }
    let state = fixture.call("playback_state", json!({}));
    assert_eq!(state["error"], "WASAPI: test endpoint is unavailable");
}

#[test]
fn tag_commands_correct_previewed_values_search_and_export_without_writing_original() {
    let fixture = Fixture::new(NoopPlayer);
    let original = fixture.wav("music/original.wav", 0);
    let mut bytes = fs::read(&original).unwrap();
    let text = b"\0Observed title";
    let mut frames = b"TIT2".to_vec();
    frames.extend((text.len() as u32).to_be_bytes());
    frames.extend([0, 0]);
    frames.extend(text);
    frames.extend(b"TCOM");
    frames.extend(7_u32.to_be_bytes());
    frames.extend([0, 0, 0, 0x93, 0xfa, 0x96, 0x7b, 0x8c, 0xea]);
    let mut tag = b"ID3\x03\0\0".to_vec();
    tag.extend([0, 0, 0, frames.len() as u8]);
    tag.extend(frames);
    bytes.extend(b"id3 ");
    bytes.extend((tag.len() as u32).to_le_bytes());
    bytes.extend(&tag);
    if !tag.len().is_multiple_of(2) {
        bytes.push(0);
    }
    let size = (bytes.len() - 8) as u32;
    bytes[4..8].copy_from_slice(&size.to_le_bytes());
    fs::write(&original, &bytes).unwrap();

    let art_path = original.with_file_name("candidate.png");
    image::RgbImage::from_pixel(10, 6, image::Rgb([20, 40, 80]))
        .save(&art_path)
        .unwrap();
    let candidates = fixture.scan(&[&original]);
    fixture.call(
        "register_candidates",
        json!({ "ids": [candidates[0]["candidates"][0]["id"]] }),
    );
    let ids = fixture.call(
        "library_track_ids",
        json!({ "query": "", "offset": 0, "limit": 10 }),
    );
    let id = ids[0].as_i64().unwrap();
    let snapshots = || fixture.call("tag_snapshots", json!({ "ids": [id] }));
    let apply = |before: Value, after: Value| {
        fixture.call(
            "apply_tags",
            json!({
                "changes": [{ "id": id, "field": "title", "before": before, "after": after }]
            }),
        )
    };
    let title = || {
        fixture.call("list_tracks", json!({ "offset": 0, "limit": 10 }))["rows"][0]["title"].clone()
    };
    let found = |query| {
        fixture.call(
            "search_tracks",
            json!({ "query": query, "offset": 0, "limit": 10 }),
        )["total"]
            .clone()
    };

    assert_eq!(
        snapshots()[0]["observed"]["title"],
        json!(["Observed title"])
    );
    assert_eq!(title(), "Observed title");
    assert_eq!(apply(Value::Null, json!(["Corrected name"])), true);
    assert_eq!(
        snapshots()[0]["overrides"]["title"],
        json!(["Corrected name"])
    );
    assert_eq!(title(), "Corrected name");
    assert_eq!(found("Corrected"), 1);
    assert_eq!(found("Co"), 1);
    assert_eq!(found("Observed"), 0);
    assert_eq!(found("Ob"), 0);

    let art = fixture.call("tag_artwork", json!({ "id": id }));
    assert_eq!(art[0]["label"], "candidate.png");
    assert_eq!(art[0]["width"], 10);
    assert_eq!(art[0]["height"], 6);
    assert!(
        art[0]["thumbnail"]
            .as_str()
            .unwrap()
            .starts_with("data:image/png;base64,")
    );
    assert_eq!(
        fs::read_dir(fixture.temp.path().join("state/artwork-preview-v1"))
            .unwrap()
            .count(),
        1
    );
    let desktop = fixture.app.state::<Arc<Desktop>>();
    let catalogue = desktop.catalogue().unwrap();
    let tags = catalogue.tag_snapshots(&[id]).unwrap().pop().unwrap();
    let out = fixture.temp.path().join("export");
    fs::create_dir(&out).unwrap();
    an_tags::check_ffprobe().unwrap();
    let exported = super::tags::export_track(
        &Source::File(original.clone()),
        &tags,
        &out,
        art[0]["id"].as_str(),
    )
    .unwrap();
    let inspection = an_tags::inspect(&exported).unwrap();
    assert_eq!(
        inspection.fields[&an_tags::ItemKey::TrackTitle][0].text(),
        Some("Corrected name")
    );
    assert_eq!(
        inspection.fields[&an_tags::ItemKey::Composer][0].text(),
        Some("日本語")
    );
    assert_eq!(inspection.artwork.len(), 1);
    assert_eq!(
        inspection.artwork[0].picture.data(),
        fs::read(&art_path).unwrap()
    );
    assert!(an_tags::audio_data_equal(&original, &exported).unwrap());
    assert_eq!(fs::read(&original).unwrap(), bytes);

    assert_eq!(apply(json!(["Corrected name"]), json!([])), true);
    assert_eq!(title(), "");
    assert_eq!(found("Corrected"), 0);
    assert_eq!(apply(json!([]), Value::Null), true);
    assert_eq!(title(), "Observed title");
    assert_eq!(found("Observed"), 1);
    assert_eq!(snapshots()[0]["overrides"], json!({}));
    assert_eq!(fixture.call("undo_tags", json!({})), true);
    assert_eq!(title(), "");
    assert_eq!(found("Observed"), 0);
    assert_eq!(fixture.call("undo_tags", json!({})), false);
    assert_eq!(fs::read(&original).unwrap(), bytes);
}

#[test]
fn extraction_commands_expose_a_persistent_queue_without_opening_audio() {
    let fixture = Fixture::new(NoopPlayer);
    let source = fixture.wav("source.wav", 4);
    let scanned = fixture.scan(&[&source]);
    fixture.call(
        "register_candidates",
        json!({ "ids": [scanned[0]["candidates"][0]["id"]] }),
    );
    let tracks = fixture.call("list_tracks", json!({ "offset": 0, "limit": 1 }));
    let track_id = &tracks["rows"][0]["id"];

    fixture.call("set_extraction_paused", json!({ "paused": true }));
    let job_id = fixture.call(
        "submit_extraction",
        json!({ "trackId": track_id, "request": "ベースとギター" }),
    );
    let queue = fixture.call("extraction_queue", json!({}));
    assert_eq!(queue["paused"], true);
    assert_eq!(queue["jobs"][0]["id"], job_id);
    assert_eq!(queue["jobs"][0]["trackId"], *track_id);
    assert_eq!(queue["jobs"][0]["state"], "queued");
    assert_eq!(queue["jobs"][0]["request"], "ベースとギター");

    fixture.call("cancel_extraction", json!({ "id": job_id }));
    let queue = fixture.call("extraction_queue", json!({}));
    assert_eq!(queue["jobs"][0]["state"], "stopped");
    fixture.call("retry_extraction", json!({ "id": job_id }));
    let queue = fixture.call("extraction_queue", json!({}));
    assert_eq!(queue["jobs"][0]["state"], "queued");

    assert_eq!(
        fixture.call("extraction_results", json!({ "trackId": track_id })),
        json!([])
    );
    assert!(
        fixture
            .invoke("play_extraction", json!({ "id": 1 }))
            .is_err()
    );
}
