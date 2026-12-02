//! This executable also acts as the worker when launched with Python's -m arguments.
use std::{
    env, fs,
    io::{self, BufRead, Write},
    path::{Path, PathBuf},
    process::{self, Command},
    thread,
    time::{Duration, Instant},
};

use an_core::{
    Catalogue,
    extraction::{ExtractionRunner, Job},
};
use rusqlite::{Connection, params};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn main() {
    match env::args().nth(1).as_deref() {
        Some("-m" | "-B" | "-I") => fake_worker(),
        Some("--scenarios") => scenarios(),
        Some("--cache-scenario") => cache_scenario(&env::args().nth(2).unwrap()),
        _ => {
            assert!(
                Command::new(env::current_exe().unwrap())
                    .arg("--scenarios")
                    .env_remove("AN_WORKER_PYTHON")
                    .env_remove("AN_MODELS_DIR")
                    .status()
                    .unwrap()
                    .success()
            );
            cache_scenarios();
        }
    }
}

fn wav(value: i16) -> Vec<u8> {
    // PCM mono, 8000 Hz, 800 samples. No audio device is opened.
    let mut bytes = b"RIFF".to_vec();
    bytes.extend(1636u32.to_le_bytes());
    bytes.extend(b"WAVEfmt ");
    bytes.extend(16u32.to_le_bytes());
    bytes.extend(1u16.to_le_bytes());
    bytes.extend(1u16.to_le_bytes());
    bytes.extend(8000u32.to_le_bytes());
    bytes.extend(16000u32.to_le_bytes());
    bytes.extend(2u16.to_le_bytes());
    bytes.extend(16u16.to_le_bytes());
    bytes.extend(b"data");
    bytes.extend(1600u32.to_le_bytes());
    for _ in 0..800 {
        bytes.extend(value.to_le_bytes());
    }
    bytes
}

fn emit(message: Value) {
    println!("{message}");
    io::stdout().flush().unwrap();
}

fn fake_worker() {
    let args: Vec<_> = env::args().skip_while(|arg| arg != "-m").collect();
    assert_eq!(args[1..3], ["an_separation", "--models-dir"]);
    assert!(Path::new(&args[3]).is_dir());
    let mut lines = io::stdin().lock().lines();
    let request: Value = serde_json::from_str(&lines.next().unwrap().unwrap()).unwrap();
    assert_eq!(request["op"], "extract");
    assert_eq!(request["v"], 1);
    let id = request["id"].as_str().unwrap();
    let sound = request["sounds"][0].as_str().unwrap();
    if matches!(sound, "numba cache" | "library caches") {
        write_worker_caches(sound);
    }
    emit(json!({"v":1,"type":"progress","id":id,"phase":"separating","provider":"fake"}));
    match sound {
        "cancel me" => {
            let cancel: Value = serde_json::from_str(&lines.next().unwrap().unwrap()).unwrap();
            assert_eq!(cancel, json!({"v":1,"op":"cancel","id":id}));
            emit(json!({"v":1,"type":"result","id":id,"status":"cancelled","items":[]}));
        }
        "crash" => process::exit(17),
        "interrupt" => {
            let _ = lines.next();
        }
        _ => {
            let output = Path::new(request["output_dir"].as_str().unwrap());
            fs::create_dir(output).unwrap();
            fs::write(output.join("result.wav"), wav(2)).unwrap();
            let input = fs::read(request["input"].as_str().unwrap()).unwrap();
            emit(json!({"v":1,"type":"result","id":id,"status":"ok",
                "input_sha256":format!("{:x}",Sha256::digest(input)),
                "items":[{"text":sound,"status":"done","files":["result.wav"]},
                    {"text":"rain","status":"none","files":[]},
                    {"text":"other","status":"held","files":[]}],
                "provenance":{"worker_version":"fake-v1","recipe_id":"fake-recipe","engines_used":{"models":{"fake":{}}}}}));
        }
    }
}

const LIBRARY_CACHES: [(&str, &str); 7] = [
    ("MPLCONFIGDIR", "matplotlib"),
    ("CUDA_CACHE_PATH", "cuda"),
    ("TORCHINDUCTOR_CACHE_DIR", "torchinductor"),
    ("TORCH_EXTENSIONS_DIR", "torch-extensions"),
    ("PYTORCH_KERNEL_CACHE_PATH", "torch-kernels"),
    ("TRITON_CACHE_DIR", "triton"),
    ("LIBROSA_CACHE_DIR", "librosa"),
];

fn write_worker_caches(sound: &str) {
    // Model Numba's in-tree fallback on a write failure or with an inherited in-tree locator.
    let numba = PathBuf::from(env::var_os("NUMBA_CACHE_DIR").unwrap());
    assert!(numba.is_absolute());
    let locator = env::var("NUMBA_CACHE_LOCATOR_CLASSES").unwrap_or_default();
    let result = fs::write(numba.join("compiled.nbi"), b"compiled");
    if locator == "InTreeCacheLocator" || result.is_err() {
        assert_ne!(locator, "UserProvidedCacheLocator");
        fs::write(
            env::current_exe().unwrap().with_file_name("compiled.nbi"),
            b"fallback",
        )
        .unwrap();
    }
    if sound == "library caches" {
        for (variable, _) in LIBRARY_CACHES {
            let path = PathBuf::from(env::var_os(variable).unwrap());
            assert!(path.is_absolute(), "{variable}");
            fs::write(path.join("cache-entry"), variable).unwrap();
        }
    }
}

fn cache_scenarios() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let release = root.join("releases").join("a".repeat(64));
    let runtime = release.join("runtime/worker-111111111111");
    let external_runtime = root.join("external-runtime");
    fs::create_dir_all(&runtime).unwrap();
    fs::create_dir(&external_runtime).unwrap();
    fs::create_dir(release.join("models")).unwrap();
    fs::write(
        release.join("bundle.json"),
        r#"{"worker":{"name":"worker-111111111111"}}"#,
    )
    .unwrap();
    let app = release.join("audio-next.exe");
    let development_app = root.join("audio-next.exe");
    let external_python = external_runtime.join("python.exe");
    let executable = env::current_exe().unwrap();
    for path in [
        &app,
        &runtime.join("python.exe"),
        &development_app,
        &external_python,
    ] {
        if fs::hard_link(&executable, path).is_err() {
            fs::copy(&executable, path).unwrap();
        }
    }
    let mut failed = Vec::new();
    for (case, cwd, state) in [
        ("release", release.as_path(), "."),
        ("runtime", external_runtime.as_path(), "."),
        ("numba", root, "./numba-state"),
        ("overrides", root, "./override-state"),
        #[cfg(windows)]
        ("read-only", root, "./read-only-state"),
    ] {
        let mut command = Command::new(if case == "runtime" {
            &development_app
        } else {
            &app
        });
        command
            .args(["--cache-scenario", case])
            .current_dir(cwd)
            .env("AN_STATE_DIR", state)
            .env_remove("NUMBA_CACHE_LOCATOR_CLASSES");
        if case == "runtime" {
            command
                .env("AN_WORKER_PYTHON", &external_python)
                .env("AN_MODELS_DIR", release.join("models"));
        }
        if case == "numba" {
            command.env("NUMBA_CACHE_LOCATOR_CLASSES", "InTreeCacheLocator");
        }
        if case == "overrides" {
            for (variable, _) in LIBRARY_CACHES {
                command.env(variable, &runtime);
            }
        }
        let success = command.status().unwrap().success();
        let worker = if case == "runtime" {
            &external_runtime
        } else {
            &runtime
        };
        let runtime_cache = ["compiled.nbi", "cache-entry"].map(|name| worker.join(name));
        if runtime_cache.iter().any(|path| path.is_file()) {
            failed.push(case);
            for path in runtime_cache.into_iter().filter(|path| path.is_file()) {
                eprintln!(
                    "{case}: worker wrote {} into its runtime",
                    path.file_name().unwrap().display()
                );
                fs::remove_file(path).unwrap();
            }
        } else if !success {
            failed.push(case);
        }
    }
    assert!(
        failed.is_empty(),
        "Worker cache scenarios failed: {failed:?}"
    );
}

fn cache_scenario(case: &str) {
    let root = PathBuf::from(env::var_os("AN_STATE_DIR").unwrap());
    fs::create_dir_all(&root).unwrap();
    let database = root.join("catalogue.sqlite3");
    let source = root.join("input.wav");
    fs::write(&source, wav(1)).unwrap();
    let mut catalogue = Catalogue::open(&database).unwrap();
    let candidates = catalogue.scan([&source]).unwrap();
    let an_core::Registration::Registered { track_id, .. } =
        catalogue.register(&candidates).unwrap()[0]
    else {
        panic!("input was not registered")
    };
    let cache = root.join("worker-cache");
    #[cfg(windows)]
    if case == "read-only" {
        let numba = cache.join("numba");
        fs::create_dir_all(&numba).unwrap();
        let acl = Command::new("icacls.exe")
            .arg(&numba)
            .args(["/deny", "*S-1-1-0:(WD,AD)"])
            .output()
            .unwrap();
        assert!(acl.status.success(), "{:?}", acl);
        assert!(fs::create_dir_all(&numba).is_ok());
        assert_eq!(
            fs::write(numba.join("probe"), b"test").unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
    }
    let runner = ExtractionRunner::start(&database, &root).unwrap();
    let request = if case == "overrides" {
        "library caches"
    } else {
        "numba cache"
    };
    let id = catalogue
        .submit_extraction(runner.root(), track_id, request)
        .unwrap();
    let job = wait_for(&catalogue, id, |j| {
        matches!(j.state.as_str(), "completed" | "failed")
    });
    match case {
        "release" | "runtime" | "read-only" => {
            if case != "read-only" {
                assert!(!cache.exists(), "cache was created in the {case}");
            }
            let expected = if case == "read-only" {
                "not writable"
            } else {
                "release or worker runtime"
            };
            assert_eq!(job.state, "failed");
            assert!(
                job.reason.as_deref().is_some_and(|s| s.contains(expected)),
                "{:?}",
                job.reason
            );
        }
        _ => {
            assert_eq!(job.state, "completed", "{:?}", job.reason);
            assert_eq!(
                fs::read(cache.join("numba/compiled.nbi")).unwrap(),
                b"compiled"
            );
            assert!(!root.join("extraction-staging/worker-cache").exists());
            if case == "overrides" {
                for (variable, dir) in LIBRARY_CACHES {
                    assert_eq!(
                        fs::read_to_string(cache.join(dir).join("cache-entry")).unwrap(),
                        variable
                    );
                }
            }
        }
    }
}

fn wait_for(catalogue: &Catalogue, id: i64, predicate: impl Fn(&Job) -> bool) -> Job {
    let deadline = Instant::now() + Duration::from_secs(12);
    loop {
        let job = catalogue
            .extraction_jobs()
            .unwrap()
            .into_iter()
            .find(|job| job.id == id)
            .unwrap();
        if predicate(&job) {
            return job;
        }
        assert!(
            Instant::now() < deadline,
            "job {id}: {} {:?}",
            job.state,
            job.reason
        );
        thread::sleep(Duration::from_millis(30));
    }
}

fn scenarios() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let database = root.join("catalogue.sqlite3");
    let mut catalogue = Catalogue::open(&database).unwrap();
    let sql = Connection::open(&database).unwrap();
    let source = root.join("入力.wav");
    fs::write(&source, wav(1)).unwrap();
    let candidates = catalogue.scan([&source]).unwrap();
    let an_core::Registration::Registered { track_id, file_id } =
        catalogue.register(&candidates).unwrap()[0]
    else {
        panic!("input was not registered")
    };

    let (send, events) = std::sync::mpsc::channel();
    let runner = ExtractionRunner::start_with_observer(&database, root, move |name, detail| {
        send.send((name.to_owned(), detail.to_owned())).unwrap();
    })
    .unwrap();
    assert!(ExtractionRunner::start(&database, root).is_err());
    let unconfigured = catalogue
        .submit_extraction(runner.root(), track_id, "missing settings")
        .unwrap();
    let job = wait_for(&catalogue, unconfigured, |j| j.state == "failed");
    assert!(job.reason.unwrap().contains("AN_WORKER_PYTHON"));

    for (key, path) in [
        ("AN_WORKER_PYTHON", env::current_exe().unwrap()),
        ("AN_MODELS_DIR", root.to_path_buf()),
    ] {
        sql.execute(
            "INSERT INTO setting (key, value) VALUES (?1, ?2)",
            params![key, path.to_str().unwrap()],
        )
        .unwrap();
    }
    runner.set_paused(true);
    let id = catalogue
        .submit_extraction(runner.root(), track_id, "ボーカルだけ")
        .unwrap();
    thread::sleep(Duration::from_millis(400));
    assert_eq!(catalogue.extraction_jobs().unwrap()[0].state, "queued");
    runner.set_paused(false);
    let job = wait_for(&catalogue, id, |j| {
        matches!(j.state.as_str(), "completed" | "failed")
    });
    assert_eq!(job.state, "completed", "{:?}", job.reason);
    assert!(job.events.iter().any(|event| event.phase == "separating"));
    assert_eq!(job.events.last().unwrap().phase, "registered");
    assert_eq!(job.method["recipe_id"], "fake-recipe");
    assert_eq!(job.range_start, Some(0));
    assert_eq!(job.range_end, Some(800));
    let target = PathBuf::from(&job.output_dir);
    assert_eq!(fs::read(target.join("result.wav")).unwrap(), wav(2));
    assert_eq!(fs::read(&source).unwrap(), wav(1));
    let results = catalogue.extraction_results(track_id).unwrap();
    assert_eq!(results.len(), 3);
    for result in &results {
        match result.status.as_str() {
            "done" => {
                assert_eq!(result.label, "ボーカルだけ");
                assert_eq!(
                    catalogue
                        .extraction_playback(result.id)
                        .unwrap()
                        .unwrap()
                        .hit
                        .source
                        .path(),
                    target.join("result.wav")
                );
            }
            "none" | "held" => assert!(catalogue.extraction_playback(result.id).unwrap().is_none()),
            _ => panic!("Unexpected result: {}", result.status),
        }
    }
    let row = sql.query_row(
        "SELECT j.location_id, pi.content_id = j.content_id, pi.start_sample, pi.end_sample, p.output_hash
         FROM extraction_result r JOIN extraction_job j ON j.id = r.job_id
         JOIN derived_item d ON d.id = r.derived_id JOIN provenance p ON p.derived_item_id = d.id
         JOIN provenance_input pi ON pi.provenance_id = p.id WHERE j.id = ?1",
        [id], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, bool>(1)?, r.get::<_, i64>(2)?,
            r.get::<_, i64>(3)?, r.get::<_, Vec<u8>>(4)?))).unwrap();
    assert_eq!(
        row,
        (
            file_id,
            true,
            0,
            800,
            blake3::hash(&wav(2)).as_bytes().to_vec()
        )
    );

    let cancel = catalogue
        .submit_extraction(runner.root(), track_id, "cancel me")
        .unwrap();
    wait_for(&catalogue, cancel, |j| {
        j.events.iter().any(|e| e.phase == "separating")
    });
    catalogue.cancel_extraction(cancel).unwrap();
    wait_for(&catalogue, cancel, |j| j.state == "stopped");

    let crash = catalogue
        .submit_extraction(runner.root(), track_id, "crash")
        .unwrap();
    let job = wait_for(&catalogue, crash, |j| j.state == "failed");
    assert!(job.reason.unwrap().contains("closed stdout"));
    assert_eq!(catalogue.extraction_results(track_id).unwrap().len(), 3);

    let interrupted = catalogue
        .submit_extraction(runner.root(), track_id, "interrupt")
        .unwrap();
    wait_for(&catalogue, interrupted, |j| {
        j.events.iter().any(|e| e.phase == "separating")
    });
    runner.set_paused(true);
    let queued = catalogue
        .submit_extraction(runner.root(), track_id, "待機から復元")
        .unwrap();
    drop(runner);

    // Simulate abrupt process exit after rename, before the registration transaction.
    sql.execute(
        "UPDATE extraction_job SET state = 'running' WHERE id = ?1",
        [interrupted],
    )
    .unwrap();
    let orphan = root
        .join("derived")
        .join(format!("extraction-{interrupted}"));
    fs::create_dir(&orphan).unwrap();
    fs::write(orphan.join("unregistered.wav"), wav(3)).unwrap();
    let staging = root.join("extraction-staging/attempt-orphan");
    fs::create_dir(&staging).unwrap();
    drop(sql);
    drop(catalogue);
    let events: Vec<_> = events.try_iter().collect();
    for (name, job) in [
        ("extraction_started", id),
        ("extraction_finished", id),
        ("extraction_failed", crash),
    ] {
        assert!(
            events
                .iter()
                .any(|(event, number)| event == name && *number == Some(job))
        );
    }

    let runner = ExtractionRunner::start(&database, root).unwrap();
    let catalogue = Catalogue::open(&database).unwrap();
    assert!(!orphan.exists());
    assert!(!staging.exists());
    assert!(target.join("result.wav").is_file());
    wait_for(&catalogue, id, |j| j.state == "completed");
    wait_for(&catalogue, cancel, |j| j.state == "stopped");
    wait_for(&catalogue, crash, |j| j.state == "failed");
    wait_for(&catalogue, interrupted, |j| j.state == "resumable");
    wait_for(&catalogue, queued, |j| j.state == "completed");
    drop(runner);
    println!(
        "Extraction scenarios passed: settings, pause, progress, registration, cancellation, crash, restart and reconciliation"
    );
}
