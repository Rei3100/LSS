use super::{Result, encode_path, params, source_from_row};
use crate::{AudioInfo, Catalogue, Source, audio::probe, catalogue::milliseconds};

use std::{
    env, fs,
    io::{self, BufRead, BufReader, Read, Write},
    path::{Component, Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{Arc, Condvar, Mutex, mpsc},
    thread::{self, JoinHandle},
    time::Duration,
};

use rusqlite::OptionalExtension;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const POLL: Duration = Duration::from_millis(150);

#[derive(Default)]
struct Control {
    paused: bool,
    closing: bool,
}

pub struct ExtractionRunner {
    root: PathBuf,
    control: Arc<(Mutex<Control>, Condvar)>,
    thread: Option<JoinHandle<()>>,
}

impl ExtractionRunner {
    pub fn start(database: &Path, root: &Path) -> Result<Self> {
        Self::start_with_observer(database, root, |_, _| {})
    }

    pub fn start_with_observer(
        database: &Path,
        root: &Path,
        observe: impl Fn(&str, Option<i64>) + Send + 'static,
    ) -> Result<Self> {
        let root = std::path::absolute(root)?;
        let mut catalogue = Catalogue::open(database)?;
        let staging = root.join("extraction-staging");
        let derived = root.join("derived");
        fs::create_dir_all(&staging)?;
        fs::create_dir_all(&derived)?;
        let lock = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(root.join("extraction.lock"))?;
        lock.try_lock()?;
        reconcile(&mut catalogue, &staging, &derived)?;

        let control = Arc::new((Mutex::new(Control::default()), Condvar::new()));
        let shared = control.clone();
        let thread = thread::Builder::new()
            .name("extraction-runner".into())
            .spawn(move || {
                let _lock = lock;
                run_queue(&mut catalogue, &staging, &shared, observe);
            })?;
        Ok(Self {
            root,
            control,
            thread: Some(thread),
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn paused(&self) -> bool {
        self.control.0.lock().unwrap().paused
    }

    pub fn set_paused(&self, paused: bool) {
        self.control.0.lock().unwrap().paused = paused;
        self.wake();
    }

    pub fn wake(&self) {
        self.control.1.notify_one();
    }
}

impl Drop for ExtractionRunner {
    fn drop(&mut self) {
        self.control.0.lock().unwrap().closing = true;
        self.wake();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn reconcile(catalogue: &mut Catalogue, staging: &Path, derived: &Path) -> Result<()> {
    for entry in fs::read_dir(staging)? {
        let entry = entry?;
        if entry.file_type()?.is_dir()
            && entry.file_name().to_string_lossy().starts_with("attempt-")
        {
            remove_orphan(&entry.path());
        }
    }
    for entry in fs::read_dir(derived)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(id) = name
            .to_str()
            .and_then(|s| s.strip_prefix("extraction-"))
            .and_then(|s| s.parse::<i64>().ok())
            .filter(|id| *id > 0)
        else {
            continue;
        };
        if name != format!("extraction-{id}").as_str() || !entry.file_type()?.is_dir() {
            continue;
        }
        let registered = catalogue.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM extraction_job WHERE id = ?1 AND state = 'completed')",
            [id],
            |row| row.get::<_, bool>(0),
        )?;
        if !registered {
            remove_orphan(&entry.path());
        }
    }
    catalogue.conn.execute(
        "UPDATE extraction_job SET state = 'resumable', finished_at = unixepoch(),
         reason = 'The app closed before the job finished'
         WHERE state IN ('running', 'stop_requested')",
        [],
    )?;
    Ok(())
}

fn remove_orphan(path: &Path) {
    if let Err(error) = fs::remove_dir_all(path)
        && error.kind() != io::ErrorKind::NotFound
    {
        eprintln!("Could not remove an unregistered extraction directory: {:?}", error.kind());
    }
}

fn run_queue(
    catalogue: &mut Catalogue,
    staging: &Path,
    shared: &(Mutex<Control>, Condvar),
    observe: impl Fn(&str, Option<i64>),
) {
    loop {
        let control = shared.0.lock().unwrap();
        if control.closing {
            return;
        }
        let id = if control.paused {
            Ok(None)
        } else {
            catalogue.conn.query_row(
                "UPDATE extraction_job SET state = 'running', started_at = unixepoch()
                 WHERE id = (SELECT id FROM extraction_job WHERE state = 'queued' ORDER BY id LIMIT 1)
                 RETURNING id", [], |row| row.get::<_, i64>(0)).optional()
        };
        let Ok(Some(id)) = id else {
            if id.is_err() {
                observe("extraction_error", None);
            }
            drop(shared.1.wait_timeout(control, POLL).unwrap());
            continue;
        };
        drop(control);

        observe("extraction_started", Some(id));
        let outcome = run_job(catalogue, staging, id, &shared.0);
        let status = match &outcome {
            Ok(Finish::Completed) => {
                observe("extraction_finished", Some(id));
                continue;
            }
            Ok(Finish::Stopped) => ("stopped", None),
            Ok(Finish::Interrupted) => (
                "resumable",
                Some("The app closed during extraction".to_owned()),
            ),
            Err(error) => ("failed", Some(error.to_string())),
        };
        if catalogue.conn.execute(
            "UPDATE extraction_job SET state = ?2, reason = ?3, finished_at = unixepoch() WHERE id = ?1",
            params![id, status.0, status.1]).is_err() {
            observe("extraction_error", Some(id));
        }
        if outcome.is_err() {
            observe("extraction_failed", Some(id));
        } else {
            observe(
                "extraction_finished",
                Some(id),
            );
        }
    }
}

enum Finish {
    Completed,
    Stopped,
    Interrupted,
}

struct Input {
    source: Source,
    hash: Vec<u8>,
    request: String,
    destination: PathBuf,
}

/// Check existing directory targets (including junctions) before creating anything under them.
fn prepare_cache_dir(path: &Path, state: &Path, protected: &[PathBuf]) -> Result<()> {
    let resolved = match path.canonicalize() {
        Ok(resolved) => resolved,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            let parent = path.parent().expect("cache has a parent").canonicalize()?;
            parent.join(path.file_name().expect("cache has a name"))
        }
        Err(error) => return Err(error.into()),
    };
    if protected
        .iter()
        .any(|directory| resolved.starts_with(directory))
    {
        return Err(format!(
            "Worker cache cannot be inside the release or worker runtime: {}",
            path.display()
        )
        .into());
    }
    if !resolved.starts_with(state) {
        return Err(format!(
            "Worker cache must stay inside the state directory: {}",
            path.display()
        )
        .into());
    }
    fs::create_dir_all(path).map_err(|error| {
        format!(
            "Could not create the worker cache ({}): {error}",
            path.display()
        )
    })?;
    Ok(())
}

fn worker_runtime(python: &Path, exe: Option<&Path>) -> Option<PathBuf> {
    let search_path = env::var_os("PATH").unwrap_or_default();
    let interpreter = if python
        .parent()
        .is_some_and(|path| !path.as_os_str().is_empty())
    {
        python.to_path_buf()
    } else {
        // Match the executable locations searched by Command for a bare interpreter name.
        let mut locations = Vec::new();
        if cfg!(windows) {
            locations.extend(exe.and_then(Path::parent).map(Path::to_path_buf));
            if let Some(windows) = env::var_os("SystemRoot").map(PathBuf::from) {
                locations.extend([windows.join("System32"), windows]);
            }
        }
        locations.extend(env::split_paths(&search_path));
        locations.into_iter().find_map(|directory| {
            let mut candidate = directory.join(python);
            if cfg!(windows) && candidate.extension().is_none() {
                candidate.set_extension("exe");
            }
            candidate.is_file().then_some(candidate)
        })?
    };
    let directory = std::path::absolute(interpreter)
        .ok()?
        .parent()?
        .to_path_buf();
    // A virtual environment can have its interpreter in Scripts/ or bin/.
    if let Some(parent) = directory
        .parent()
        .filter(|parent| parent.join("pyvenv.cfg").is_file())
    {
        return Some(parent.to_path_buf());
    }
    Some(directory)
}

fn worker_command(
    python: &Path,
    models: Option<&Path>,
    deployed: bool,
    state: &Path,
    exe: Option<&Path>,
) -> Result<Command> {
    let state = std::path::absolute(state)?;
    let resolved_state = state.canonicalize()?;
    let runtime = worker_runtime(python, exe);
    let protected = [installed_release(exe), runtime.as_deref()]
        .into_iter()
        .flatten()
        .map(Path::canonicalize)
        .collect::<io::Result<Vec<_>>>()?;
    let cache = state.join("worker-cache");
    prepare_cache_dir(&cache, &resolved_state, &protected)?;

    let mut command = Command::new(python);
    if deployed {
        command.args(["-I", "-X", "utf8"]);
    }
    command.args(["-B", "-m", "an_separation"]);
    if let Some(models) = models {
        command.arg("--models-dir").arg(models);
    } else {
        command.arg("--probe-only");
    }
    command
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        // A denied Numba cache subdirectory must fail inside Numba as well, with no in-tree fallback.
        .env("NUMBA_CACHE_LOCATOR_CLASSES", "UserProvidedCacheLocator");
    for (variable, directory) in [
        ("NUMBA_CACHE_DIR", "numba"),
        ("MPLCONFIGDIR", "matplotlib"),
        ("CUDA_CACHE_PATH", "cuda"),
        ("TORCHINDUCTOR_CACHE_DIR", "torchinductor"),
        ("TORCH_EXTENSIONS_DIR", "torch-extensions"),
        ("PYTORCH_KERNEL_CACHE_PATH", "torch-kernels"),
        ("TRITON_CACHE_DIR", "triton"),
        ("LIBROSA_CACHE_DIR", "librosa"),
    ] {
        // Librosa's optional joblib cache stays opt-in.
        if variable == "LIBROSA_CACHE_DIR" && env::var_os(variable).is_none() {
            continue;
        }
        let path = cache.join(directory);
        prepare_cache_dir(&path, &resolved_state, &protected)?;
        // An existing directory can allow traversal but deny creating files or subdirectories.
        let probe = || -> io::Result<()> {
            tempfile::NamedTempFile::new_in(&path)?.close()?;
            tempfile::tempdir_in(&path)?.close()
        };
        probe().map_err(|error| {
            format!(
                "{variable} cache is not writable ({}): {error}",
                path.display()
            )
        })?;
        command.env(variable, path);
    }
    Ok(command)
}

struct Worker {
    child: Child,
    messages: mpsc::Receiver<io::Result<String>>,
}

#[derive(Default, Deserialize)]
struct ProbedAudio {
    codec: Option<String>,
    sample_rate: Option<u32>,
    channels: Option<u32>,
    bit_depth: Option<u32>,
    duration_samples: Option<u64>,
}

pub(crate) fn video_probe(
    catalogue: &Catalogue,
) -> impl FnMut(&Path) -> std::result::Result<AudioInfo, String> + '_ {
    let mut worker = None;
    move |path| {
        let result = worker
            .get_or_insert_with(|| {
                let database = catalogue
                    .conn
                    .path()
                    .filter(|path| !path.is_empty())
                    .ok_or("The catalogue has no database path")?;
                let database = std::path::absolute(database)?;
                // The desktop opens catalogue.sqlite3 beside extraction-staging.
                let state = database
                    .parent()
                    .ok_or("The catalogue database has no parent folder")?;
                Worker::start(catalogue, state, true)
            })
            .as_mut()
            .map_err(|_| "動画を確認するプログラムを起動できませんでした。".to_owned())?
            .probe_video(path);
        if result.is_err() {
            // A late response must not be used for the next file.
            worker = None;
        }
        result.map_err(|error| error.to_string())
    }
}

impl Worker {
    fn start(catalogue: &Catalogue, state: &Path, probe_only: bool) -> Result<Self> {
        let exe = env::current_exe().ok();
        let (configured_python, configured_models) = if bundled_release(exe.as_deref()).is_some() {
            (None, None)
        } else {
            (
                setting(catalogue, "AN_WORKER_PYTHON")?,
                if probe_only {
                    None
                } else {
                    setting(catalogue, "AN_MODELS_DIR")?
                },
            )
        };
        let deployed_python = configured_python.is_none();
        let (python, models) = worker_paths(
            configured_python,
            configured_models,
            exe.as_deref(),
            probe_only,
        )?;
        let mut command = worker_command(
            &python,
            models.as_deref(),
            deployed_python,
            state,
            exe.as_deref(),
        )?;
        // GUI builds can have no inherited stderr handle. Python redirects diagnostics here.
        command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x08000000); // CREATE_NO_WINDOW
        }
        let mut child = command.spawn().map_err(|err| {
            format!(
                "Could not start the extraction worker ({}): {err}",
                python.display()
            )
        })?;
        let stdout = child.stdout.take().expect("piped stdout");
        let (send, messages) = mpsc::sync_channel(32);
        let worker = Self { child, messages };
        thread::Builder::new()
            .name("extraction-stdout".into())
            .spawn(move || {
                for line in BufReader::new(stdout).lines() {
                    if send.send(line).is_err() {
                        break;
                    }
                }
            })?;
        Ok(worker)
    }

    fn send(&mut self, request: Value) -> Result<()> {
        let stdin = self.child.stdin.as_mut().expect("piped stdin");
        serde_json::to_writer(&mut *stdin, &request)?;
        stdin.write_all(b"\n")?;
        stdin.flush()?;
        Ok(())
    }

    fn probe_video(&mut self, path: &Path) -> Result<AudioInfo> {
        let failed = "動画の音声情報を取得できませんでした。";
        let input = path
            .to_str()
            .ok_or("動画のパスを文字列として読み取れませんでした。")?;
        self.send(json!({"v": 1, "id": "import-probe", "op": "probe", "input": input}))
            .map_err(|_| failed)?;
        let line = self
            .messages
            .recv_timeout(Duration::from_secs(35))
            .map_err(|_| failed)?
            .map_err(|_| failed)?;
        let response: Value = serde_json::from_str(&line).map_err(|_| failed)?;
        if response["v"] != 1 || response["id"] != "import-probe" || response["type"] != "result" {
            return Err(failed.into());
        }
        if response["status"] != "ok" {
            return Err(match response["code"].as_str() {
                Some("invalid_input") => "動画を読み取れないか、映像と音声の両方が入っていません。",
                Some("probe_unavailable") => "動画を確認するには FFprobe が必要です。",
                _ => failed,
            }
            .into());
        }
        let facts: Option<ProbedAudio> =
            serde_json::from_value(response.get("audio").ok_or(failed)?.clone())
                .map_err(|_| failed)?;
        let facts = facts.unwrap_or_default();
        Ok(AudioInfo {
            codec: facts.codec.unwrap_or_default(),
            sample_rate: facts.sample_rate,
            channels: facts.channels,
            bit_depth: facts.bit_depth,
            duration_samples: facts.duration_samples,
            tags: Vec::new(),
        })
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn setting(catalogue: &Catalogue, name: &str) -> Result<Option<PathBuf>> {
    let stored = || {
        catalogue
            .conn
            .query_row("SELECT value FROM setting WHERE key = ?1", [name], |row| {
                row.get::<_, String>(0)
            })
            .optional()
    };
    if let Some(value) = env::var_os(name).filter(|value| !value.is_empty()) {
        return Ok(Some(value.into()));
    }
    Ok(stored()?
        .filter(|value| !value.trim().is_empty())
        .map(PathBuf::from))
}

fn installed_release(exe: Option<&Path>) -> Option<&Path> {
    let release = exe?.parent()?;
    (release.parent()?.file_name()? == "releases").then_some(release)
}

fn bundled_release(exe: Option<&Path>) -> Option<&Path> {
    let release = installed_release(exe)?;
    let name = release.file_name()?.to_str()?;
    (name.len() == 64 && name.bytes().all(|byte| byte.is_ascii_hexdigit())).then_some(release)
}

fn worker_paths(
    python: Option<PathBuf>,
    models: Option<PathBuf>,
    exe: Option<&Path>,
    probe_only: bool,
) -> Result<(PathBuf, Option<PathBuf>)> {
    if let Some(release) = bundled_release(exe) {
        let marker: Value = serde_json::from_slice(&fs::read(release.join("bundle.json"))?)?;
        let name = marker["worker"]["name"]
            .as_str()
            .filter(|name| {
                name.strip_prefix("worker-").is_some_and(|suffix| {
                    suffix.len() == 12 && suffix.bytes().all(|byte| byte.is_ascii_hexdigit())
                })
            })
            .ok_or("Invalid bundled worker name")?;
        let python = release.join("runtime").join(name).join("python.exe");
        let models = release.join("models");
        if !python.is_file() || (!probe_only && !models.is_dir()) {
            return Err("The bundled worker or models are missing".into());
        }
        return Ok((python, (!probe_only).then_some(models)));
    }
    let root = installed_release(exe)
        .and_then(Path::parent)
        .and_then(Path::parent);
    let python = match python {
        Some(path) => path,
        None => {
            let pointer = root.map(|root| root.join("runtime/current.txt")).ok_or(
                "AN_WORKER_PYTHON is not configured and the executable is outside releases/<version>",
            )?;
            let name = fs::read_to_string(&pointer).map_err(|err| {
                format!(
                    "AN_WORKER_PYTHON is not configured and could not read {}: {err}",
                    pointer.display()
                )
            })?;
            let name = name.trim_start_matches('\u{feff}').trim();
            let mut components = Path::new(name).components();
            if !name.starts_with("worker-")
                || !matches!(components.next(), Some(Component::Normal(part)) if part == name)
                || components.next().is_some()
            {
                return Err(format!("Invalid worker runtime name in {}", pointer.display()).into());
            }
            let path = pointer.with_file_name(name).join("python.exe");
            if !path.is_file() {
                return Err(format!(
                    "AN_WORKER_PYTHON is not configured and the deployed worker was not found: {}",
                    path.display()
                )
                .into());
            }
            path
        }
    };
    if probe_only {
        return Ok((python, None));
    }
    let (models, source) = match models {
        Some(path) => (path, "AN_MODELS_DIR"),
        None => (
            root.ok_or(
                "AN_MODELS_DIR is not configured and the executable is outside releases/<version>",
            )?
            .join("models"),
            "The deployed models directory (AN_MODELS_DIR is not configured)",
        ),
    };
    if !models.is_dir() {
        return Err(format!("{source} is not a directory: {}", models.display()).into());
    }
    Ok((python, Some(models)))
}

#[cfg(test)]
mod worker_path_tests {
    use super::*;

    #[test]
    fn probe_and_extraction_commands_share_the_state_cache() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let release = temp.path().join("releases/v1");
        let exe = release.join("audio-next.exe");
        let python = release.join("runtime/python.exe");
        let models = release.join("models");
        let state = temp.path().join("state");
        fs::create_dir_all(python.parent().unwrap())?;
        fs::create_dir(&state)?;
        let cache = state.join("worker-cache/numba");

        for (models, mode) in [
            (None, "--probe-only"),
            (Some(models.as_path()), "--models-dir"),
        ] {
            let command = worker_command(&python, models, true, &state, Some(&exe))?;
            let mut args = command.get_args();
            for expected in ["-I", "-X", "utf8", "-B", "-m", "an_separation"] {
                assert_eq!(args.next(), Some(std::ffi::OsStr::new(expected)));
            }
            assert_eq!(args.next(), Some(std::ffi::OsStr::new(mode)));
            assert_eq!(args.next(), models.map(Path::as_os_str));
            assert_eq!(args.next(), None);
            assert!(command.get_envs().any(|(key, value)| {
                key == "NUMBA_CACHE_DIR" && value.map(Path::new) == Some(cache.as_path())
            }));
        }
        assert!(cache.is_absolute() && cache.is_dir());
        assert!(worker_command(&python, None, true, &release, Some(&exe)).is_err());
        assert!(!release.join("worker-cache").exists());
        Ok(())
    }

    #[test]
    fn bundled_release_uses_its_own_worker_and_models() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let releases = temp.path().join("releases");
        for (digit, worker) in [("a", "worker-111111111111"), ("b", "worker-222222222222")] {
            let release = releases.join(digit.repeat(64));
            let python = release.join("runtime").join(worker).join("python.exe");
            let models = release.join("models");
            fs::create_dir_all(python.parent().unwrap())?;
            fs::create_dir(&models)?;
            fs::write(&python, [])?;
            fs::write(
                release.join("bundle.json"),
                format!(r#"{{"worker":{{"name":"{worker}"}}}}"#),
            )?;
            let configured = Some(temp.path().join("external"));
            assert_eq!(
                worker_paths(
                    configured.clone(),
                    configured,
                    Some(&release.join("audio-next.exe")),
                    false
                )?,
                (python, Some(models))
            );
        }
        Ok(())
    }

    #[test]
    fn finds_deployed_paths_and_preserves_explicit_overrides() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path();
        let exe = root.join("releases/v1/audio-next.exe");
        let models = root.join("models");
        let python = root.join("runtime/worker-abcd/python.exe");
        fs::create_dir_all(python.parent().unwrap())?;
        fs::create_dir(&models)?;
        fs::write(root.join("runtime/current.txt"), "\u{feff}worker-abcd\r\n")?;
        fs::write(&python, [])?;
        assert_eq!(
            worker_paths(None, None, Some(&exe), false)?,
            (python.clone(), Some(models.clone()))
        );

        let configured_python = PathBuf::from("python-on-path");
        let configured_models = root.join("custom-models");
        fs::create_dir(&configured_models)?;
        assert_eq!(
            worker_paths(Some(configured_python.clone()), None, Some(&exe), false)?,
            (configured_python.clone(), Some(models))
        );
        assert_eq!(
            worker_paths(Some(configured_python.clone()), None, None, true)?,
            (configured_python, None)
        );
        assert_eq!(
            worker_paths(None, Some(configured_models.clone()), Some(&exe), false)?,
            (python, Some(configured_models))
        );
        assert_eq!(
            worker_paths(
                None,
                None,
                Some(&root.join("releases/older/audio-next.exe")),
                false
            )?,
            (
                root.join("runtime/worker-abcd/python.exe"),
                Some(root.join("models"))
            )
        );
        Ok(())
    }

    #[test]
    fn reports_missing_and_invalid_deployment_paths() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path();
        let exe = root.join("releases/v1/audio-next.exe");
        let pointer = root.join("runtime/current.txt");
        let error = worker_paths(None, None, Some(&exe), false)
            .unwrap_err()
            .to_string();
        assert!(error.contains("AN_WORKER_PYTHON") && error.contains("current.txt"));

        fs::create_dir(root.join("runtime"))?;
        fs::write(&pointer, "worker-foo/../bar")?;
        assert!(
            worker_paths(None, None, Some(&exe), false)
                .unwrap_err()
                .to_string()
                .contains("Invalid worker runtime name")
        );

        fs::write(pointer, "worker-foo")?;
        assert!(
            worker_paths(None, None, Some(&exe), false)
                .unwrap_err()
                .to_string()
                .contains("python.exe")
        );
        assert!(
            worker_paths(Some("python".into()), None, Some(&exe), false)
                .unwrap_err()
                .to_string()
                .contains("AN_MODELS_DIR")
        );
        Ok(())
    }
}

fn stop_requested(catalogue: &Catalogue, id: i64) -> Result<bool> {
    Ok(catalogue.conn.query_row(
        "SELECT state = 'stop_requested' FROM extraction_job WHERE id = ?1",
        [id],
        |row| row.get(0),
    )?)
}

fn event(catalogue: &Catalogue, id: i64, phase: &str, details: &Value) -> Result<()> {
    catalogue.conn.execute(
        "INSERT INTO extraction_event (job_id, phase, details) VALUES (?1, ?2, ?3)",
        params![id, phase, details.to_string()],
    )?;
    Ok(())
}

fn run_job(
    catalogue: &mut Catalogue,
    staging: &Path,
    id: i64,
    control: &Mutex<Control>,
) -> Result<Finish> {
    let input = catalogue.conn.query_row(
        "SELECT j.input_path, j.archive_entry, j.archive_index, c.content_hash, j.request, j.output_dir
         FROM extraction_job j JOIN content c ON c.id = j.content_id WHERE j.id = ?1",
        [id], |row| Ok(Input { source: source_from_row(row, 0)?, hash: row.get(3)?,
            request: row.get(4)?, destination: row.get::<_, String>(5)?.into() }))?;
    if stop_requested(catalogue, id)? {
        return Ok(Finish::Stopped);
    }
    let attempt = tempfile::Builder::new()
        .prefix("attempt-")
        .tempdir_in(staging)?;
    event(catalogue, id, "preparing_input", &Value::Null)?;
    let (path, sha) = prepare_input(&input, attempt.path())?;
    if control.lock().unwrap().closing {
        return Ok(Finish::Interrupted);
    }
    if stop_requested(catalogue, id)? {
        return Ok(Finish::Stopped);
    }

    let output = attempt.path().join("output");
    let state = staging
        .parent()
        .ok_or("The extraction staging folder has no parent")?;
    let mut worker = Worker::start(catalogue, state, false)?;
    let request_id = id.to_string();
    worker.send(
        json!({"v":1,"op":"extract","id":request_id,"input":unicode_path(&path)?,
        "sounds":[input.request],"output_dir":unicode_path(&output)?}),
    )?;
    let mut cancelled = false;
    loop {
        if control.lock().unwrap().closing {
            return Ok(Finish::Interrupted);
        }
        if !cancelled && stop_requested(catalogue, id)? {
            // The result may already be buffered when the worker closes its input.
            let _ = worker.send(json!({"v":1,"op":"cancel","id":request_id}));
            cancelled = true;
        }
        let line = match worker.messages.recv_timeout(POLL) {
            Ok(line) => line?,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                let status = worker
                    .child
                    .try_wait()?
                    .map(|status| format!(" ({status})"))
                    .unwrap_or_default();
                return Err(format!("Separation worker closed stdout before sending a result{status}. Check the Python installation and worker dependencies.").into());
            }
        };
        let message: Value = serde_json::from_str(&line)?;
        if message["v"] != 1 || message["id"] != request_id {
            return Err("Unexpected separation protocol version or job ID".into());
        }
        match message["type"].as_str() {
            Some("progress") => event(
                catalogue,
                id,
                message["phase"].as_str().ok_or("Missing phase")?,
                &message,
            )?,
            Some("result") => {
                drop(worker);
                return match message["status"].as_str() {
                    Some("cancelled") => Ok(Finish::Stopped),
                    Some("error") => Err(format!(
                        "{}: {}",
                        message["code"].as_str().unwrap_or("worker_error"),
                        message["message"]
                            .as_str()
                            .unwrap_or("Unknown worker error")
                    )
                    .into()),
                    Some("ok") => {
                        if message["input_sha256"] != sha {
                            return Err("Worker input differs from the queued content".into());
                        }
                        event(catalogue, id, "registering", &Value::Null)?;
                        publish(catalogue, id, &output, &input.destination, &message)?;
                        Ok(Finish::Completed)
                    }
                    _ => Err("Unknown separation result status".into()),
                };
            }
            _ => return Err("Unknown separation message type".into()),
        }
    }
}

fn unicode_path(path: &Path) -> Result<&str> {
    path.to_str()
        .ok_or_else(|| "The worker requires Unicode paths".into())
}

fn prepare_input(input: &Input, staging: &Path) -> Result<(PathBuf, String)> {
    let mut extracted = None;
    let (path, reader): (PathBuf, Box<dyn Read>) = match &input.source {
        Source::File(path) => (std::path::absolute(path)?, Box::new(fs::File::open(path)?)),
        Source::ZipEntry {
            archive: path,
            entry,
            index,
        } => {
            let name = entry.rsplit(['/', '\\']).next().unwrap_or(entry);
            let extension = Path::new(name)
                .extension()
                .and_then(|ext| ext.to_str())
                .filter(|ext| ext.len() <= 16 && ext.bytes().all(|b| b.is_ascii_alphanumeric()));
            let path_out = staging.join(match extension {
                Some(ext) => format!("input.{ext}"),
                None => "input".to_owned(),
            });
            extracted = Some(fs::File::create(&path_out)?);
            (path_out, crate::open_zip_audio(path, *index, entry)?)
        }
    };
    let mut reader = BufReader::new(reader);
    let mut blake = blake3::Hasher::new();
    let mut sha = Sha256::new();
    loop {
        let chunk = reader.fill_buf()?;
        if chunk.is_empty() {
            break;
        }
        blake.update(chunk);
        sha.update(chunk);
        if let Some(file) = &mut extracted {
            file.write_all(chunk)?;
        }
        let size = chunk.len();
        reader.consume(size);
    }
    if blake.finalize().as_bytes().as_slice() != input.hash {
        return Err("Input content changed since it was registered".into());
    }
    Ok((path, format!("{:x}", sha.finalize())))
}

#[derive(Deserialize)]
struct Item {
    text: String,
    status: String,
    #[serde(default)]
    files: Vec<String>,
}

struct Output {
    hash: blake3::Hash,
    audio: AudioInfo,
    size: i64,
    mtime: i64,
    name: String,
}

fn inspect_output(staging: &Path, file: &str) -> Result<Output> {
    let name = Path::new(file);
    if !matches!(name.components().next(), Some(Component::Normal(n)) if n == name.as_os_str())
        || file.contains(['/', '\\', ':'])
    {
        return Err("Worker returned a path outside its output directory".into());
    }
    let path = staging.join(name);
    if !fs::symlink_metadata(&path)?.file_type().is_file() {
        return Err("Worker output must be a regular file".into());
    }
    let hash = blake3::Hasher::new()
        .update_reader(fs::File::open(&path)?)?
        .finalize();
    let file_handle = fs::OpenOptions::new().read(true).write(true).open(&path)?;
    let metadata = file_handle.metadata()?;
    file_handle.sync_all()?;
    let audio = probe(
        Box::new(file_handle),
        name.extension().and_then(|ext| ext.to_str()),
    )?;
    Ok(Output {
        hash,
        audio,
        size: metadata.len().try_into()?,
        mtime: milliseconds(metadata.modified()?)?,
        name: file.into(),
    })
}

fn publish(
    catalogue: &mut Catalogue,
    id: i64,
    staging: &Path,
    destination: &Path,
    response: &Value,
) -> Result<()> {
    let provenance = response["provenance"]
        .as_object()
        .ok_or("Missing worker provenance")?;
    let items = response["items"]
        .as_array()
        .filter(|items| !items.is_empty())
        .ok_or("Missing worker results")?;
    if !fs::symlink_metadata(staging)?.file_type().is_dir() {
        return Err("Worker output directory is invalid".into());
    }
    let mut names = std::collections::HashSet::new();
    let mut prepared = Vec::new();
    for details in items {
        let item: Item = serde_json::from_value(details.clone())?;
        match (item.status.as_str(), item.files.is_empty()) {
            ("done", false) | ("none" | "held" | "unsupported", true) => {}
            _ => return Err("Worker result status and files disagree".into()),
        }
        let mut files = Vec::new();
        for name in &item.files {
            if !names.insert(name.to_lowercase()) {
                return Err("Duplicate worker output path".into());
            }
            files.push(inspect_output(staging, name)?);
        }
        prepared.push((item, details, files));
    }
    if fs::read_dir(staging)?.count() != names.len() || destination.exists() {
        return Err("Unexpected files or existing extraction destination".into());
    }
    fs::rename(staging, destination)?;
    let registered = (|| -> Result<()> {
        let tx = catalogue.conn.transaction()?;
        for (item, details, files) in prepared {
            if files.is_empty() {
                tx.execute("INSERT INTO extraction_result (job_id, label, status, details) VALUES (?1, ?2, ?3, ?4)",
                    params![id, item.text, item.status, details.to_string()])?;
            }
            for file in files {
                let path = encode_path(&destination.join(&file.name));
                let hash = file.hash.as_bytes().as_slice();
                tx.execute("INSERT INTO content (content_hash, codec, sample_rate, channels, bit_depth, duration_samples)
                    VALUES (?1, ?2, ?3, ?4, ?5, ?6) ON CONFLICT(content_hash) DO NOTHING",
                    params![hash, file.audio.codec, file.audio.sample_rate, file.audio.channels, file.audio.bit_depth,
                        file.audio.duration_samples.map(i64::try_from).transpose()?])?;
                let content: i64 = tx.query_row(
                    "SELECT id FROM content WHERE content_hash = ?1",
                    [hash],
                    |row| row.get(0),
                )?;
                tx.execute(
                    "INSERT INTO location (content_id, path, name, size, mtime, last_seen_at)
                    VALUES (?1, ?2, ?3, ?4, ?5, unixepoch()*1000)",
                    params![content, path, file.name, file.size, file.mtime],
                )?;
                let derived: i64 = tx.query_row(
                    "INSERT INTO derived_item (content_id, kind, label)
                    VALUES (?1, 'extraction', ?2) RETURNING id",
                    params![content, item.text],
                    |row| row.get(0),
                )?;
                let p: i64 = tx.query_row("INSERT INTO provenance (derived_item_id, tool, tool_version, model,
                    runtime_version, parameters_json, output_hash)
                    VALUES (?1, 'an_separation', ?2, ?3, ?4, ?5, ?6) RETURNING id",
                    params![derived, provenance.get("worker_version").and_then(Value::as_str).unwrap_or("unknown"),
                        provenance.get("engines_used").map(Value::to_string), provenance.get("runtime").map(Value::to_string),
                        json!({"worker":provenance,"item":details,"file":file.name,"input_sha256":response["input_sha256"]}).to_string(), hash],
                    |row| row.get(0))?;
                tx.execute("INSERT INTO provenance_input (provenance_id, input_index, content_id, start_sample, end_sample)
                    SELECT ?2, 0, content_id, range_start, range_end FROM extraction_job WHERE id = ?1", params![id, p])?;
                tx.execute("INSERT INTO extraction_result (job_id, derived_id, label, status, path, details)
                    VALUES (?1, ?2, ?3, 'done', ?4, ?5)", params![id, derived, item.text, path, details.to_string()])?;
            }
        }
        tx.execute("INSERT INTO extraction_event (job_id, phase, details) VALUES (?1, 'registered', 'null')", [id])?;
        tx.execute("UPDATE extraction_job SET state = 'completed', finished_at = unixepoch(), worker_result = ?2
            WHERE id = ?1", params![id, response.to_string()])?;
        tx.commit()?;
        Ok(())
    })();
    if registered.is_err() {
        // If cleanup is interrupted, startup reconciliation removes the unregistered directory.
        let _ = fs::remove_dir_all(destination);
    }
    registered
}
