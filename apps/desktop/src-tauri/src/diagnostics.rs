use base64::{Engine, engine::general_purpose::STANDARD};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::VecDeque,
    env, fs,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::OnceLock,
    time::{SystemTime, UNIX_EPOCH},
};
use tauri::{Runtime, WebviewWindow};

#[cfg(windows)]
#[path = "diagnostics_windows.rs"]
mod platform;

const FILES: usize = 4;
const MAX_BYTES: u64 = 256 * 1024;
const TAIL: usize = 300;
static LOG: OnceLock<Log> = OnceLock::new();

pub fn enabled() -> bool {
    env::args_os().skip(1).any(|arg| arg == "--diagnostic")
}

struct Log {
    dir: PathBuf,
    diagnostic: bool,
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Event {
    Startup,
    StartupError,
    Panic,
    CommandError,
    WebviewError,
    ReportError,
    PlaybackStarted,
    PlaybackStopped,
    PlaybackError,
    PlaybackTrack,
    PlaybackOutput,
    ExtractionStarted,
    ExtractionFinished,
    ExtractionFailed,
    ExtractionError,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct Entry {
    unix_ms: u64,
    event: Event,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    number: Option<i64>,
}

fn acquire(lock: &fs::File) -> io::Result<()> {
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
    loop {
        match lock.try_lock() {
            Ok(()) => return Ok(()),
            Err(std::fs::TryLockError::WouldBlock) if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            Err(error) => return Err(error.into()),
        }
    }
}

impl Log {
    fn path(&self, index: usize) -> PathBuf {
        self.dir.join(format!("app-{index}.jsonl"))
    }

    fn lock(&self) -> io::Result<fs::File> {
        fs::create_dir_all(&self.dir)?;
        fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(self.dir.join("writer.lock"))
    }

    fn write(&self, event: Event, number: Option<i64>) -> io::Result<()> {
        let lock = self.lock()?;
        lock.try_lock().map_err(io::Error::from)?;
        let mut line = serde_json::to_vec(&Entry {
            unix_ms: SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis() as u64,
            event,
            number,
        })?;
        line.push(b'\n');
        let current = self.path(0);
        if current.metadata().map_or(0, |meta| meta.len()) + line.len() as u64 > MAX_BYTES {
            for index in (0..FILES - 1).rev() {
                let next = self.path(index + 1);
                remove_if_present(&next)?;
                match fs::rename(self.path(index), next) {
                    Ok(()) => {}
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                    Err(error) => return Err(error),
                }
            }
        }
        fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(current)?
            .write_all(&line)
    }

    fn tail(&self) -> io::Result<String> {
        let lock = self.lock()?;
        acquire(&lock)?;
        let mut lines = VecDeque::with_capacity(TAIL);
        for index in (0..FILES).rev() {
            match fs::read(self.path(index)) {
                Ok(bytes) => {
                    for line in String::from_utf8_lossy(&bytes).lines() {
                        let Ok(entry) = serde_json::from_str::<Entry>(line) else {
                            continue;
                        };
                        if lines.len() == TAIL {
                            lines.pop_front();
                        }
                        lines.push_back(format!("{}\n", serde_json::to_string(&entry)?));
                    }
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
        }
        Ok(lines.into_iter().collect())
    }
}

fn remove_if_present(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}

pub fn init(state: &Path, diagnostic: bool) {
    let _ = LOG.set(Log {
        dir: state.join("logs"),
        diagnostic,
    });
    std::panic::set_hook(Box::new(|_| record(Event::Panic, None)));
    record(Event::Startup, None);
}

pub fn record(event: Event, number: Option<i64>) {
    if let Some(log) = LOG.get() {
        let _ = log.write(event, number);
    }
}

pub fn record_startup_error() {
    let local_app_data = env::var_os("LOCALAPPDATA").map(PathBuf::from);
    if write_startup_error(local_app_data.as_deref()).is_err() {
        eprintln!("startup_error");
    }
}

fn write_startup_error(local_app_data: Option<&Path>) -> io::Result<()> {
    let root = local_app_data
        .filter(|path| path.is_absolute())
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "LOCALAPPDATA is unavailable"))?;
    let directory = root.join("audio-next");
    #[cfg(windows)]
    let _directories = platform::pin_local_directory(&directory)?;
    #[cfg(not(windows))]
    fs::create_dir_all(&directory)?;
    let timestamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
    let pid = std::process::id();
    for index in 0..1000 {
        let name = format!("startup-error-{timestamp:039}-{pid:010}-{index:03}.txt");
        let mut file = match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(directory.join(name))
        {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        };
        file.write_all(b"startup_error\n")?;
        drop(file);
        return prune_startup_errors(&directory);
    }
    Err(io::Error::new(io::ErrorKind::AlreadyExists, "Too many startup error files for one timestamp"))
}

fn prune_startup_errors(directory: &Path) -> io::Result<()> {
    let mut records = Vec::new();
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(key) = name.to_str()
            .and_then(|name| name.strip_prefix("startup-error-"))
            .and_then(|name| name.strip_suffix(".txt"))
        else {
            continue;
        };
        let mut parts = key.split('-');
        if [39, 10, 3].into_iter().all(|width| {
            parts.next().is_some_and(|part| part.len() == width && part.bytes().all(|b| b.is_ascii_digit()))
        }) && parts.next().is_none() && entry.file_type()?.is_file() {
            records.push(entry.path());
        }
    }
    records.sort_unstable();
    for path in records.iter().rev().skip(FILES) {
        remove_if_present(path)?;
    }
    Ok(())
}

pub fn trace(event: Event, number: Option<i64>) {
    if LOG.get().is_some_and(|log| log.diagnostic) {
        record(event, number);
    }
}

pub fn extraction(event: &str, job: Option<i64>) {
    let event = match event {
        "extraction_started" => Event::ExtractionStarted,
        "extraction_finished" => Event::ExtractionFinished,
        "extraction_failed" => Event::ExtractionFailed,
        "extraction_error" => Event::ExtractionError,
        _ => return,
    };
    record(event, job);
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BuildInfo {
    display_name: &'static str,
    revision: &'static str,
    diagnostic: bool,
}

#[tauri::command]
pub fn build_info() -> BuildInfo {
    BuildInfo {
        display_name: env!("AN_DISPLAY_NAME"),
        revision: env!("AN_BUILD_REVISION"),
        diagnostic: LOG.get().is_some_and(|log| log.diagnostic),
    }
}

#[tauri::command]
pub fn open_devtools<R: Runtime>(window: WebviewWindow<R>) -> Result<(), String> {
    if !LOG.get().is_some_and(|log| log.diagnostic) {
        return Err("Start the app in diagnostic mode".into());
    }
    window.open_devtools();
    Ok(())
}

#[tauri::command]
pub fn ui_error() {
    record(Event::WebviewError, None);
}

#[tauri::command]
pub async fn preview_report_image<R: Runtime>(window: WebviewWindow<R>) -> Result<String, String> {
    #[cfg(windows)]
    {
        let handle = window.hwnd().map_err(|_| "Window is unavailable")?.0 as usize;
        tauri::async_runtime::spawn_blocking(move || platform::capture(handle).map(|png| STANDARD.encode(png)))
            .await
            .map_err(|_| "Window capture failed")?
    }
    #[cfg(not(windows))]
    {
        let _ = window;
        Err("Window capture is only supported on Windows".into())
    }
}

#[tauri::command]
pub async fn save_report(note: String, image: Option<String>) -> Result<String, String> {
    let log = LOG.get().ok_or("Application logging is unavailable")?;
    let root = env::var_os("AN_REPORTS_DIR")
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            env::var_os("LOCALAPPDATA").map(|path| PathBuf::from(path).join("audio-next/reports"))
        })
        .ok_or("Report directory is unavailable")?;

    tauri::async_runtime::spawn_blocking(move || {
        let image = image.map(|image| {
            if image.len() > 48 * 1024 * 1024 {
                return Err("Report image is too large");
            }
            let png = STANDARD.decode(image).map_err(|_| "Invalid report image")?;
            if !png.starts_with(b"\x89PNG\r\n\x1a\n") {
                return Err("Invalid report image");
            }
            Ok(png)
        }).transpose().map_err(str::to_owned)?;
        #[cfg(windows)]
        let (timestamp, os) = platform::metadata();
        #[cfg(not(windows))]
        let (timestamp, os) = ("19700101-000000".to_owned(), env::consts::OS.to_owned());
        save(&root, &timestamp, &os, log, &note, image.as_deref())
            .map(|path| path.display().to_string())
            .map_err(|error| {
                record(Event::ReportError, error.raw_os_error().map(i64::from));
                if matches!(error.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) {
                    "Report storage is busy. Retry saving.".into()
                } else {
                    "Check the note and local report directory, then retry saving.".into()
                }
            })
    })
    .await
    .map_err(|_| "Report save failed".to_owned())?
}

fn save(
    root: &Path,
    timestamp: &str,
    os: &str,
    log: &Log,
    note: &str,
    image: Option<&[u8]>,
) -> io::Result<PathBuf> {
    if note.trim().is_empty() || note.chars().count() > 2000 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Enter 1 to 2000 characters",
        ));
    }
    let logs = log.tail()?;
    #[cfg(windows)]
    let _directories = platform::pin_local_directory(root)?;
    #[cfg(not(windows))]
    {
        let _ = (root, timestamp, os, logs, image);
        Err(io::Error::new(io::ErrorKind::Unsupported, "Local report storage requires Windows"))
    }
    #[cfg(windows)]
    {
    let staging = tempfile::Builder::new()
        .prefix(".pending-")
        .tempdir_in(root)?;
    let dir = staging.path();
    if let Some(image) = image {
        fs::write(dir.join("window.png"), image)?;
    }
    fs::write(
        dir.join("metadata.json"),
        serde_json::to_vec_pretty(&json!({
            "build": build_info(), "os": os, "diagnostic": log.diagnostic
        }))?,
    )?;
    fs::write(dir.join("note.txt"), note)?;
    fs::write(dir.join("logs.jsonl"), logs)?;
    // Serialize final names between instances, including two saves in the same second.
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(root.join(".writer.lock"))?;
    acquire(&lock)?;
    for index in 0..1000 {
        let name = if index == 0 {
            timestamp.to_owned()
        } else {
            format!("{timestamp}-{index:03}")
        };
        let destination = root.join(name);
        if destination
            .symlink_metadata()
            .is_err_and(|error| error.kind() == io::ErrorKind::NotFound)
        {
            fs::rename(dir, &destination)?;
            return Ok(destination);
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "Too many reports in the same second",
    ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startup_error_creates_new_records_and_keeps_the_newest_four() {
        let temp = tempfile::tempdir().unwrap();
        let directory = temp.path().join("audio-next");
        fs::create_dir(&directory).unwrap();
        let legacy = directory.join("startup-error.txt");
        fs::write(&legacy, b"legacy record").unwrap();
        let old: Vec<_> = (0..FILES).map(|index| {
            let path = directory.join(format!("startup-error-{:039}-0000000000-000.txt", index));
            fs::write(&path, b"old record").unwrap();
            path
        }).collect();
        for _ in 0..2 {
            write_startup_error(Some(temp.path())).unwrap();
        }
        assert_eq!(fs::read(&legacy).unwrap(), b"legacy record");
        assert!(old[..2].iter().all(|path| !path.exists()));
        assert!(old[2..].iter().all(|path| fs::read(path).unwrap() == b"old record"));
        let new: Vec<_> = fs::read_dir(&directory).unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| *path != legacy && !old.contains(path))
            .collect();
        assert_eq!(new.len(), 2);
        assert!(new.iter().all(|path| fs::read(path).unwrap() == b"startup_error\n"));
    }

    #[cfg(windows)]
    #[test]
    fn startup_error_rejects_reparse_point_parents() {
        use std::os::windows::process::CommandExt;

        let temp = tempfile::tempdir().unwrap();
        let target = temp.path().join("target");
        fs::create_dir(&target).unwrap();
        let junction = temp.path().join("audio-next");
        let output = std::process::Command::new("cmd.exe")
            .args(["/D", "/C", "mklink", "/J"])
            .arg(&junction)
            .arg(&target)
            .creation_flags(0x0800_0000) // CREATE_NO_WINDOW
            .output().unwrap();
        assert!(output.status.success(), "{output:?}");
        assert!(write_startup_error(Some(temp.path())).is_err());
        assert!(write_startup_error(Some(&junction)).is_err());
        assert_eq!(fs::read_dir(&target).unwrap().count(), 0);
    }

    #[test]
    fn startup_returns_while_another_writer_holds_the_lock() {
        let temp = tempfile::tempdir().unwrap();
        let state = temp.path().to_owned();
        let log = Log {
            dir: state.join("logs"),
            diagnostic: false,
        };
        let lock = log.lock().unwrap();
        lock.lock().unwrap();
        let (done, result) = std::sync::mpsc::channel();
        let startup = std::thread::spawn(move || {
            init(&state, false);
            let _ = done.send(());
        });
        let completed = result.recv_timeout(std::time::Duration::from_secs(5));
        let wrote_while_locked = log.path(0).exists();
        drop(lock);
        startup.join().unwrap();
        completed.expect("startup blocked on writer.lock");
        assert!(!wrote_while_locked);
    }

    #[test]
    fn exports_only_known_events_and_numeric_fields() {
        let temp = tempfile::tempdir().unwrap();
        let log = Log { dir: temp.path().to_owned(), diagnostic: true };
        fs::write(log.path(0), concat!(
            "{\"unixMs\":1,\"event\":\"startup\",\"detail\":\"private text\"}\n",
            "{\"unixMs\":2,\"event\":\"private event\"}\n",
        )).unwrap();
        log.write(Event::ExtractionFailed, Some(17)).unwrap();
        let lines: Vec<_> = log.tail().unwrap().lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap()).collect();
        assert_eq!(lines, [json!({"unixMs": 1, "event": "startup"}), json!({
            "unixMs": lines[1]["unixMs"], "event": "extraction_failed", "number": 17
        })]);
    }

    #[test]
    fn report_log_read_times_out_when_the_writer_is_held() {
        let temp = tempfile::tempdir().unwrap();
        let log = Log { dir: temp.path().to_owned(), diagnostic: false };
        let lock = log.lock().unwrap();
        lock.lock().unwrap();
        assert_eq!(log.tail().unwrap_err().kind(), io::ErrorKind::WouldBlock);
        drop(lock);
        assert!(log.tail().is_ok());
    }

    #[cfg(windows)]
    #[test]
    fn report_save_rejects_non_local_paths_and_retries_with_the_same_note() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("reports");
        let log = Log { dir: temp.path().join("logs"), diagnostic: false };
        let note = "  Keep the note as entered.\n";
        let timestamp = "20261201-090000";
        let unc = ["", "", "server", "share", "reports"].join("\\");
        for invalid in [Path::new(unc.as_str()), Path::new("relative/reports")] {
            assert_eq!(
                save(invalid, timestamp, "Windows", &log, note, None).unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
        }
        fs::create_dir(&root).unwrap();
        let lock = fs::File::create(root.join(".writer.lock")).unwrap();
        lock.lock().unwrap();
        assert_eq!(
            save(&root, timestamp, "Windows", &log, note, None).unwrap_err().kind(),
            io::ErrorKind::WouldBlock
        );
        assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
        drop(lock);
        let folder = save(&root, timestamp, "Windows", &log, note, None).unwrap();
        assert_eq!(fs::read_to_string(folder.join("note.txt")).unwrap(), note);
        assert!(!folder.join("window.png").exists());
    }
}
