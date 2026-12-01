use serde::Serialize;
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
    env::var("AN_DIAGNOSTIC").as_deref() == Ok("1")
        || env::args_os().skip(1).any(|arg| arg == "--diagnostic")
}

struct Log {
    dir: PathBuf,
    diagnostic: bool,
    home: Option<String>,
}

impl Log {
    fn redact(&self, text: &str) -> String {
        let Some(home) = &self.home else {
            return text.to_owned();
        };
        let mut text = text.to_owned();
        for home in [
            home.to_owned(),
            home.replace('\\', "/"),
            home.replace('\\', "\\\\"),
        ] {
            // ASCII case folding preserves byte offsets, including for non-ASCII profile names.
            let search = if cfg!(windows) {
                home.to_ascii_lowercase()
            } else {
                home.clone()
            };
            let folded = if cfg!(windows) {
                text.to_ascii_lowercase()
            } else {
                text.clone()
            };
            let matches: Vec<_> = folded.match_indices(&search).map(|(i, _)| i).collect();
            for index in matches.into_iter().rev() {
                let start = if text[..index].ends_with(r"\\?\") {
                    index - 4
                } else {
                    index
                };
                text.replace_range(start..index + home.len(), "~");
            }
        }
        text
    }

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

    fn write(&self, event: &str, detail: &str) -> io::Result<()> {
        let lock = self.lock()?;
        lock.try_lock().map_err(io::Error::from)?;
        let detail = self.redact(detail).chars().take(8192).collect::<String>();
        let mut line = serde_json::to_vec(&json!({
            "unixMs": SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis() as u64,
            "event": event, "detail": detail
        }))?;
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
        lock.lock()?;
        let mut lines = VecDeque::with_capacity(TAIL);
        for index in (0..FILES).rev() {
            match fs::read(self.path(index)) {
                Ok(bytes) => {
                    for line in String::from_utf8_lossy(&bytes).lines() {
                        if lines.len() == TAIL {
                            lines.pop_front();
                        }
                        lines.push_back(format!("{line}\n"));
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
    let home = env::home_dir()
        .map(|path| path.to_string_lossy().into_owned())
        .filter(|path| !path.is_empty());
    let _ = LOG.set(Log {
        dir: state.join("logs"),
        diagnostic,
        home,
    });
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if let Some(log) = LOG.get() {
            let _ = log.write("panic", &info.to_string());
        }
        previous(info);
    }));
    record(
        "startup",
        &format!(
            "{} {}; diagnostic={diagnostic}",
            env!("AN_DISPLAY_NAME"),
            env!("AN_BUILD_REVISION")
        ),
    );
}

pub fn record(event: &str, detail: &str) {
    if let Some(log) = LOG.get() {
        let _ = log.write(event, detail);
    }
}

pub fn trace(event: &str, detail: &str) {
    if LOG.get().is_some_and(|log| log.diagnostic) {
        record(event, detail);
    }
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
pub fn ui_error(message: String) {
    record("webview_error", &message);
}

#[tauri::command]
pub async fn save_report<R: Runtime>(
    window: WebviewWindow<R>,
    note: String,
) -> Result<String, String> {
    let log = LOG.get().ok_or("Application logging is unavailable")?;
    let root = env::var_os("AN_REPORTS_DIR")
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            env::var_os("LOCALAPPDATA").map(|path| PathBuf::from(path).join("audio-next/reports"))
        })
        .ok_or("Report directory is unavailable")?;
    #[cfg(windows)]
    let window = window
        .hwnd()
        .map(|handle| handle.0 as usize)
        .map_err(|error| error.to_string());
    #[cfg(not(windows))]
    let _ = window;

    tauri::async_runtime::spawn_blocking(move || {
        #[cfg(windows)]
        let (timestamp, os) = platform::metadata();
        #[cfg(not(windows))]
        let (timestamp, os) = ("19700101-000000".to_owned(), env::consts::OS.to_owned());
        save(&root, &timestamp, &os, log, &note, |path| {
            #[cfg(windows)]
            {
                platform::capture(window?, path)
            }
            #[cfg(not(windows))]
            {
                let _ = path;
                Err("Window capture is only supported on Windows".into())
            }
        })
        .map(|path| path.display().to_string())
    })
    .await
    .map_err(|error| error.to_string())?
    .map_err(|error| {
        record("report_error", &error.to_string());
        error.to_string()
    })
}

fn save(
    root: &Path,
    timestamp: &str,
    os: &str,
    log: &Log,
    note: &str,
    capture: impl FnOnce(&Path) -> Result<(), String>,
) -> io::Result<PathBuf> {
    let note = note.trim();
    if note.is_empty() || note.chars().count() > 2000 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Enter 1 to 2000 characters",
        ));
    }
    fs::create_dir_all(root)?;
    let staging = tempfile::Builder::new()
        .prefix(".pending-")
        .tempdir_in(root)?;
    let dir = staging.path();
    let image = dir.join("window.png");
    if let Err(reason) = capture(&image) {
        remove_if_present(&image)?;
        fs::write(dir.join("screenshot-error.txt"), log.redact(&reason))?;
    }
    fs::write(
        dir.join("metadata.json"),
        serde_json::to_vec_pretty(&json!({
            "build": build_info(), "os": os, "diagnostic": log.diagnostic
        }))?,
    )?;
    fs::write(dir.join("note.txt"), note)?;
    fs::write(dir.join("logs.jsonl"), log.tail()?)?;
    // Serialize final names between instances, including two saves in the same second.
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(root.join(".writer.lock"))?;
    lock.lock()?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startup_returns_while_another_writer_holds_the_lock() {
        let temp = tempfile::tempdir().unwrap();
        let state = temp.path().to_owned();
        let log = Log {
            dir: state.join("logs"),
            diagnostic: false,
            home: None,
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
    fn rotates_redacts_and_exports_only_the_recent_json_lines() {
        let temp = tempfile::tempdir().unwrap();
        let log = Log {
            dir: temp.path().join("logs"),
            diagnostic: true,
            home: Some(["C:", "Users", "Example"].join("\\")),
        };
        let detail = format!("{}/audio.flac {}", ["C:", "Users", "Example"].join("/"), "x".repeat(2400));
        for _ in 0..500 {
            log.write("test", &detail).unwrap();
        }
        assert!(log.path(FILES - 1).is_file());
        assert!(!log.path(FILES).exists());
        assert!((0..FILES).all(|i| log.path(i).metadata().unwrap().len() <= MAX_BYTES));
        let tail = log.tail().unwrap();
        assert_eq!(tail.lines().count(), TAIL);
        for line in tail.lines() {
            let value: serde_json::Value = serde_json::from_str(line).unwrap();
            assert!(
                value["detail"]
                    .as_str()
                    .unwrap()
                    .starts_with("~/audio.flac ")
            );
        }
        let mut reports = Vec::new();
        for _ in 0..2 {
            reports.push(
                save(
                    temp.path(),
                    "20261201-100000",
                    "Windows test",
                    &log,
                    "Example",
                    |_| Err("Capture unavailable".into()),
                )
                .unwrap(),
            );
        }
        assert_ne!(reports[0], reports[1]);
        let report = &reports[0];
        assert_eq!(fs::read_to_string(report.join("logs.jsonl")).unwrap(), tail);
        assert!(report.join("screenshot-error.txt").is_file());
        assert_eq!(
            fs::read_to_string(report.join("note.txt")).unwrap(),
            "Example"
        );
    }
}
