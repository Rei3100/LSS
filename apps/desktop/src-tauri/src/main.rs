#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod commands;
mod diagnostics;
mod player;

use std::{env, error::Error, path::PathBuf, sync::Arc};

use tauri::{Emitter, Manager};

fn main() {
    std::panic::set_hook(Box::new(|_| diagnostics::record_startup_error()));
    if run().is_err() {
        diagnostics::record_startup_error();
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let builder = tauri::Builder::default().plugin(tauri_plugin_dialog::init());
    let app = commands::with_commands(builder).build(tauri::generate_context!())?;
    let state_dir = match env::var_os("AN_STATE_DIR").filter(|path| !path.is_empty()) {
        Some(path) => PathBuf::from(path),
        None => app.path().app_data_dir()?,
    };
    let diagnostic = diagnostics::enabled();
    diagnostics::init(&state_dir, diagnostic);
    // The forwarding thread must not keep the app and its managed engine alive.
    let handle = Arc::new(app.handle().clone());
    let emitter = Arc::downgrade(&handle);
    let player = player::EnginePlayer::new(
        an_playback::Player::new(Default::default()),
        Some(state_dir.join("catalogue.sqlite3")),
        move |state| {
            if let Some(app) = emitter.upgrade() {
                let _ = app.emit(player::PLAYBACK_EVENT, state);
            }
        },
    );
    app.manage(commands::Desktop::open(&state_dir, player)?);
    let window = app
        .config()
        .app
        .windows
        .iter()
        .find(|window| window.label == "main")
        .ok_or("The main window is missing from the app configuration")?;
    tauri::WebviewWindowBuilder::from_config(&app, window)?
        .devtools(diagnostic)
        .build()?;
    app.run(|_, _| {});
    drop(handle);
    Ok(())
}
