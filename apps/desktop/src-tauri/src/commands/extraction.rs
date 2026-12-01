use super::{CommandResult, Desktop, blocking, message};
use an_core::extraction::{ExtractionResult, Job};
use serde::Serialize;
use std::sync::Arc;
use tauri::State;

#[derive(Serialize)]
pub struct ExtractionQueue {
    paused: bool,
    jobs: Vec<Job>,
}

#[tauri::command]
pub async fn submit_extraction(
    state: State<'_, Arc<Desktop>>,
    track_id: i64,
    request: String,
) -> CommandResult<i64> {
    blocking(state, move |desktop| {
        let runner = desktop.extraction.as_ref().map_err(Clone::clone)?;
        let id = desktop
            .catalogue()?
            .submit_extraction(runner.root(), track_id, &request)
            .map_err(message)?;
        runner.wake();
        Ok(id)
    })
    .await
}

#[tauri::command]
pub async fn extraction_queue(state: State<'_, Arc<Desktop>>) -> CommandResult<ExtractionQueue> {
    blocking(state, move |desktop| {
        let runner = desktop.extraction.as_ref().map_err(Clone::clone)?;
        Ok(ExtractionQueue {
            paused: runner.paused(),
            jobs: desktop.catalogue()?.extraction_jobs().map_err(message)?,
        })
    })
    .await
}

#[tauri::command]
pub async fn set_extraction_paused(
    state: State<'_, Arc<Desktop>>,
    paused: bool,
) -> CommandResult<()> {
    blocking(state, move |desktop| {
        desktop
            .extraction
            .as_ref()
            .map_err(Clone::clone)?
            .set_paused(paused);
        Ok(())
    })
    .await
}

#[tauri::command]
pub async fn cancel_extraction(state: State<'_, Arc<Desktop>>, id: i64) -> CommandResult<()> {
    blocking(state, move |desktop| {
        desktop.catalogue()?.cancel_extraction(id).map_err(message)
    })
    .await
}

#[tauri::command]
pub async fn retry_extraction(state: State<'_, Arc<Desktop>>, id: i64) -> CommandResult<()> {
    blocking(state, move |desktop| {
        let runner = desktop.extraction.as_ref().map_err(Clone::clone)?;
        desktop.catalogue()?.retry_extraction(id).map_err(message)?;
        runner.wake();
        Ok(())
    })
    .await
}

#[tauri::command]
pub async fn extraction_results(
    state: State<'_, Arc<Desktop>>,
    track_id: i64,
) -> CommandResult<Vec<ExtractionResult>> {
    blocking(state, move |desktop| {
        desktop
            .catalogue()?
            .extraction_results(track_id)
            .map_err(message)
    })
    .await
}

#[tauri::command]
pub async fn play_extraction(state: State<'_, Arc<Desktop>>, id: i64) -> CommandResult<()> {
    blocking(state, move |desktop| {
        let track = desktop
            .catalogue()?
            .extraction_playback(id)
            .map_err(message)?
            .ok_or_else(|| "No playable extraction result".to_owned())?;
        desktop.player.play(&track)
    })
    .await
}
