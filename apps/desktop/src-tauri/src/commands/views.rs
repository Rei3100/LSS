use an_core::{LibraryGroupPage, LibraryView, ListeningSummary};

use super::{CommandResult, Desktop, PAGE_LIMIT, Page, TrackRow, blocking, message, tags};
use std::sync::Arc;
use tauri::State;

#[tauri::command]
pub async fn library_view_page(
    state: State<'_, Arc<Desktop>>,
    view: LibraryView,
    query: String,
    offset: u32,
    limit: u32,
) -> CommandResult<Page> {
    blocking(state, move |desktop| {
        let page = desktop
            .catalogue()?
            .library_view_page(&view, &query, limit.min(PAGE_LIMIT), offset)
            .map_err(message)?;
        Ok(Page {
            rows: page.rows.iter().map(TrackRow::from).collect(),
            total: page.total,
        })
    })
    .await
}

#[tauri::command]
pub async fn library_groups(
    state: State<'_, Arc<Desktop>>,
    albums: bool,
    query: String,
    offset: u32,
    limit: u32,
) -> CommandResult<LibraryGroupPage> {
    blocking(state, move |desktop| {
        desktop
            .catalogue()?
            .library_groups(albums, &query, limit.min(PAGE_LIMIT), offset)
            .map_err(message)
    })
    .await
}

#[tauri::command]
pub async fn listening_history(
    state: State<'_, Arc<Desktop>>,
    track_id: i64,
) -> CommandResult<ListeningSummary> {
    blocking(state, move |desktop| {
        desktop
            .catalogue()?
            .listening_summary(track_id)
            .map_err(message)
    })
    .await
}

#[tauri::command]
pub async fn cover_thumbnail(
    state: State<'_, Arc<Desktop>>,
    track_id: i64,
) -> CommandResult<Option<String>> {
    blocking(state, move |desktop| {
        tags::library_thumbnail(desktop, track_id)
    })
    .await
}

#[tauri::command]
pub fn upcoming_page(state: State<'_, Arc<Desktop>>, offset: usize, limit: usize) -> Vec<TrackRow> {
    state
        .player
        .queue_page(offset, limit.min(PAGE_LIMIT as usize))
}

#[tauri::command]
pub fn move_queued_track(
    state: State<'_, Arc<Desktop>>,
    track_id: i64,
    earlier: bool,
) -> CommandResult<()> {
    state.player.move_queued(track_id, earlier)
}
