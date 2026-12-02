use an_core::{LibraryGroupPage, LibraryView, ListeningSummary, Source, SourceGroupTrack};
use serde::Serialize;

use super::{
    CommandResult, Desktop, PAGE_LIMIT, Page, SourceKind, TrackRow, blocking, message, tags,
};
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

#[derive(Serialize)]
pub struct SourceGroupRow {
    id: i64,
    path: String,
    kind: SourceKind,
}

#[tauri::command]
pub async fn list_source_groups(
    state: State<'_, Arc<Desktop>>,
) -> CommandResult<Vec<SourceGroupRow>> {
    blocking(state, |desktop| {
        Ok(desktop
            .catalogue()?
            .source_groups()
            .map_err(message)?
            .into_iter()
            .map(|group| SourceGroupRow {
                id: group.id,
                path: group.path.to_string_lossy().into_owned(),
                kind: if group.is_archive {
                    SourceKind::Archive
                } else {
                    SourceKind::Folder
                },
            })
            .collect())
    })
    .await
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SourceLocation {
    file_id: i64,
    path: String,
    archive_entry: Option<String>,
    archive_index: Option<usize>,
    sub_folder: Option<String>,
    size: u64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SourceTrackRow {
    #[serde(flatten)]
    track: TrackRow,
    source_location: SourceLocation,
}

impl From<SourceGroupTrack> for SourceTrackRow {
    fn from(row: SourceGroupTrack) -> Self {
        let (archive_entry, archive_index) = match &row.track.hit.source {
            Source::File(_) => (None, None),
            Source::ZipEntry { entry, index, .. } => (Some(entry.clone()), Some(*index)),
        };
        Self {
            track: TrackRow::from(&row.track),
            source_location: SourceLocation {
                file_id: row.track.hit.file_id,
                path: row.track.hit.source.path().to_string_lossy().into_owned(),
                archive_entry,
                archive_index,
                sub_folder: row.sub_folder,
                size: row.track.size,
            },
        }
    }
}

#[derive(Serialize)]
pub struct SourceTrackPage {
    rows: Vec<SourceTrackRow>,
    total: u64,
}

#[tauri::command]
pub async fn source_group_tracks(
    state: State<'_, Arc<Desktop>>,
    group_id: i64,
    query: String,
    offset: u32,
    limit: u32,
) -> CommandResult<SourceTrackPage> {
    blocking(state, move |desktop| {
        let page = desktop
            .catalogue()?
            .source_group_tracks(group_id, &query, limit.min(PAGE_LIMIT), offset)
            .map_err(message)?;
        Ok(SourceTrackPage {
            rows: page.rows.into_iter().map(SourceTrackRow::from).collect(),
            total: page.total,
        })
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
