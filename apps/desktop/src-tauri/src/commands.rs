use std::{
    collections::{HashMap, HashSet},
    error::Error,
    fmt::Display,
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use an_core::{
    Candidate, Catalogue, Classification, Registration, SavedRegion, Source, TrackDetails,
};
use serde::Serialize;
use tauri::{Emitter, Runtime, State, WebviewWindow};

use crate::player::{PlaybackState, Player};
use an_core::extraction::ExtractionRunner;

mod extraction;

mod tags;
use tags::*;
mod views;

const PAGE_LIMIT: u32 = 128;
const SCAN_PROGRESS: &str = "import-scan-progress";
type CommandResult<T> = Result<T, String>;

pub struct Desktop {
    database: PathBuf,
    imports: Mutex<Imports>,
    tag_undo: Mutex<Vec<an_core::TagChange>>,
    player: Box<dyn Player>,
    extraction: Result<ExtractionRunner, String>,
}

#[derive(Default)]
struct Imports {
    next_id: u32,
    candidates: HashMap<u32, Candidate>,
}

impl Desktop {
    pub fn open(dir: &Path, player: impl Player) -> Result<Arc<Self>, Box<dyn Error>> {
        fs::create_dir_all(dir)?;
        let database = dir.join("catalogue.sqlite3");
        Catalogue::open(&database)?;
        let extraction =
            ExtractionRunner::start_with_observer(&database, dir, crate::diagnostics::extraction)
                .map_err(message);
        Ok(Arc::new(Self {
            database,
            extraction,
            imports: Mutex::default(),
            tag_undo: Mutex::default(),
            player: Box::new(player),
        }))
    }

    fn catalogue(&self) -> CommandResult<Catalogue> {
        Catalogue::open(&self.database).map_err(message)
    }

    fn page(&self, query: &str, offset: u32, limit: u32) -> CommandResult<Page> {
        let page = self
            .catalogue()?
            .track_page(query, limit.min(PAGE_LIMIT), offset)
            .map_err(message)?;
        Ok(Page {
            rows: page.rows.iter().map(TrackRow::from).collect(),
            total: page.total,
        })
    }

    fn scan(
        &self,
        paths: Vec<PathBuf>,
        mut progress: impl FnMut(ScanProgress),
    ) -> CommandResult<Vec<ImportSource>> {
        let catalogue = self.catalogue()?;
        let source_count = paths.len();
        let mut batches = Vec::new();
        for (source_index, path) in paths.into_iter().enumerate() {
            let mut last_update = Instant::now();
            let mut update = |processed, finished| {
                progress(ScanProgress {
                    source_index,
                    source_count,
                    processed,
                    finished,
                });
            };
            update(0, false);
            let candidates = catalogue
                .scan_with_progress([&path], |processed| {
                    if last_update.elapsed() >= Duration::from_millis(80) {
                        update(processed, false);
                        last_update = Instant::now();
                    }
                })
                .map_err(message)?;
            update(candidates.len(), true);
            batches.push((path, candidates));
        }

        let mut imports = self.imports.lock().map_err(message)?;
        let count: usize = batches.iter().map(|(_, batch)| batch.len()).sum();
        let next_id = imports
            .next_id
            .checked_add(u32::try_from(count).map_err(message)?)
            .ok_or_else(|| "Too many import candidates".to_owned())?;
        let mut id = imports.next_id;
        let mut sources = Vec::new();
        for (path, batch) in batches {
            let kind = if path.is_dir() {
                SourceKind::Folder
            } else if batch
                .iter()
                .any(|candidate| matches!(candidate.source(), Source::ZipEntry { .. }))
                || path
                    .extension()
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("zip"))
            {
                SourceKind::Archive
            } else {
                SourceKind::File
            };
            let candidates = batch
                .into_iter()
                .map(|candidate| {
                    let row = ImportCandidate::new(id, &candidate);
                    if candidate.adds_source_membership()
                        || matches!(
                            candidate.classification(),
                            Classification::New
                                | Classification::AdditionalLocation { .. }
                                | Classification::LocationNeedsRefresh { .. }
                                | Classification::SameNameDifferentContent
                        )
                    {
                        imports.candidates.insert(id, candidate);
                    }
                    id += 1;
                    row
                })
                .collect();
            sources.push(ImportSource {
                name: path
                    .file_name()
                    .unwrap_or(path.as_os_str())
                    .to_string_lossy()
                    .into_owned(),
                path: path.to_string_lossy().into_owned(),
                kind,
                candidates,
            });
        }
        imports.next_id = next_id;
        Ok(sources)
    }

    fn register(&self, ids: Vec<u32>) -> CommandResult<RegisterSummary> {
        let mut imports = self.imports.lock().map_err(message)?;
        let mut seen = HashSet::new();
        let ids: Vec<_> = ids.into_iter().filter(|&id| seen.insert(id)).collect();
        let selected = ids
            .iter()
            .map(|id| {
                imports.candidates.get(id).ok_or_else(|| {
                    format!("Import candidate {id} is unavailable. Scan the source again.")
                })
            })
            .collect::<CommandResult<Vec<_>>>()?;
        let results = self.catalogue()?.register(selected).map_err(message)?;
        let mut already_present_ids = Vec::new();
        for (id, result) in ids.into_iter().zip(results.iter()) {
            imports.candidates.remove(&id);
            if matches!(result, Registration::AlreadyPresent { .. }) {
                already_present_ids.push(id);
            }
        }
        Ok(RegisterSummary {
            registered: results.len() - already_present_ids.len(),
            already_present: already_present_ids.len(),
            already_present_ids,
        })
    }
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TrackRow {
    id: i64,
    extraction_only: bool,
    title: String,
    artist: Option<String>,
    album: Option<String>,
    codec: String,
    sample_rate: Option<u32>,
    bit_depth: Option<u32>,
    pub(crate) duration_ms: Option<u64>,
}

impl From<&TrackDetails> for TrackRow {
    fn from(track: &TrackDetails) -> Self {
        Self {
            id: track.hit.track_id,
            extraction_only: track.extraction_only,
            title: track.hit.title.clone(),
            artist: track.hit.artist.clone(),
            album: track.hit.album.clone(),
            codec: track.codec.clone(),
            sample_rate: track.sample_rate,
            bit_depth: track.bit_depth,
            duration_ms: duration_ms(track.duration_samples, track.sample_rate),
        }
    }
}

#[derive(Serialize)]
pub struct Page {
    rows: Vec<TrackRow>,
    total: u64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Details {
    #[serde(flatten)]
    track: TrackRow,
    file_id: i64,
    recording_id: Option<i64>,
    release_id: Option<i64>,
    path: String,
    archive_entry: Option<String>,
    size: u64,
    channels: Option<u32>,
    duration_samples: Option<u64>,
}

impl From<&TrackDetails> for Details {
    fn from(track: &TrackDetails) -> Self {
        let source = &track.hit.source;
        Self {
            track: TrackRow::from(track),
            file_id: track.hit.file_id,
            recording_id: track.recording_id,
            release_id: track.release_id,
            path: source.path().to_string_lossy().into_owned(),
            archive_entry: match source {
                Source::File(_) => None,
                Source::ZipEntry { entry, .. } => Some(entry.clone()),
            },
            size: track.size,
            channels: track.channels,
            duration_samples: track.duration_samples,
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum SourceKind {
    File,
    Folder,
    Archive,
}

#[derive(Serialize)]
pub struct ImportSource {
    name: String,
    path: String,
    kind: SourceKind,
    candidates: Vec<ImportCandidate>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ImportCandidate {
    id: u32,
    title: String,
    path: String,
    classification: &'static str,
    reason: Option<String>,
    codec: Option<String>,
    sample_rate: Option<u32>,
    bit_depth: Option<u32>,
    duration_ms: Option<u64>,
}

impl ImportCandidate {
    fn new(id: u32, candidate: &Candidate) -> Self {
        let (classification, reason) = match candidate.classification() {
            Classification::New => ("new", None),
            Classification::Identical { .. } if candidate.adds_source_membership() => {
                ("new", Some("取り込み元に追加できます".into()))
            }
            Classification::Identical { .. } => ("identical", None),
            Classification::AdditionalLocation { .. } => {
                ("new", Some("既にある曲の別の場所".into()))
            }
            Classification::LocationNeedsRefresh { .. } => {
                ("new", Some("登録済みの置き場所を確認し直します".into()))
            }
            Classification::SameNameDifferentContent => ("same_name", None),
            Classification::Unreadable { reason } => ("unreadable", Some(reason.clone())),
        };
        let source = candidate.source();
        let audio = candidate.audio();
        Self {
            id,
            title: candidate.title(),
            path: match source {
                Source::File(path) => path.to_string_lossy().into_owned(),
                Source::ZipEntry { entry, .. } => entry.clone(),
            },
            classification,
            reason,
            codec: audio.map(|audio| audio.codec.clone()),
            sample_rate: audio.and_then(|audio| audio.sample_rate),
            bit_depth: audio.and_then(|audio| audio.bit_depth),
            duration_ms: audio
                .and_then(|audio| duration_ms(audio.duration_samples, audio.sample_rate)),
        }
    }
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct ScanProgress {
    source_index: usize,
    source_count: usize,
    processed: usize,
    finished: bool,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct ScanEvent {
    scan_id: u32,
    #[serde(flatten)]
    progress: ScanProgress,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RegisterSummary {
    registered: usize,
    already_present: usize,
    already_present_ids: Vec<u32>,
}

fn duration_ms(samples: Option<u64>, rate: Option<u32>) -> Option<u64> {
    samples?.saturating_mul(1000).checked_div(u64::from(rate?))
}

fn message(error: impl Display) -> String {
    let text = error.to_string();
    crate::diagnostics::record(crate::diagnostics::Event::CommandError, None);
    text
}

async fn blocking<T: Send + 'static>(
    state: State<'_, Arc<Desktop>>,
    work: impl FnOnce(&Desktop) -> CommandResult<T> + Send + 'static,
) -> CommandResult<T> {
    let state = Arc::clone(state.inner());
    tauri::async_runtime::spawn_blocking(move || work(&state))
        .await
        .map_err(message)?
}

#[tauri::command]
pub async fn library_track_ids(
    state: State<'_, Arc<Desktop>>,
    query: String,
    offset: u32,
    limit: u32,
) -> CommandResult<Vec<i64>> {
    blocking(state, move |desktop| {
        desktop
            .catalogue()?
            .track_ids(&query, offset, limit)
            .map_err(message)
    })
    .await
}

#[tauri::command]
pub async fn list_tracks(
    state: State<'_, Arc<Desktop>>,
    offset: u32,
    limit: u32,
) -> CommandResult<Page> {
    blocking(state, move |desktop| desktop.page("", offset, limit)).await
}

#[tauri::command]
pub async fn search_tracks(
    state: State<'_, Arc<Desktop>>,
    query: String,
    offset: u32,
    limit: u32,
) -> CommandResult<Page> {
    blocking(state, move |desktop| desktop.page(&query, offset, limit)).await
}

#[tauri::command]
pub async fn get_track_details(
    state: State<'_, Arc<Desktop>>,
    track_id: i64,
) -> CommandResult<Option<Details>> {
    blocking(state, move |desktop| {
        Ok(desktop
            .catalogue()?
            .track_details(track_id)
            .map_err(message)?
            .as_ref()
            .map(Details::from))
    })
    .await
}

#[tauri::command]
pub async fn scan_paths<R: Runtime>(
    state: State<'_, Arc<Desktop>>,
    window: WebviewWindow<R>,
    paths: Vec<PathBuf>,
    scan_id: u32,
) -> CommandResult<Vec<ImportSource>> {
    blocking(state, move |desktop| {
        desktop.scan(paths, |progress| {
            let _ = window.emit(SCAN_PROGRESS, ScanEvent { scan_id, progress });
        })
    })
    .await
}

#[tauri::command]
pub async fn register_candidates(
    state: State<'_, Arc<Desktop>>,
    ids: Vec<u32>,
) -> CommandResult<RegisterSummary> {
    blocking(state, move |desktop| desktop.register(ids)).await
}

fn playable(catalogue: &Catalogue, track_id: i64) -> CommandResult<TrackDetails> {
    catalogue
        .playable_track(track_id)
        .map_err(message)?
        .ok_or_else(|| format!("No readable location for track {track_id}"))
}

#[tauri::command]
pub async fn save_region(
    state: State<'_, Arc<Desktop>>,
    track_id: i64,
    start_sample: u64,
    end_sample: u64,
) -> CommandResult<SavedRegion> {
    blocking(state, move |desktop| {
        desktop
            .catalogue()?
            .save_region(track_id, start_sample, end_sample)
            .map_err(message)
    })
    .await
}

#[tauri::command]
pub async fn list_regions(
    state: State<'_, Arc<Desktop>>,
    track_id: i64,
) -> CommandResult<Vec<SavedRegion>> {
    blocking(state, move |desktop| {
        desktop.catalogue()?.list_regions(track_id).map_err(message)
    })
    .await
}

#[tauri::command]
pub async fn play_region(
    state: State<'_, Arc<Desktop>>,
    track_id: i64,
    region_id: i64,
) -> CommandResult<()> {
    blocking(state, move |desktop| {
        let catalogue = desktop.catalogue()?;
        let region = catalogue
            .saved_region(track_id, region_id)
            .map_err(message)?
            .ok_or_else(|| format!("Region {region_id} is unavailable for track {track_id}"))?;
        desktop
            .player
            .play_region(&playable(&catalogue, track_id)?, region)
    })
    .await
}

#[tauri::command]
pub async fn play_track(state: State<'_, Arc<Desktop>>, track_id: i64) -> CommandResult<()> {
    blocking(state, move |desktop| {
        desktop
            .player
            .play(&playable(&desktop.catalogue()?, track_id)?)
    })
    .await
}

#[tauri::command]
pub fn pause_player(state: State<'_, Arc<Desktop>>) -> CommandResult<()> {
    state.player.pause()
}

#[tauri::command]
pub fn seek_player(state: State<'_, Arc<Desktop>>, position_ms: u64) -> CommandResult<()> {
    state.player.seek(position_ms)
}

#[tauri::command]
pub async fn set_queue(state: State<'_, Arc<Desktop>>, track_ids: Vec<i64>) -> CommandResult<()> {
    blocking(state, move |desktop| {
        let catalogue = desktop.catalogue()?;
        let tracks = track_ids
            .into_iter()
            .map(|id| playable(&catalogue, id))
            .collect::<CommandResult<Vec<_>>>()?;
        desktop.player.queue(&tracks)
    })
    .await
}

#[tauri::command]
pub async fn play_view(
    state: State<'_, Arc<Desktop>>,
    track_id: i64,
    query: String,
    view: Option<an_core::LibraryView>,
    location_id: Option<i64>,
) -> CommandResult<()> {
    blocking(state, move |desktop| {
        let catalogue = desktop.catalogue()?;
        let tracks = match view {
            Some(view) => catalogue.library_view_queue_from(&view, &query, track_id, location_id),
            None => catalogue.playback_queue(&query, track_id),
        }
        .map_err(message)?;
        if tracks.first().is_none_or(|track| {
            track.hit.track_id != track_id || location_id.is_some_and(|id| track.hit.file_id != id)
        }) {
            return Err(format!("Track {track_id} is no longer in this view"));
        }
        desktop.player.play_queue(&tracks)
    })
    .await
}

#[tauri::command]
pub fn playback_state(state: State<'_, Arc<Desktop>>) -> PlaybackState {
    state.player.snapshot()
}

#[tauri::command]
pub fn resume_player(state: State<'_, Arc<Desktop>>) -> CommandResult<()> {
    state.player.resume()
}

#[tauri::command]
pub fn previous_track(state: State<'_, Arc<Desktop>>) -> CommandResult<()> {
    state.player.previous()
}

#[tauri::command]
pub fn next_track(state: State<'_, Arc<Desktop>>) -> CommandResult<()> {
    state.player.next()
}

#[tauri::command]
pub fn set_volume(state: State<'_, Arc<Desktop>>, volume: f32) -> CommandResult<()> {
    state.player.volume(volume)
}

#[tauri::command]
pub async fn enqueue_track(state: State<'_, Arc<Desktop>>, track_id: i64) -> CommandResult<()> {
    blocking(state, move |desktop| {
        desktop
            .player
            .enqueue(playable(&desktop.catalogue()?, track_id)?)
    })
    .await
}

#[tauri::command]
pub fn remove_queued_track(state: State<'_, Arc<Desktop>>, track_id: i64) -> CommandResult<()> {
    state.player.remove(track_id)
}

#[tauri::command]
pub async fn queue_preview(state: State<'_, Arc<Desktop>>) -> CommandResult<Vec<TrackRow>> {
    blocking(state, |desktop| {
        let catalogue = desktop.catalogue()?;
        let mut rows = desktop.player.preview();
        for row in &mut rows {
            if let Some(track) = catalogue.track_details(row.id).map_err(message)? {
                row.title = track.hit.title;
                row.artist = track.hit.artist;
                row.album = track.hit.album;
            }
        }
        Ok(rows)
    })
    .await
}

pub fn with_commands<R: Runtime>(builder: tauri::Builder<R>) -> tauri::Builder<R> {
    builder.invoke_handler(tauri::generate_handler![
        crate::diagnostics::build_info,
        crate::diagnostics::save_report,
        crate::diagnostics::preview_report_image,
        crate::diagnostics::ui_error,
        crate::diagnostics::open_devtools,
        list_tracks,
        library_track_ids,
        search_tracks,
        get_track_details,
        scan_paths,
        register_candidates,
        save_region,
        list_regions,
        play_region,
        play_track,
        pause_player,
        seek_player,
        set_queue,
        play_view,
        playback_state,
        resume_player,
        previous_track,
        next_track,
        set_volume,
        enqueue_track,
        remove_queued_track,
        queue_preview,
        views::library_view_page,
        views::library_groups,
        views::list_source_groups,
        views::source_group_tracks,
        views::listening_history,
        views::cover_thumbnail,
        views::upcoming_page,
        views::move_queued_track,
        tag_snapshots,
        apply_tags,
        undo_tags,
        tag_artwork,
        export_tags,
        extraction::submit_extraction,
        extraction::extraction_queue,
        extraction::set_extraction_paused,
        extraction::cancel_extraction,
        extraction::retry_extraction,
        extraction::extraction_results,
        extraction::play_extraction,
    ])
}

#[cfg(test)]
mod tests;
