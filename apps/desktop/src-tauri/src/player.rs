use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, mpsc::Receiver},
    time::{Duration, Instant},
};

use an_core::{ListenOutcome, SavedRegion, Source, TrackDetails};
use an_playback::output::Encoding;
use an_playback::{Event, Track};
use serde::Serialize;

use crate::{commands::TrackRow, diagnostics};

mod listening;
use listening::Listening;

pub const PLAYBACK_EVENT: &str = "playback-state";

/// Playback boundary. A track includes its original file or ZIP entry reference.
pub trait Player: Send + Sync + 'static {
    fn play(&self, track: &TrackDetails) -> Result<(), String>;
    fn play_region(&self, _: &TrackDetails, _: SavedRegion) -> Result<(), String> {
        Err("Saved region playback is unavailable".into())
    }
    fn play_queue(&self, tracks: &[TrackDetails]) -> Result<(), String> {
        let first = tracks.first().ok_or("The playback queue is empty")?;
        self.queue(tracks)?;
        self.play(first)
    }
    fn resume(&self) -> Result<(), String> {
        Ok(())
    }
    fn next(&self) -> Result<(), String> {
        Ok(())
    }
    fn previous(&self) -> Result<(), String> {
        Ok(())
    }
    fn volume(&self, _: f32) -> Result<(), String> {
        Ok(())
    }
    fn enqueue(&self, _: TrackDetails) -> Result<(), String> {
        Ok(())
    }
    fn remove(&self, _: i64) -> Result<(), String> {
        Ok(())
    }
    fn preview(&self) -> Vec<TrackRow> {
        Vec::new()
    }
    fn queue_page(&self, _: usize, _: usize) -> Vec<TrackRow> {
        Vec::new()
    }
    fn move_queued(&self, _: i64, _: bool) -> Result<(), String> {
        Ok(())
    }
    fn snapshot(&self) -> PlaybackState {
        PlaybackState::default()
    }
    fn pause(&self) -> Result<(), String>;
    fn seek(&self, position_ms: u64) -> Result<(), String>;
    /// Replaces the upcoming queue in its supplied order.
    fn queue(&self, tracks: &[TrackDetails]) -> Result<(), String>;
}

#[cfg(test)]
pub struct NoopPlayer;

#[cfg(test)]
impl Player for NoopPlayer {
    fn play(&self, _: &TrackDetails) -> Result<(), String> {
        Ok(())
    }

    fn pause(&self) -> Result<(), String> {
        Ok(())
    }

    fn seek(&self, _: u64) -> Result<(), String> {
        Ok(())
    }

    fn queue(&self, _: &[TrackDetails]) -> Result<(), String> {
        Ok(())
    }
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PlaybackState {
    pub track: Option<TrackRow>,
    pub playing: bool,
    pub position_ms: u64,
    pub has_previous: bool,
    pub upcoming: usize,
    pub queue_revision: u64,
    pub volume: f32,
    pub output_rate: Option<u32>,
    pub output_channels: Option<u16>,
    pub output_encoding: Option<&'static str>,
    pub history_revision: u64,
    pub underruns: u64,
    pub error: Option<String>,
}

impl Default for PlaybackState {
    fn default() -> Self {
        Self {
            track: None,
            playing: false,
            position_ms: 0,
            has_previous: false,
            upcoming: 0,
            queue_revision: 0,
            volume: 1.0,
            output_rate: None,
            output_channels: None,
            output_encoding: None,
            history_revision: 0,
            underruns: 0,
            error: None,
        }
    }
}

#[derive(Default)]
struct Queue {
    ids: Vec<i64>,
    tracks: HashMap<i64, TrackDetails>,
    region: Option<SavedRegion>,
}

impl Queue {
    fn from_tracks(tracks: Vec<TrackDetails>) -> Self {
        let ids = tracks.iter().map(|track| track.hit.track_id).collect();
        let tracks = tracks
            .into_iter()
            .map(|track| (track.hit.track_id, track))
            .collect();
        Self {
            ids,
            tracks,
            region: None,
        }
    }

    fn get(&self, index: usize) -> Option<&TrackDetails> {
        self.ids.get(index).and_then(|id| self.tracks.get(id))
    }

    fn iter(&self) -> impl Iterator<Item = &TrackDetails> {
        self.ids.iter().map(|id| &self.tracks[id])
    }
}

#[derive(Default)]
struct State {
    view: PlaybackState,
    queue: Queue,
    pending: HashMap<u64, (Queue, usize, bool)>,
    tag: u64,
    index: usize,
    last_position: Option<Instant>,
    listening: Option<Listening>,
}

impl State {
    fn save_listening(&mut self, database: Option<&Path>, outcome: ListenOutcome) {
        if let (Some(database), Some(listening)) = (database, &mut self.listening) {
            match listening.save(database, outcome) {
                Ok(()) => self.view.history_revision = self.view.history_revision.wrapping_add(1),
                Err(error) => self.view.error = Some(format!("Listening history: {error}")),
            }
        }
        if !matches!(outcome, ListenOutcome::Playing) {
            self.listening = None;
        }
    }

    fn position(&mut self, sample: u64) {
        if let Some(rate) = self
            .queue
            .get(self.index)
            .and_then(|track| track.sample_rate)
        {
            self.view.position_ms = sample
                .saturating_mul(1000)
                .checked_div(u64::from(rate))
                .unwrap_or(0);
        }
    }

    fn select(&mut self, index: usize, sample: u64) {
        self.index = index;
        self.view.track = self.queue.get(index).map(TrackRow::from);
        self.view.has_previous = self.view.track.is_some();
        self.view.upcoming = self.queue.ids.len().saturating_sub(index + 1);
        self.view.position_ms = 0;
        self.position(sample);
        self.last_position = None;
    }

    fn event(&mut self, event: Event, database: Option<&Path>) -> bool {
        match event {
            Event::QueueLoaded { tag, index, sample } => {
                let Some((queue, _, start)) = self.pending.remove(&tag) else {
                    return false;
                };
                let next_id = queue.get(index).map(|track| track.hit.track_id);
                if start {
                    self.save_listening(database, ListenOutcome::Skipped);
                } else if self
                    .listening
                    .as_ref()
                    .is_some_and(|listen| Some(listen.track_id) != next_id)
                {
                    self.save_listening(database, ListenOutcome::Interrupted);
                }
                self.queue = queue;
                self.view.queue_revision = tag;
                if start {
                    self.view.playing = false;
                }
                self.view.error = None;
                self.select(index, sample);
            }
            Event::Selected { index, sample } => {
                if index != self.index {
                    self.save_listening(database, ListenOutcome::Interrupted);
                }
                if let Some(listen) = &mut self.listening {
                    listen.reset_position(sample);
                }
                self.select(index, sample);
            }
            Event::TrackStarted { index, sample } => {
                self.select(index, sample);
                self.view.error = None;
                if index == 0 && self.queue.region.is_some() {
                    self.save_listening(database, ListenOutcome::Interrupted);
                    return true;
                }
                if let Some(track) = self.queue.get(index) {
                    if self
                        .listening
                        .as_ref()
                        .is_none_or(|listen| listen.track_id != track.hit.track_id)
                    {
                        self.save_listening(database, ListenOutcome::Interrupted);
                        self.listening = self
                            .queue
                            .get(index)
                            .map(|track| Listening::new(track, sample));
                    } else if let Some(listen) = &mut self.listening {
                        listen.reset_position(sample);
                    }
                }
            }
            Event::Position { index, sample } => {
                if index != self.index {
                    return false;
                }
                self.position(sample);
                if let Some(listen) = &mut self.listening {
                    listen.position(sample);
                    if database.is_some() && listen.needs_record() {
                        self.save_listening(database, ListenOutcome::Playing);
                        self.last_position = Some(Instant::now());
                        return true;
                    }
                }
                if self
                    .last_position
                    .is_some_and(|last| last.elapsed() < Duration::from_millis(100))
                {
                    return false;
                }
                self.last_position = Some(Instant::now());
            }
            Event::TrackEnded { index } if index == self.index => {
                if let Some(listen) = &mut self.listening {
                    listen.ended();
                }
                self.save_listening(database, ListenOutcome::Ended);
                if !(index == 0 && self.queue.region.is_some())
                    && let Some(length) = self.view.track.as_ref().and_then(|row| row.duration_ms)
                {
                    self.view.position_ms = length;
                }
            }
            Event::TrackEnded { .. } => return false,
            Event::TrackSkipped { index } if index == self.index => {
                self.save_listening(database, ListenOutcome::Skipped);
            }
            Event::TrackSkipped { .. } => return false,
            Event::QueueEnded => {
                self.save_listening(database, ListenOutcome::Interrupted);
                self.view.playing = false;
                if self.index != 0 || self.queue.region.is_none() {
                    self.view.upcoming = 0;
                }
            }
            Event::Playing(playing) => self.view.playing = playing,
            Event::Volume(volume) => self.view.volume = volume,
            Event::OutputOpened { format, encoding } => {
                self.view.output_rate = Some(format.sample_rate);
                self.view.output_channels = Some(format.channels);
                self.view.output_encoding = Some(match encoding {
                    Encoding::Float32 => "32-bit float",
                    Encoding::Pcm16 => "16-bit PCM",
                    Encoding::Pcm24 => "24-bit PCM",
                    Encoding::Pcm24In32 => "24-bit PCM (32-bit container)",
                    Encoding::Pcm32 => "32-bit PCM",
                });
            }
            Event::OutputClosed => self.clear_output(),
            Event::Underruns { count } => self.view.underruns = count,
            Event::DeviceChanged | Event::DeviceLost => {
                self.clear_output();
                self.view.playing = false;
            }
            Event::Error { error, .. } => {
                if matches!(error, an_playback::Error::Output(_)) {
                    self.clear_output();
                    self.view.playing = false;
                    self.view.error = Some(format!("WASAPI: {error}"));
                } else {
                    self.view.error = Some(error.to_string());
                }
            }
        }
        true
    }

    fn clear_output(&mut self) {
        self.view.output_rate = None;
        self.view.output_channels = None;
        self.view.output_encoding = None;
    }
}

pub struct EnginePlayer {
    engine: Option<Result<an_playback::Player, String>>,
    state: Arc<Mutex<State>>,
    events: Option<std::thread::JoinHandle<()>>,
}

impl EnginePlayer {
    pub fn new(
        engine: Result<(an_playback::Player, Receiver<Event>), an_playback::Error>,
        database: Option<PathBuf>,
        emit: impl Fn(PlaybackState) + Send + 'static,
    ) -> Self {
        let state = Arc::new(Mutex::new(State::default()));
        let mut event_thread = None;
        let engine = engine
            .and_then(|(engine, events)| {
                let state = Arc::clone(&state);
                event_thread = Some(
                    std::thread::Builder::new()
                        .name("playback-events".into())
                        .spawn(move || {
                            for event in events {
                                let (snapshot, started, stopped, error) = {
                                    if let Event::TrackStarted { index, .. } = &event {
                                        diagnostics::trace(
                                            diagnostics::Event::PlaybackTrack,
                                            i64::try_from(*index).ok(),
                                        );
                                    }
                                    let output_changed = matches!(
                                        event,
                                        Event::OutputOpened { .. } | Event::OutputClosed
                                    );
                                    if output_changed {
                                        diagnostics::trace(
                                            diagnostics::Event::PlaybackOutput,
                                            None,
                                        );
                                    }
                                    let mut state = state.lock().unwrap();
                                    let was_playing = state.view.playing;
                                    let engine_error = matches!(event, Event::Error { .. });
                                    let prior_error = state.view.error.clone();
                                    let snapshot = state
                                        .event(event, database.as_deref())
                                        .then(|| state.view.clone());
                                    let error = (engine_error || state.view.error != prior_error)
                                        .then(|| state.view.error.clone())
                                        .flatten();
                                    (
                                        snapshot,
                                        !was_playing && state.view.playing,
                                        was_playing && !state.view.playing,
                                        error,
                                    )
                                };
                                if started {
                                    diagnostics::record(diagnostics::Event::PlaybackStarted, None);
                                }
                                if stopped {
                                    diagnostics::record(diagnostics::Event::PlaybackStopped, None);
                                }
                                if error.is_some() {
                                    diagnostics::record(diagnostics::Event::PlaybackError, None);
                                }
                                if let Some(snapshot) = snapshot {
                                    emit(snapshot);
                                }
                            }
                            let mut state = state.lock().unwrap();
                            state.save_listening(database.as_deref(), ListenOutcome::Interrupted);
                            if state.view.playing {
                                diagnostics::record(diagnostics::Event::PlaybackStopped, None);
                            }
                        })?,
                );
                Ok(engine)
            })
            .map_err(|error| error.to_string());
        if let Err(error) = &engine {
            diagnostics::record(diagnostics::Event::PlaybackError, None);
            state.lock().unwrap().view.error = Some(error.clone());
        }
        Self {
            engine: Some(engine),
            state,
            events: event_thread,
        }
    }

    fn engine(&self) -> Result<&an_playback::Player, String> {
        self.engine
            .as_ref()
            .expect("engine is present until drop")
            .as_ref()
            .map_err(Clone::clone)
    }

    fn submit_queue(
        &self,
        state: &mut State,
        tracks: Vec<TrackDetails>,
        index: usize,
        start: bool,
        region: Option<SavedRegion>,
    ) -> Result<(), String> {
        let engine = self.engine()?;
        let mut sources: Vec<_> = tracks
            .iter()
            .map(|track| match &track.hit.source {
                Source::File(path) => Track::new(path),
                Source::ZipEntry {
                    archive,
                    index,
                    entry,
                } => Track::zip(archive, *index, entry),
            })
            .collect();
        let tag = state.tag.wrapping_add(1);
        if tracks.is_empty() {
            return Err("The playback queue is empty".into());
        }
        if start && let Some(region) = region {
            engine.start_region(sources.remove(0), region, tag)
        } else if start {
            engine.start_queue(sources, tag)
        } else {
            engine.replace_queue(sources, tag, index.min(tracks.len() - 1))
        }
        .map_err(|error| error.to_string())?;
        state.tag = tag;
        let mut queue = Queue::from_tracks(tracks);
        queue.region = region;
        state.pending.insert(tag, (queue, index, start));
        Ok(())
    }

    fn edit_queue(
        &self,
        edit: impl FnOnce(&mut Vec<TrackDetails>, usize) -> bool,
    ) -> Result<(), String> {
        let mut state = self.state.lock().unwrap();
        let (queue, index) = state
            .pending
            .get(&state.tag)
            .map_or((&state.queue, state.index), |(queue, index, _)| {
                (queue, *index)
            });
        let mut tracks = queue.iter().cloned().collect::<Vec<_>>();
        let region = queue.region;
        let changed = edit(&mut tracks, index + usize::from(!queue.ids.is_empty()));
        if !changed || tracks.is_empty() {
            return Ok(());
        }
        self.submit_queue(&mut state, tracks, index, false, region)
    }
}

impl Drop for EnginePlayer {
    fn drop(&mut self) {
        drop(self.engine.take());
        if let Some(events) = self.events.take() {
            let _ = events.join();
        }
    }
}

impl Player for EnginePlayer {
    fn play(&self, track: &TrackDetails) -> Result<(), String> {
        self.play_queue(std::slice::from_ref(track))
    }

    fn play_queue(&self, tracks: &[TrackDetails]) -> Result<(), String> {
        self.submit_queue(
            &mut self.state.lock().unwrap(),
            tracks.to_vec(),
            0,
            true,
            None,
        )
    }

    fn play_region(&self, track: &TrackDetails, region: SavedRegion) -> Result<(), String> {
        self.submit_queue(
            &mut self.state.lock().unwrap(),
            vec![track.clone()],
            0,
            true,
            Some(region),
        )
    }

    fn queue(&self, tracks: &[TrackDetails]) -> Result<(), String> {
        self.edit_queue(|queue, upcoming| {
            queue.truncate(upcoming);
            queue.extend_from_slice(tracks);
            true
        })
    }

    fn enqueue(&self, track: TrackDetails) -> Result<(), String> {
        self.edit_queue(move |queue, _| {
            if !queue
                .iter()
                .any(|item| item.hit.track_id == track.hit.track_id)
            {
                queue.push(track);
                return true;
            }
            false
        })
    }

    fn remove(&self, id: i64) -> Result<(), String> {
        self.edit_queue(|queue, upcoming| {
            if let Some(index) = queue
                .iter()
                .enumerate()
                .skip(upcoming)
                .find_map(|(index, track)| (track.hit.track_id == id).then_some(index))
            {
                queue.remove(index);
                return true;
            }
            false
        })
    }

    fn preview(&self) -> Vec<TrackRow> {
        self.queue_page(0, 20)
    }

    fn queue_page(&self, offset: usize, limit: usize) -> Vec<TrackRow> {
        let state = self.state.lock().unwrap();
        state
            .queue
            .iter()
            .skip((state.index + 1).saturating_add(offset))
            .take(limit)
            .map(TrackRow::from)
            .collect()
    }

    fn move_queued(&self, id: i64, earlier: bool) -> Result<(), String> {
        self.edit_queue(|queue, upcoming| {
            let Some(index) =
                (upcoming..queue.len()).find(|&index| queue[index].hit.track_id == id)
            else {
                return false;
            };
            let target = if earlier {
                index.saturating_sub(1)
            } else {
                index + 1
            };
            if !(upcoming..queue.len()).contains(&target) {
                return false;
            }
            queue.swap(index, target);
            true
        })
    }

    fn snapshot(&self) -> PlaybackState {
        self.state.lock().unwrap().view.clone()
    }

    fn pause(&self) -> Result<(), String> {
        self.engine()?.pause().map_err(|error| error.to_string())
    }

    fn resume(&self) -> Result<(), String> {
        self.engine()?.play().map_err(|error| error.to_string())
    }

    fn seek(&self, position_ms: u64) -> Result<(), String> {
        let state = self.state.lock().unwrap();
        let rate = state
            .queue
            .get(state.index)
            .and_then(|track| track.sample_rate);
        self.engine()?
            .seek_ms(position_ms, rate)
            .map_err(|error| error.to_string())
    }

    fn previous(&self) -> Result<(), String> {
        self.engine()?.previous().map_err(|error| error.to_string())
    }

    fn next(&self) -> Result<(), String> {
        self.engine()?.next().map_err(|error| error.to_string())
    }

    fn volume(&self, volume: f32) -> Result<(), String> {
        self.engine()?
            .set_volume(volume)
            .map_err(|error| error.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use an_core::{Catalogue, Registration};

    #[test]
    fn listening_counts_rendered_frames_and_keeps_skips() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("silence.wav");
        let mut wav = b"RIFF".to_vec();
        wav.extend(68u32.to_le_bytes());
        wav.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
        wav.extend(16_000u32.to_le_bytes());
        wav.extend(32_000u32.to_le_bytes());
        wav.extend(b"\x02\0\x10\0data");
        wav.extend(32u32.to_le_bytes());
        wav.extend([0; 32]);
        std::fs::write(&path, wav).unwrap();
        let database = root.path().join("catalogue.sqlite");
        let mut catalogue = Catalogue::open(&database).unwrap();
        let candidates = catalogue.scan([path]).unwrap();
        let Registration::Registered { track_id, .. } = catalogue.register(&candidates).unwrap()[0]
        else {
            panic!("silence was not registered");
        };

        for (duration, threshold, skipped_before_threshold) in [
            (8 * 16_000, 4 * 16_000, true),
            (8 * 16_000, 4 * 16_000, false),
            (600 * 16_000, 240 * 16_000, false),
        ] {
            let mut track = catalogue.playable_track(track_id).unwrap().unwrap();
            track.duration_samples = Some(duration);
            let mut state = State {
                queue: Queue::from_tracks(vec![track]),
                ..State::default()
            };
            let mut event = |event| {
                state.event(event, Some(&database));
            };
            let before = catalogue.listening_summary(track_id).unwrap().count;
            event(Event::TrackStarted {
                index: 0,
                sample: 0,
            });
            event(Event::Position {
                index: 0,
                sample: 16_000,
            });
            event(Event::Selected {
                index: 0,
                sample: threshold + 16_000,
            });
            event(Event::TrackStarted {
                index: 0,
                sample: threshold + 16_000,
            });
            assert_eq!(catalogue.listening_summary(track_id).unwrap().count, before);
            event(Event::Position {
                index: 0,
                sample: 2 * threshold - 1,
            });
            assert_eq!(catalogue.listening_summary(track_id).unwrap().count, before);
            if skipped_before_threshold {
                event(Event::TrackSkipped { index: 0 });
            } else {
                event(Event::Position {
                    index: 0,
                    sample: 2 * threshold,
                });
                assert_eq!(
                    catalogue.listening_summary(track_id).unwrap().count,
                    before + 1
                );
                event(Event::TrackEnded { index: 0 });
            }
            let summary = catalogue.listening_summary(track_id).unwrap();
            let latest = &summary.recent[0];
            assert_eq!(latest.counted, !skipped_before_threshold);
            assert_eq!(
                latest.outcome,
                if skipped_before_threshold {
                    "skipped"
                } else {
                    "ended"
                }
            );
            assert_eq!(
                latest.listened_ms,
                (threshold - u64::from(skipped_before_threshold)) / 16
            );
        }
        let summary = catalogue.listening_summary(track_id).unwrap();
        assert_eq!(summary.count, 2);
        assert_eq!(summary.recent.len(), 3);
    }
}
