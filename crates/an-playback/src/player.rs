use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::{
        Arc,
        atomic::Ordering,
        mpsc::{self, Receiver, Sender},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use an_core::SavedRegion;

use crate::{
    AudioFormat, EqBand, Error, RenderStats, WasapiSink,
    decode::{Source, remap, resample::Sinc},
    dsp::Eq,
    output::{self, AudioOutput, Counters, OutputCommand, Pipe},
};

#[derive(Clone, Debug)]
pub struct Track {
    pub path: PathBuf,
    pub archive_entry: Option<(usize, String)>,
    /// Per-track loudness correction in dB, for example a ReplayGain tag value.
    pub gain_db: f32,
}

impl Track {
    pub fn zip(archive: impl Into<PathBuf>, index: usize, entry: impl Into<String>) -> Self {
        Self {
            archive_entry: Some((index, entry.into())),
            ..Self::new(archive)
        }
    }

    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            archive_entry: None,
            gain_db: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum FormatChange {
    #[default]
    Resample,
    ReopenNative,
}

#[derive(Clone, Debug)]
pub struct Settings {
    pub format_change: FormatChange,
    pub decode_ahead: Duration,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            format_change: FormatChange::Resample,
            decode_ahead: Duration::from_millis(250),
        }
    }
}

#[derive(Debug)]
pub enum Event {
    OutputOpened {
        format: AudioFormat,
        encoding: crate::output::Encoding,
    },
    OutputClosed,
    DeviceChanged,
    DeviceLost,
    TrackStarted {
        index: usize,
        sample: u64,
    },
    TrackEnded {
        index: usize,
    },
    TrackSkipped {
        index: usize,
    },
    QueueEnded,
    QueueLoaded {
        tag: u64,
        index: usize,
        sample: u64,
    },
    Selected {
        index: usize,
        sample: u64,
    },
    Playing(bool),
    Volume(f32),
    /// Sample-frame offset in the track's native rate, derived from the device clock.
    Position {
        index: usize,
        sample: u64,
    },
    Underruns {
        count: u64,
    },
    Error {
        index: Option<usize>,
        error: Error,
    },
}

enum Command {
    Load(Vec<Track>),
    Start(Vec<Track>, u64, Option<SavedRegion>),
    Replace(Vec<Track>, u64, usize),
    Play,
    Pause,
    Stop,
    Seek(u64),
    SeekTime(u64, Option<u32>),
    Next,
    Previous,
    Volume(f32),
    Gain(f32),
    Eq(Vec<EqBand>),
}

/// Owns the decoder and output threads. Transport methods enqueue commands.
/// The receiver returned by the constructor delivers asynchronous playback events.
pub struct Player {
    commands: Option<Sender<Command>>,
    stats: Arc<Counters>,
    decoder: Option<JoinHandle<()>>,
    output: Option<JoinHandle<()>>,
}

impl Player {
    pub fn new(settings: Settings) -> Result<(Self, Receiver<Event>), Error> {
        Self::with_output(settings, WasapiSink::default())
    }

    pub fn with_output(
        settings: Settings,
        output: impl AudioOutput,
    ) -> Result<(Self, Receiver<Event>), Error> {
        if settings.decode_ahead.is_zero() || settings.decode_ahead > Duration::from_secs(5) {
            return Err(Error::Invalid("decode-ahead must be in (0, 5 s]"));
        }
        let (commands, incoming) = mpsc::channel();
        let (outputs, output_commands) = mpsc::channel();
        let (events, receiver) = mpsc::channel();
        let stats = Arc::new(Counters::default());
        let render_stats = stats.clone();
        let decoder_stats = stats.clone();
        let output = thread::Builder::new()
            .name("audio-output".into())
            .spawn(move || output::run(output, output_commands, render_stats))?;
        let decoder = thread::Builder::new()
            .name("audio-decode".into())
            .spawn(move || Worker::new(settings, outputs, events, decoder_stats).run(incoming))?;
        Ok((
            Self {
                commands: Some(commands),
                stats,
                decoder: Some(decoder),
                output: Some(output),
            },
            receiver,
        ))
    }

    pub fn load_queue(&self, tracks: Vec<Track>) -> Result<(), Error> {
        tracks
            .iter()
            .try_for_each(|track| validate_gain(track.gain_db))?;
        self.send(Command::Load(tracks))
    }

    /// Load and start a queue together. The tag links subsequent events to it.
    pub fn start_queue(&self, tracks: Vec<Track>, tag: u64) -> Result<(), Error> {
        tracks
            .iter()
            .try_for_each(|track| validate_gain(track.gain_db))?;
        self.send(Command::Start(tracks, tag, None))
    }

    /// Audition a saved half-open native sample range as a single-item queue.
    pub fn start_region(&self, track: Track, region: SavedRegion, tag: u64) -> Result<(), Error> {
        validate_gain(track.gain_db)?;
        if region.start_sample >= region.end_sample || region.sample_rate == 0 {
            return Err(Error::Invalid("invalid saved region"));
        }
        self.send(Command::Start(vec![track], tag, Some(region)))
    }

    /// Replace the queue while keeping the selected item and its position.
    pub fn replace_queue(&self, tracks: Vec<Track>, tag: u64, index: usize) -> Result<(), Error> {
        tracks
            .iter()
            .try_for_each(|track| validate_gain(track.gain_db))?;
        if index >= tracks.len() {
            return Err(Error::Invalid("replacement queue index is out of bounds"));
        }
        self.send(Command::Replace(tracks, tag, index))
    }

    pub fn seek_ms(&self, millis: u64, fallback_rate: Option<u32>) -> Result<(), Error> {
        self.send(Command::SeekTime(millis, fallback_rate))
    }

    pub fn play(&self) -> Result<(), Error> {
        self.send(Command::Play)
    }

    pub fn pause(&self) -> Result<(), Error> {
        self.send(Command::Pause)
    }

    pub fn stop(&self) -> Result<(), Error> {
        self.send(Command::Stop)
    }

    /// Seek within the selected track, in native sample frames excluding codec trim.
    pub fn seek(&self, sample: u64) -> Result<(), Error> {
        self.send(Command::Seek(sample))
    }

    pub fn next(&self) -> Result<(), Error> {
        self.send(Command::Next)
    }

    pub fn previous(&self) -> Result<(), Error> {
        self.send(Command::Previous)
    }

    /// Set linear volume in [0, 1]. Changes apply as new samples are decoded.
    pub fn set_volume(&self, linear: f32) -> Result<(), Error> {
        if !(0.0..=1.0).contains(&linear) {
            return Err(Error::Invalid("volume must be in [0, 1]"));
        }
        self.send(Command::Volume(linear))
    }

    /// Set global gain in dB, added to the track's gain. Takes effect on newly decoded samples.
    pub fn set_gain(&self, db: f32) -> Result<(), Error> {
        validate_gain(db)?;
        self.send(Command::Gain(db))
    }

    pub fn set_eq(&self, bands: Vec<EqBand>) -> Result<(), Error> {
        bands.iter().try_for_each(|band| band.validate())?;
        self.send(Command::Eq(bands))
    }

    pub fn stats(&self) -> RenderStats {
        self.stats.snapshot()
    }

    fn send(&self, cmd: Command) -> Result<(), Error> {
        self.commands
            .as_ref()
            .ok_or(Error::Closed)?
            .send(cmd)
            .map_err(|_| Error::Closed)
    }
}

impl Drop for Player {
    fn drop(&mut self) {
        self.commands.take();
        if let Some(decoder) = self.decoder.take() {
            let _ = decoder.join();
        }
        if let Some(output) = self.output.take() {
            let _ = output.join();
        }
    }
}

fn validate_gain(db: f32) -> Result<(), Error> {
    if !(-120.0..=60.0).contains(&db) {
        return Err(Error::Invalid("gain must be in [-120, 60] dB"));
    }
    Ok(())
}

struct Worker {
    settings: Settings,
    output: Sender<OutputCommand>,
    events: Sender<Event>,
    stats: Arc<Counters>,
    reported_underruns: u64,
    queue: Vec<Track>,
    // A region audition replaces the queue and bounds its first item.
    region: Option<SavedRegion>,
    index: usize,
    sample: u64,
    source_rate: Option<u32>,
    playing: bool,
    ended: bool,
    open_at: Instant,
    prepared: Option<(usize, Result<Source, Error>)>,
    pipeline: Option<Pipeline>,
    volume: f32,
    gain: f32,
    bands: Vec<EqBand>,
    eq_revision: u64,
}

impl Worker {
    fn new(
        settings: Settings,
        output: Sender<OutputCommand>,
        events: Sender<Event>,
        stats: Arc<Counters>,
    ) -> Self {
        Self {
            settings,
            output,
            events,
            stats,
            reported_underruns: 0,
            queue: Vec::new(),
            region: None,
            index: 0,
            sample: 0,
            source_rate: None,
            playing: false,
            ended: false,
            open_at: Instant::now(),
            prepared: None,
            pipeline: None,
            volume: 1.0,
            gain: 0.0,
            bands: Vec::new(),
            eq_revision: 0,
        }
    }

    fn run(mut self, commands: Receiver<Command>) {
        loop {
            self.report();
            match commands.try_recv() {
                Ok(command) => {
                    self.command(command);
                    continue;
                }
                Err(mpsc::TryRecvError::Disconnected) => return,
                Err(mpsc::TryRecvError::Empty) => {}
            }
            if !self.step() {
                match commands.recv_timeout(Duration::from_millis(2)) {
                    Ok(command) => {
                        self.report();
                        self.command(command);
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => return,
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                }
            }
        }
    }

    fn command(&mut self, command: Command) {
        match command {
            Command::Load(queue) => {
                self.region = None;
                self.reset(0, 0);
                self.queue = queue;
                self.playing = false;
            }
            Command::Start(queue, tag, region) => {
                self.region = region;
                let sample = self.region_at(0).map_or(0, |region| region.start_sample);
                self.reset(0, sample);
                self.source_rate = region.map(|region| region.sample_rate);
                self.queue = queue;
                self.playing = true;
                let _ = self.events.send(Event::QueueLoaded {
                    tag,
                    index: 0,
                    sample,
                });
            }
            Command::Replace(queue, tag, index) => {
                if !self
                    .queue
                    .first()
                    .zip(queue.first())
                    .is_some_and(|(old, new)| {
                        old.path == new.path && old.archive_entry == new.archive_entry
                    })
                {
                    self.region = None;
                }
                let (index, sample, rate) = self
                    .queue
                    .get(self.index)
                    .and_then(|active| {
                        queue.iter().position(|track| {
                            track.path == active.path && track.archive_entry == active.archive_entry
                        })
                    })
                    .map_or((index, 0, None), |index| {
                        (index, self.sample, self.source_rate)
                    });
                let sample = self.clamp_sample(index, sample);
                self.reset(index, sample);
                self.source_rate = rate;
                self.queue = queue;
                let _ = self.events.send(Event::QueueLoaded { tag, index, sample });
            }
            Command::Play => {
                if self.ended
                    || self
                        .region_at(self.index)
                        .is_some_and(|region| self.sample == region.end_sample)
                {
                    self.select(0, 0, None);
                }
                if !self.queue.is_empty() {
                    self.set_playing(true);
                }
            }
            Command::Pause => self.set_playing(false),
            Command::Stop => {
                self.reset(0, self.clamp_sample(0, 0));
                self.playing = false;
            }
            Command::Seek(sample) => self.select(self.index, sample, self.source_rate),
            Command::SeekTime(ms, fallback_rate) => {
                if let Some(rate) = self.source_rate.or(fallback_rate).filter(|rate| *rate > 0) {
                    self.select(
                        self.index,
                        ms.saturating_mul(u64::from(rate)) / 1000,
                        Some(rate),
                    );
                }
            }
            Command::Next if self.index + 1 < self.queue.len() => {
                let _ = self.events.send(Event::TrackSkipped { index: self.index });
                self.select(self.index + 1, 0, None);
            }
            Command::Previous => {
                if !self.ended && !self.queue.is_empty() {
                    let _ = self.events.send(Event::TrackSkipped { index: self.index });
                }
                self.select(self.index.saturating_sub(1), 0, None);
            }
            Command::Volume(volume) => {
                self.volume = volume;
                let _ = self.events.send(Event::Volume(volume));
            }
            Command::Gain(gain) => self.gain = gain,
            Command::Eq(bands) => {
                self.bands = bands;
                self.eq_revision = self.eq_revision.wrapping_add(1);
            }
            Command::Next => {}
        }
    }

    fn set_playing(&mut self, playing: bool) {
        self.playing = playing;
        if !playing || self.pipeline.is_some() {
            let _ = self.events.send(Event::Playing(playing));
        }
        if let Some(pipeline) = &self.pipeline {
            pipeline
                .pipe
                .state
                .playing
                .store(playing, Ordering::Release);
        }
    }

    fn select(&mut self, index: usize, sample: u64, rate: Option<u32>) {
        let sample = self.clamp_sample(index, sample);
        self.reset(index, sample);
        self.source_rate = self
            .region_at(index)
            .map(|region| region.sample_rate)
            .or(rate);
        let _ = self.events.send(Event::Selected { index, sample });
    }

    fn region_at(&self, index: usize) -> Option<SavedRegion> {
        self.region.filter(|_| index == 0)
    }

    fn clamp_sample(&self, index: usize, sample: u64) -> u64 {
        self.region_at(index).map_or(sample, |region| {
            sample.clamp(region.start_sample, region.end_sample)
        })
    }

    fn reset(&mut self, index: usize, sample: u64) {
        self.close();
        self.prepared = None;
        self.index = index;
        self.sample = sample;
        self.source_rate = None;
        self.ended = false;
        self.open_at = Instant::now();
    }

    fn close(&mut self) {
        if self.pipeline.take().is_some() {
            let _ = self.output.send(OutputCommand::Close);
            let _ = self.events.send(Event::OutputClosed);
        }
    }

    fn report(&mut self) {
        let count = self.stats.underruns.load(Ordering::Relaxed);
        if count != self.reported_underruns {
            self.reported_underruns = count;
            let _ = self.events.send(Event::Underruns { count });
        }
        if let Some(pipeline) = &mut self.pipeline {
            let played = pipeline.pipe.state.played.load(Ordering::Acquire);
            while let Some(span) = pipeline.spans.front_mut() {
                if played <= span.first {
                    if span.end.is_some_and(|end| end.frame == span.first) {
                        pipeline.spans.pop_front();
                        continue;
                    }
                    break;
                }
                self.index = span.index;
                self.source_rate = Some(span.source_rate);
                let ended = span.end.is_some_and(|end| played >= end.frame);
                self.sample = if let Some(SpanEnd {
                    sample: Some(sample),
                    ..
                }) = span.end
                    && ended
                {
                    sample
                } else {
                    let frames = played.min(span.end.map_or(played, |end| end.frame)) - span.first;
                    span.start
                        + (u128::from(frames) * u128::from(span.source_rate)
                            / u128::from(pipeline.pipe.format.sample_rate))
                            as u64
                };
                if span.last_sample.is_none() {
                    let _ = self.events.send(Event::TrackStarted {
                        index: span.index,
                        sample: span.start,
                    });
                    if self.playing {
                        let _ = self.events.send(Event::Playing(true));
                    }
                }
                if span.last_sample != Some(self.sample) {
                    span.last_sample = Some(self.sample);
                    let _ = self.events.send(Event::Position {
                        index: span.index,
                        sample: self.sample,
                    });
                }
                if ended {
                    let _ = self.events.send(Event::TrackEnded { index: span.index });
                    pipeline.spans.pop_front();
                } else {
                    break;
                }
            }
        }
    }

    fn source(&mut self, index: usize, sample: u64) -> Result<Source, Error> {
        if let Some((prepared, source)) = self.prepared.take()
            && prepared == index
            && sample == 0
        {
            return source;
        }
        let region = self.region_at(index);
        let source = Source::open(
            &self.queue[index],
            sample,
            region.as_ref().map(|region| &region.content_hash),
        )?;
        if let Some(region) = region
            && (source.start != sample || source.format.sample_rate != region.sample_rate)
        {
            return Err(Error::Invalid(
                "audio no longer matches the saved sample range",
            ));
        }
        Ok(source)
    }

    fn error(&self, index: usize, error: Error) {
        let _ = self.events.send(Event::Error {
            index: Some(index),
            error,
        });
    }

    fn step(&mut self) -> bool {
        if let Some(pipeline) = &self.pipeline {
            if let Ok(error) = pipeline.pipe.failure.try_recv() {
                self.report();
                self.close();
                self.prepared = None;
                match error {
                    Error::DeviceChanged => {
                        let _ = self.events.send(Event::DeviceChanged);
                    }
                    Error::DeviceLost(_) => {
                        let _ = self.events.send(Event::DeviceLost);
                        self.error(self.index, error);
                    }
                    _ => {
                        self.error(self.index, error);
                        self.set_playing(false);
                    }
                }
                self.open_at = Instant::now() + Duration::from_millis(200);
                return true;
            }
            if pipeline.pipe.state.drained.load(Ordering::Acquire) {
                let next = pipeline.next;
                self.report();
                self.close();
                if next == 1 && self.region.is_some() {
                    self.finish();
                    return true;
                }
                self.index = next.min(self.queue.len().saturating_sub(1));
                self.sample = 0;
                if next == self.queue.len() {
                    self.finish();
                }
                return true;
            }
        }
        if !self.playing || self.queue.is_empty() {
            return false;
        }
        if self.pipeline.is_none() {
            if Instant::now() < self.open_at {
                return false;
            }
            if self
                .region_at(self.index)
                .is_some_and(|region| self.sample == region.end_sample)
            {
                self.finish();
                return true;
            }
            return self.open();
        }
        self.feed()
    }

    fn finish(&mut self) {
        self.playing = false;
        self.ended = true;
        let _ = self.events.send(Event::QueueEnded);
    }

    fn open(&mut self) -> bool {
        let source = match self.source(self.index, self.sample) {
            Ok(source) => source,
            Err(error) => {
                self.error(self.index, error);
                if self.region_at(self.index).is_none() && self.index + 1 < self.queue.len() {
                    self.index += 1;
                    self.sample = 0;
                } else {
                    self.finish();
                }
                return true;
            }
        };
        self.sample = source.start;
        let requested = source.format;
        self.source_rate = Some(requested.sample_rate);
        let (reply, answer) = mpsc::channel();
        let result = self
            .output
            .send(OutputCommand::Open(
                requested,
                self.settings.decode_ahead,
                reply,
            ))
            .map_err(|_| Error::Closed)
            .and_then(|_| answer.recv().map_err(|_| Error::Closed))
            .and_then(|pipe| pipe);
        match result {
            Ok(pipe)
                if self.settings.format_change == FormatChange::ReopenNative
                    && pipe.format != requested =>
            {
                let _ = self.output.send(OutputCommand::Close);
                self.error(
                    self.index,
                    Error::Output("endpoint cannot open the native format".into()),
                );
                self.set_playing(false);
            }
            Ok(pipe) => {
                let _ = self.events.send(Event::OutputOpened {
                    format: pipe.format,
                    encoding: pipe.encoding,
                });
                pipe.state.playing.store(true, Ordering::Release);
                let mut pipeline = Pipeline::new(pipe, requested);
                pipeline.add(
                    source,
                    self.index,
                    self.region_at(self.index).map(|r| r.end_sample),
                );
                self.pipeline = Some(pipeline);
            }
            Err(error) => {
                let retry = match error {
                    Error::DeviceChanged => {
                        let _ = self.events.send(Event::DeviceChanged);
                        true
                    }
                    Error::DeviceLost(_) => {
                        let _ = self.events.send(Event::DeviceLost);
                        self.error(self.index, error);
                        true
                    }
                    _ => {
                        self.error(self.index, error);
                        false
                    }
                };
                if !retry {
                    self.set_playing(false);
                }
                if retry {
                    self.open_at = Instant::now() + Duration::from_millis(500);
                }
            }
        }
        true
    }

    fn feed(&mut self) -> bool {
        let region = self.region;
        let pipeline = self.pipeline.as_mut().expect("pipeline exists");
        if pipeline.pipe.state.eof.load(Ordering::Relaxed) {
            return false;
        }
        if pipeline.offset < pipeline.pending.len() {
            if pipeline.push() {
                return true;
            }
            if self.prepared.is_none()
                && pipeline.next < self.queue.len()
                && !(pipeline.next == 1 && region.is_some())
            {
                let next = pipeline.next;
                self.prepared = Some((next, Source::open(&self.queue[next], 0, None)));
                return true;
            }
            return false;
        }
        if let Some(track) = &mut pipeline.track {
            let index = track.index;
            let gain = self.volume * 10.0_f32.powf((self.gain + self.queue[index].gain_db) / 20.0);
            let result = track.read(gain, &self.bands, self.eq_revision);
            match result {
                Ok(samples) => {
                    if track.source_eof {
                        let sample = track.source.start + track.source_frames;
                        let remaining = samples.len() / usize::from(track.target.channels);
                        // Publish the native end before these final frames enter the ring.
                        pipeline.spans.back_mut().expect("current track span").end =
                            Some(SpanEnd {
                                frame: pipeline.written + remaining as u64,
                                sample: Some(sample),
                            });
                        pipeline.track = None;
                    }
                    pipeline
                        .pipe
                        .encoding
                        .encode(&samples, &mut pipeline.pending);
                    pipeline.offset = 0;
                }
                Err(error) => {
                    pipeline.track = None;
                    pipeline.spans.back_mut().expect("current track span").end = Some(SpanEnd {
                        frame: pipeline.written,
                        sample: None,
                    });
                    self.error(index, error);
                }
            }
            return true;
        }
        let next = pipeline.next;
        if next == self.queue.len() || (next == 1 && region.is_some()) {
            pipeline.pipe.state.eof.store(true, Ordering::Release);
            return false;
        }
        match self.source(next, 0) {
            Ok(source) => {
                let pipeline = self.pipeline.as_mut().expect("pipeline exists");
                if self.settings.format_change == FormatChange::ReopenNative
                    && source.format != pipeline.requested
                {
                    self.prepared = Some((next, Ok(source)));
                    pipeline.pipe.state.eof.store(true, Ordering::Release);
                } else {
                    pipeline.add(source, next, None);
                }
            }
            Err(error) => {
                self.pipeline.as_mut().expect("pipeline exists").next += 1;
                self.error(next, error);
            }
        }
        true
    }
}

struct Span {
    index: usize,
    start: u64,
    first: u64,
    end: Option<SpanEnd>,
    source_rate: u32,
    last_sample: Option<u64>,
}

#[derive(Clone, Copy)]
struct SpanEnd {
    frame: u64,
    sample: Option<u64>,
}

struct Pipeline {
    pipe: Pipe,
    requested: AudioFormat,
    track: Option<PreparedTrack>,
    next: usize,
    pending: Vec<u8>,
    offset: usize,
    written: u64,
    spans: VecDeque<Span>,
}

impl Pipeline {
    fn new(pipe: Pipe, requested: AudioFormat) -> Self {
        Self {
            pipe,
            requested,
            track: None,
            next: 0,
            pending: Vec::new(),
            offset: 0,
            written: 0,
            spans: VecDeque::new(),
        }
    }

    fn add(&mut self, source: Source, index: usize, end_sample: Option<u64>) {
        self.spans.push_back(Span {
            index,
            start: source.start,
            first: self.written,
            end: None,
            source_rate: source.format.sample_rate,
            last_sample: None,
        });
        self.next = index + 1;
        self.track = Some(PreparedTrack::new(
            source,
            index,
            self.pipe.format,
            end_sample,
        ));
    }

    fn push(&mut self) -> bool {
        let bytes_per_frame = usize::from(self.pipe.format.channels) * self.pipe.encoding.bytes();
        let count = self.pipe.ring.slots().min(self.pending.len() - self.offset);
        let count = count / bytes_per_frame * bytes_per_frame;
        if count == 0 {
            return false;
        }
        self.pipe
            .ring
            .push_entire_slice(&self.pending[self.offset..][..count])
            .expect("only the producer can use ring space");
        self.offset += count;
        self.written += (count / bytes_per_frame) as u64;
        true
    }
}

struct PreparedTrack {
    source: Source,
    index: usize,
    target: AudioFormat,
    resampler: Option<Sinc>,
    source_eof: bool,
    source_frames: u64,
    end_sample: Option<u64>,
    eq: Eq,
    eq_revision: Option<u64>,
}

impl PreparedTrack {
    fn new(source: Source, index: usize, target: AudioFormat, end_sample: Option<u64>) -> Self {
        let resampler = (source.format.sample_rate != target.sample_rate).then(|| {
            Sinc::new(
                source.format.sample_rate,
                target.sample_rate,
                usize::from(target.channels),
            )
        });
        Self {
            source,
            index,
            target,
            resampler,
            source_eof: false,
            source_frames: 0,
            end_sample,
            eq: Eq::new(&[], 1, 1),
            eq_revision: None,
        }
    }

    fn read(&mut self, gain: f32, bands: &[EqBand], revision: u64) -> Result<Vec<f32>, Error> {
        let source = self.source.read()?;
        let source_channels = usize::from(self.source.format.channels);
        self.source_eof = source.is_none();
        let mut source = source.unwrap_or_default();
        let mut frames = (source.len() / source_channels) as u64;
        if let Some(end) = self.end_sample {
            if self.source_eof {
                return Err(Error::Invalid("audio ended before the saved range"));
            }
            let remaining = end - self.source.start - self.source_frames;
            if frames >= remaining {
                frames = remaining;
                source.truncate(frames as usize * source_channels);
                self.source_eof = true;
            }
        }
        self.source_frames += frames;
        let channels = usize::from(self.target.channels);
        let input = remap(source, source_channels, channels);
        let mut pcm = match &mut self.resampler {
            Some(sinc) => sinc.push(&input, self.source_eof),
            None => input,
        };
        if self.eq_revision != Some(revision) {
            self.eq = Eq::new(bands, self.target.sample_rate, channels);
            self.eq_revision = Some(revision);
        }
        self.eq.apply(&mut pcm);
        if gain != 1.0 {
            pcm.iter_mut().for_each(|sample| *sample *= gain);
        }
        Ok(pcm)
    }
}
