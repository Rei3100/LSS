use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{self, Receiver, Sender, TryRecvError},
    },
    thread,
    time::{Duration, Instant},
};

use rtrb::{Consumer, Producer, RingBuffer};

use crate::Error;

#[cfg(windows)]
#[path = "wasapi_output.rs"]
mod wasapi_output;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AudioFormat {
    pub sample_rate: u32,
    pub channels: u16,
}

impl AudioFormat {
    pub(crate) fn validate(self) -> Result<Self, Error> {
        if self.sample_rate == 0 || !(1..=32).contains(&self.channels) {
            return Err(Error::Invalid("invalid audio sample rate or channel count"));
        }
        Ok(self)
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum WasapiMode {
    #[default]
    Shared,
    Exclusive,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct WasapiSink {
    pub mode: WasapiMode,
}

#[cfg(not(windows))]
impl AudioOutput for WasapiSink {
    fn open(&mut self, _: AudioFormat) -> Result<Box<dyn OutputStream>, Error> {
        Err(Error::Output("WASAPI is available only on Windows".into()))
    }
}

/// Interleaved little-endian endpoint samples. Integer PCM is encoded by the decoder
/// thread for exclusive devices that do not accept float.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Encoding {
    #[default]
    Float32,
    Pcm16,
    Pcm24,
    Pcm24In32,
    Pcm32,
}

impl Encoding {
    pub(crate) fn bytes(self) -> usize {
        match self {
            Self::Pcm16 => 2,
            Self::Pcm24 => 3,
            _ => 4,
        }
    }

    pub(crate) fn encode(self, samples: &[f32], out: &mut Vec<u8>) {
        out.clear();
        out.reserve(samples.len() * self.bytes());
        if self == Self::Float32 && cfg!(target_endian = "little") {
            // f32 has no padding and the borrowed byte slice has no stricter alignment.
            let bytes = unsafe {
                std::slice::from_raw_parts(samples.as_ptr().cast(), std::mem::size_of_val(samples))
            };
            out.extend_from_slice(bytes);
            return;
        }
        for &sample in samples {
            let pcm = |bits| {
                let limit = f64::from(1_u32 << (bits - 1));
                (f64::from(sample) * limit)
                    .round()
                    .clamp(-limit, limit - 1.0) as i32
            };
            match self {
                Self::Float32 => out.extend_from_slice(&sample.to_le_bytes()),
                Self::Pcm16 => out.extend_from_slice(&(pcm(16) as i16).to_le_bytes()),
                Self::Pcm24 => out.extend_from_slice(&pcm(24).to_le_bytes()[..3]),
                Self::Pcm24In32 => out.extend_from_slice(&(pcm(24) << 8).to_le_bytes()),
                Self::Pcm32 => out.extend_from_slice(&pcm(32).to_le_bytes()),
            }
        }
    }
}

/// A factory called on the output thread. Endpoint handles stay on that thread.
pub trait AudioOutput: Send + 'static {
    fn open(&mut self, preferred: AudioFormat) -> Result<Box<dyn OutputStream>, Error>;
}

#[derive(Clone, Copy, Debug)]
pub struct RenderTick {
    /// Frames elapsed on the stream's device clock since its first start.
    pub device_frame: u64,
    pub available_frames: usize,
}

/// A stream begins stopped, accepts a prefill, and preserves queued frames on pause.
/// Implementations should honor the wait timeout so transport controls stay responsive.
pub trait OutputStream {
    fn format(&self) -> AudioFormat;
    fn encoding(&self) -> Encoding {
        Encoding::Float32
    }
    fn buffer_frames(&self) -> usize;
    fn period(&self) -> Duration;
    fn start(&mut self) -> Result<(), Error>;
    fn pause(&mut self) -> Result<(), Error>;
    fn wait(&mut self, timeout: Duration) -> Result<Option<RenderTick>, Error>;
    /// Call fill once with a writable buffer of exactly frames * channels * bytes per sample.
    fn submit(&mut self, frames: usize, fill: &mut dyn FnMut(&mut [u8])) -> Result<(), Error>;
    fn check_device(&self) -> Result<(), Error> {
        Ok(())
    }
}

/// Timer-driven output that discards its samples. A fixed format forces conversion.
#[derive(Clone, Copy, Debug)]
pub struct NullSink {
    pub fixed_format: Option<AudioFormat>,
    pub period: Duration,
}

impl Default for NullSink {
    fn default() -> Self {
        Self {
            fixed_format: None,
            period: Duration::from_millis(5),
        }
    }
}

impl AudioOutput for NullSink {
    fn open(&mut self, preferred: AudioFormat) -> Result<Box<dyn OutputStream>, Error> {
        let format = self.fixed_format.unwrap_or(preferred).validate()?;
        if self.period.is_zero() || self.period > Duration::from_secs(1) {
            return Err(Error::Invalid("NullSink period must be in (0, 1 s]"));
        }
        let frames = (self.period.as_secs_f64() * f64::from(format.sample_rate))
            .round()
            .max(1.0) as usize;
        let period = Duration::from_secs_f64(frames as f64 / f64::from(format.sample_rate));
        Ok(Box::new(NullStream {
            format,
            frames,
            period,
            buffer: vec![0; frames * usize::from(format.channels) * 4],
            next_tick: Instant::now(),
            device_frame: 0,
        }))
    }
}

struct NullStream {
    format: AudioFormat,
    frames: usize,
    period: Duration,
    buffer: Vec<u8>,
    next_tick: Instant,
    device_frame: u64,
}

impl OutputStream for NullStream {
    fn format(&self) -> AudioFormat {
        self.format
    }

    fn buffer_frames(&self) -> usize {
        self.frames
    }

    fn period(&self) -> Duration {
        self.period
    }

    fn start(&mut self) -> Result<(), Error> {
        self.next_tick = Instant::now() + self.period;
        Ok(())
    }

    fn pause(&mut self) -> Result<(), Error> {
        Ok(())
    }

    fn wait(&mut self, timeout: Duration) -> Result<Option<RenderTick>, Error> {
        let until = self.next_tick.saturating_duration_since(Instant::now());
        if !until.is_zero() {
            thread::sleep(until.min(timeout));
        }
        let now = Instant::now();
        if now < self.next_tick {
            return Ok(None);
        }
        // The simulated device clock continues even if the consumer misses a callback.
        let periods = 1 + (now - self.next_tick).as_nanos() / self.period.as_nanos();
        let periods = u32::try_from(periods).unwrap_or(u32::MAX);
        self.next_tick += self.period * periods;
        self.device_frame += self.frames as u64 * u64::from(periods);
        Ok(Some(RenderTick {
            device_frame: self.device_frame,
            available_frames: self.frames,
        }))
    }

    fn submit(&mut self, frames: usize, fill: &mut dyn FnMut(&mut [u8])) -> Result<(), Error> {
        fill(&mut self.buffer[..frames * usize::from(self.format.channels) * 4]);
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RenderStats {
    pub callbacks: u64,
    pub late_callbacks: u64,
    pub max_callback_lateness: Duration,
    pub zero_padded_callbacks: u64,
    pub zero_padded_frames: u64,
    pub underruns: u64,
}

#[derive(Default)]
pub(crate) struct Counters {
    callbacks: AtomicU64,
    late_callbacks: AtomicU64,
    late_nanos: AtomicU64,
    padded_callbacks: AtomicU64,
    padded_frames: AtomicU64,
    pub underruns: AtomicU64,
}

impl Counters {
    pub(crate) fn snapshot(&self) -> RenderStats {
        RenderStats {
            callbacks: self.callbacks.load(Ordering::Relaxed),
            late_callbacks: self.late_callbacks.load(Ordering::Relaxed),
            max_callback_lateness: Duration::from_nanos(self.late_nanos.load(Ordering::Relaxed)),
            zero_padded_callbacks: self.padded_callbacks.load(Ordering::Relaxed),
            zero_padded_frames: self.padded_frames.load(Ordering::Relaxed),
            underruns: self.underruns.load(Ordering::Relaxed),
        }
    }

    fn callback(&self, lateness: Duration) {
        self.callbacks.fetch_add(1, Ordering::Relaxed);
        if !lateness.is_zero() {
            self.late_callbacks.fetch_add(1, Ordering::Relaxed);
            self.late_nanos
                .fetch_max(lateness.as_nanos() as u64, Ordering::Relaxed);
        }
    }

    fn padded(&self, frames: usize, eof: bool) {
        self.padded_callbacks.fetch_add(1, Ordering::Relaxed);
        self.padded_frames
            .fetch_add(frames as u64, Ordering::Relaxed);
        if !eof {
            self.underrun();
        }
    }

    fn underrun(&self) {
        self.underruns.fetch_add(1, Ordering::Relaxed);
    }
}

#[derive(Default)]
pub(crate) struct StreamState {
    pub playing: AtomicBool,
    pub eof: AtomicBool,
    pub drained: AtomicBool,
    pub played: AtomicU64,
}

pub(crate) struct Pipe {
    pub format: AudioFormat,
    pub encoding: Encoding,
    pub ring: Producer<u8>,
    pub state: Arc<StreamState>,
    pub failure: Receiver<Error>,
}

pub(crate) enum OutputCommand {
    Open(AudioFormat, Duration, Sender<Result<Pipe, Error>>),
    Close,
}

pub(crate) fn run(
    mut output: impl AudioOutput,
    commands: Receiver<OutputCommand>,
    stats: Arc<Counters>,
) {
    let mut next = None;
    loop {
        let command = match next.take().or_else(|| commands.recv().ok()) {
            Some(command) => command,
            None => return,
        };
        let OutputCommand::Open(preferred, buffer, reply) = command else {
            continue;
        };
        let mut stream = match output.open(preferred) {
            Ok(stream) => stream,
            Err(err) => {
                let _ = reply.send(Err(err));
                continue;
            }
        };
        let format = match stream.format().validate() {
            Ok(format) if stream.buffer_frames() != 0 && !stream.period().is_zero() => format,
            _ => {
                let _ = reply.send(Err(Error::Invalid(
                    "invalid output format, period or buffer",
                )));
                continue;
            }
        };
        let encoding = stream.encoding();
        let bytes_per_frame = usize::from(format.channels) * encoding.bytes();
        let buffer_frames = stream.buffer_frames();
        let frames = ((buffer.as_secs_f64() * f64::from(format.sample_rate)).ceil() as usize)
            .max(buffer_frames);
        let (producer, mut consumer) = RingBuffer::new(frames * bytes_per_frame);
        let state = Arc::new(StreamState::default());
        let (failure, failed) = mpsc::channel();
        if reply
            .send(Ok(Pipe {
                format,
                encoding,
                ring: producer,
                state: state.clone(),
                failure: failed,
            }))
            .is_err()
        {
            continue;
        }
        let mut render = Render {
            ring: &mut consumer,
            state: &state,
            stats: &stats,
            bytes_per_frame,
            prebuffer: frames.min(buffer_frames.saturating_mul(2)),
            timeline: Timeline::new(buffer_frames),
        };
        let result = render.run(&mut *stream, &commands);
        // Drop endpoint handles before announcing failure or opening its replacement.
        drop(stream);
        match result {
            Ok(Some(command)) => next = Some(command),
            Ok(None) => return,
            Err(err) => {
                let _ = failure.send(err);
            }
        }
    }
}

struct Render<'a> {
    ring: &'a mut Consumer<u8>,
    state: &'a StreamState,
    stats: &'a Counters,
    bytes_per_frame: usize,
    prebuffer: usize,
    timeline: Timeline,
}

impl Render<'_> {
    fn run(
        &mut self,
        stream: &mut dyn OutputStream,
        commands: &Receiver<OutputCommand>,
    ) -> Result<Option<OutputCommand>, Error> {
        let timeout = Duration::from_millis(20);
        let mut running = false;
        let mut primed = false;
        let period = stream.period();
        let buffer_frames = stream.buffer_frames();
        let mut previous_callback = None::<Instant>;
        loop {
            match commands.try_recv() {
                Ok(command) => return Ok(Some(command)),
                Err(TryRecvError::Disconnected) => return Ok(None),
                Err(TryRecvError::Empty) => {}
            }
            stream.check_device()?;
            let playing = self.state.playing.load(Ordering::Acquire);
            let eof = self.state.eof.load(Ordering::Acquire);
            let queued = self.ring.slots() / self.bytes_per_frame;
            if !running && playing && (primed || queued >= self.prebuffer || eof) {
                if eof && queued == 0 && !primed {
                    self.state.drained.store(true, Ordering::Release);
                } else {
                    if !primed {
                        self.submit(stream, buffer_frames, eof, 0)?;
                        primed = true;
                    }
                    stream.start()?;
                    running = true;
                }
            }
            if running && !playing {
                stream.pause()?;
                running = false;
                previous_callback = None;
            }
            if !running {
                match commands.recv_timeout(Duration::from_millis(2)) {
                    Ok(command) => return Ok(Some(command)),
                    Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(None),
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                }
            }
            let Some(tick) = stream.wait(timeout)? else {
                continue;
            };
            let now = Instant::now();
            let lateness = previous_callback
                .replace(now)
                .map_or(Duration::ZERO, |previous| {
                    (now - previous).saturating_sub(period)
                });
            self.stats.callback(lateness);
            self.timeline.advance(tick.device_frame);
            self.state
                .played
                .store(self.timeline.played, Ordering::Release);
            // Load EOF before inspecting the ring so the final producer write is visible.
            let eof = self.state.eof.load(Ordering::Acquire);
            if eof && self.ring.slots() == 0 && self.timeline.pending.is_empty() {
                stream.pause()?;
                self.state.drained.store(true, Ordering::Release);
                return Ok(commands.recv().ok());
            }
            if !eof && tick.device_frame > self.timeline.tail {
                self.stats.underrun();
            }
            if tick.available_frames != 0 {
                self.submit(stream, tick.available_frames, eof, tick.device_frame)?;
            }
        }
    }

    fn submit(
        &mut self,
        stream: &mut dyn OutputStream,
        frames: usize,
        eof: bool,
        device_frame: u64,
    ) -> Result<(), Error> {
        let real = frames.min(self.ring.slots() / self.bytes_per_frame);
        let bytes = real * self.bytes_per_frame;
        let chunk = self
            .ring
            .read_chunk(bytes)
            .expect("only the reader can remove data");
        let (first, second) = chunk.as_slices();
        stream.submit(frames, &mut |out| {
            let (audio, padding) = out.split_at_mut(bytes);
            let (left, right) = audio.split_at_mut(first.len());
            left.copy_from_slice(first);
            right.copy_from_slice(second);
            padding.fill(0);
        })?;
        chunk.commit_all();
        if real < frames {
            self.stats.padded(frames - real, eof);
        }
        self.timeline.submit(device_frame, frames, real)
    }
}

struct Timeline {
    tail: u64,
    played: u64,
    pending: VecDeque<(u64, u64)>,
}

impl Timeline {
    fn new(device_buffer: usize) -> Self {
        Self {
            tail: 0,
            played: 0,
            pending: VecDeque::with_capacity(device_buffer.saturating_add(1)),
        }
    }

    fn advance(&mut self, clock: u64) {
        while let Some((start, end)) = self.pending.front_mut() {
            if clock <= *start {
                break;
            }
            let position = clock.min(*end);
            self.played += position - *start;
            *start = position;
            if position < *end {
                break;
            }
            self.pending.pop_front();
        }
    }

    fn submit(&mut self, clock: u64, frames: usize, audio: usize) -> Result<(), Error> {
        let start = self.tail.max(clock);
        self.tail = start + frames as u64;
        if audio != 0 {
            let end = start + audio as u64;
            let has_room = self.pending.len() < self.pending.capacity();
            match self.pending.back_mut() {
                Some((_, last)) if *last == start => *last = end,
                _ if has_room => {
                    self.pending.push_back((start, end));
                }
                _ => return Err(Error::Output("device clock stopped advancing".into())),
            }
        }
        Ok(())
    }
}
