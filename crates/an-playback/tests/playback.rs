use std::{
    f64::consts::TAU,
    fs,
    path::{Path, PathBuf},
    sync::mpsc::{self, Receiver, Sender},
    time::{Duration, Instant},
};

use an_core::{Catalogue, Registration, Source};
use an_playback::{
    AudioFormat, EqBand, Error, Event, FormatChange, NullSink, Player, Settings, Track,
    output::{AudioOutput, OutputStream, RenderTick},
};
use flacenc::{component::BitRepr, error::Verify, source::MemSource};

fn flac(dir: &Path, name: &str, rate: u32, samples: &[i16]) -> PathBuf {
    let path = dir.join(name);
    let config = flacenc::config::Encoder::default().into_verified().unwrap();
    let pcm: Vec<_> = samples.iter().map(|&sample| i32::from(sample)).collect();
    let mut stream = flacenc::encode_with_fixed_block_size(
        &config,
        MemSource::from_samples(&pcm, 1, 16, rate as usize),
        config.block_size,
    )
    .unwrap();
    // A short final frame does not change the nominal size of fixed FLAC blocks.
    stream
        .stream_info_mut()
        .set_block_sizes(config.block_size, config.block_size)
        .unwrap();
    let mut sink = flacenc::bitsink::ByteSink::new();
    stream.write(&mut sink).unwrap();
    fs::write(&path, sink.as_slice()).unwrap();
    path
}

fn signal(rate: u32, frames: usize, offset: f64) -> Vec<i16> {
    (0..frames)
        .map(|n| {
            let t = offset + n as f64 / f64::from(rate);
            (25_000.0 * (TAU * (310.0 * t + 420.0 * t * t)).sin()).round() as i16
        })
        .collect()
}

struct Capture {
    sink: NullSink,
    samples: Sender<Vec<f32>>,
    interruption: Option<Interruption>,
}

#[derive(Clone, Copy)]
enum Interruption {
    SlowConsumer,
    DefaultDeviceChanged,
}

impl AudioOutput for Capture {
    fn open(&mut self, preferred: AudioFormat) -> Result<Box<dyn OutputStream>, Error> {
        Ok(Box::new(CaptureStream {
            stream: self.sink.open(preferred)?,
            samples: self.samples.clone(),
            interruption: self.interruption.take(),
            callbacks: 0,
        }))
    }
}

struct CaptureStream {
    stream: Box<dyn OutputStream>,
    samples: Sender<Vec<f32>>,
    interruption: Option<Interruption>,
    callbacks: usize,
}

impl OutputStream for CaptureStream {
    fn format(&self) -> AudioFormat {
        self.stream.format()
    }

    fn buffer_frames(&self) -> usize {
        self.stream.buffer_frames()
    }

    fn period(&self) -> Duration {
        self.stream.period()
    }

    fn start(&mut self) -> Result<(), Error> {
        self.stream.start()
    }

    fn pause(&mut self) -> Result<(), Error> {
        self.stream.pause()
    }

    fn wait(&mut self, timeout: Duration) -> Result<Option<RenderTick>, Error> {
        if self.callbacks == 2 {
            match self.interruption.take() {
                Some(Interruption::SlowConsumer) => std::thread::sleep(self.period() * 5),
                Some(Interruption::DefaultDeviceChanged) => return Err(Error::DeviceChanged),
                None => {}
            }
        }
        let tick = self.stream.wait(timeout)?;
        self.callbacks += usize::from(tick.is_some());
        Ok(tick)
    }

    fn submit(&mut self, frames: usize, fill: &mut dyn FnMut(&mut [u8])) -> Result<(), Error> {
        self.stream.submit(frames, &mut |buffer| {
            fill(buffer);
            let _ = self.samples.send(
                buffer
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(f32::from_le_bytes)
                    .collect(),
            );
        })
    }
}

fn capture(
    fixed_format: Option<AudioFormat>,
    settings: Settings,
) -> (Player, Receiver<Event>, Receiver<Vec<f32>>) {
    capture_with_interruption(fixed_format, settings, None)
}

fn capture_with_interruption(
    fixed_format: Option<AudioFormat>,
    settings: Settings,
    interruption: Option<Interruption>,
) -> (Player, Receiver<Event>, Receiver<Vec<f32>>) {
    let (samples, captured) = mpsc::channel();
    let sink = NullSink {
        fixed_format,
        period: Duration::from_millis(20),
    };
    let (player, events) = Player::with_output(
        settings,
        Capture {
            sink,
            samples,
            interruption,
        },
    )
    .unwrap();
    (player, events, captured)
}

fn wait_event(events: &Receiver<Event>, done: impl Fn(&Event) -> bool) -> Vec<Event> {
    let deadline = Instant::now() + Duration::from_secs(12);
    let mut observed = Vec::new();
    loop {
        let event = events
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .unwrap_or_else(|err| panic!("{err}: {observed:?}"));
        assert!(!matches!(event, Event::Error { .. }), "{event:?}");
        let complete = done(&event);
        observed.push(event);
        if complete {
            return observed;
        }
    }
}

fn load(player: &Player, paths: impl IntoIterator<Item = PathBuf>) {
    player
        .load_queue(paths.into_iter().map(Track::new).collect())
        .unwrap();
}

fn played(
    player: &Player,
    events: &Receiver<Event>,
    samples: &Receiver<Vec<f32>>,
    length: usize,
) -> (Vec<f32>, Vec<Event>) {
    let events = wait_event(events, |event| matches!(event, Event::QueueEnded));
    let mut audio: Vec<_> = samples.try_iter().flatten().collect();
    let stats = player.stats();
    assert_eq!(stats.underruns, 0, "{stats:?}");
    assert!(audio.len() >= length);
    assert!(audio[length..].iter().all(|&sample| sample == 0.0));
    assert_eq!(audio.len() - length, stats.zero_padded_frames as usize);
    audio.truncate(length);
    (audio, events)
}

fn normalized(samples: &[i16]) -> Vec<f32> {
    samples
        .iter()
        .map(|&sample| f32::from(sample) / 32768.0)
        .collect()
}

#[test]
fn three_flac_tracks_join_sample_exactly() {
    let dir = tempfile::tempdir_in("..").unwrap();
    let rate = 48_000;
    let original = signal(rate, 19_783, 0.0);
    let cuts = [0, 5_477, 12_093, original.len()];
    let paths = cuts
        .windows(2)
        .enumerate()
        .map(|(index, pair)| {
            flac(
                dir.path(),
                &format!("{index}.flac"),
                rate,
                &original[pair[0]..pair[1]],
            )
        })
        .collect::<Vec<_>>();
    let (player, events, samples) = capture(None, Settings::default());
    load(&player, paths);
    player.play().unwrap();
    let (actual, events) = played(&player, &events, &samples, original.len());
    assert_eq!(actual, normalized(&original));
    let transitions = events
        .iter()
        .filter_map(|event| match event {
            Event::TrackStarted { index, .. } => Some((*index, true)),
            Event::TrackEnded { index } => Some((*index, false)),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        transitions,
        [
            (0, true),
            (0, false),
            (1, true),
            (1, false),
            (2, true),
            (2, false)
        ]
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, Event::OutputOpened { .. }))
            .count(),
        1
    );
}

#[test]
fn zip_flac_matches_file_exactly_including_after_seek() {
    use std::io::Write;
    use zip::{CompressionMethod, ZipWriter, write::SimpleFileOptions};

    let dir = tempfile::tempdir().unwrap();
    let original = signal(48_000, 12_000, 0.0);
    let file = flac(dir.path(), "song.flac", 48_000, &original);
    let bytes = std::fs::read(&file).unwrap();
    let archive = dir.path().join("album.zip");
    let mut zip = ZipWriter::new(std::fs::File::create(&archive).unwrap());
    for (entry, method) in [
        ("disc/stored.flac", CompressionMethod::Stored),
        ("disc/deflated.flac", CompressionMethod::Deflated),
    ] {
        zip.start_file(
            entry,
            SimpleFileOptions::default().compression_method(method),
        )
        .unwrap();
        zip.write_all(&bytes).unwrap();
    }
    zip.finish().unwrap();
    let archive_bytes = std::fs::read(&archive).unwrap();

    for offset in [0, 4_321] {
        let render = |track| {
            let (player, events, samples) = capture(None, Settings::default());
            player.load_queue(vec![track]).unwrap();
            player.seek(offset as u64).unwrap();
            player.play().unwrap();
            played(&player, &events, &samples, original.len() - offset).0
        };
        let expected = render(Track::new(&file));
        assert_eq!(expected, normalized(&original[offset..]));
        assert_eq!(
            render(Track::zip(&archive, 0, "disc/stored.flac")),
            expected
        );
        assert_eq!(
            render(Track::zip(&archive, 1, "disc/deflated.flac")),
            expected
        );
    }
    assert_eq!(std::fs::read(&archive).unwrap(), archive_bytes);
}

#[test]
fn rate_change_preserves_length_and_waveform_continuity() {
    let dir = tempfile::tempdir_in("..").unwrap();
    let (source_rate, output_rate) = (44_100, 48_000);
    let first = signal(source_rate, 4_410, 0.0);
    let second = signal(output_rate, 6_731, 0.1);
    let paths = [
        flac(dir.path(), "44.flac", source_rate, &first),
        flac(dir.path(), "48.flac", output_rate, &second),
    ];
    let fixed = Some(AudioFormat {
        sample_rate: output_rate,
        channels: 1,
    });
    for (format, rate, boundary, tail) in [
        (fixed, output_rate, 4_800, second.len()),
        (None, source_rate, 4_410, 6_184),
    ] {
        let (player, events, samples) = capture(format, Settings::default());
        load(&player, paths.clone());
        player.play().unwrap();
        let (actual, events) = played(&player, &events, &samples, boundary + tail);
        if rate == output_rate {
            assert_eq!(&actual[boundary..], normalized(&second));
        } else {
            assert_eq!(&actual[..boundary], normalized(&first));
        }
        let expected = normalized(&signal(rate, boundary + tail, 0.0));
        let maximum_error = actual
            .iter()
            .zip(expected)
            .map(|(&actual, expected)| (actual - expected).abs())
            .fold(0.0_f32, f32::max);
        println!(
            "output={rate} Hz frames={} join_frame={boundary} max_error={maximum_error}",
            actual.len()
        );
        assert!(maximum_error < 0.003, "max waveform error {maximum_error}");
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, Event::OutputOpened { .. }))
                .count(),
            1
        );
        assert!(events.iter().any(|event| matches!(
            event, Event::Position { index: 1, sample } if *sample == second.len() as u64
        )));
    }
}

#[test]
fn slow_null_consumer_reports_an_underrun() {
    let dir = tempfile::tempdir_in("..").unwrap();
    let (player, events, _samples) =
        capture_with_interruption(None, Settings::default(), Some(Interruption::SlowConsumer));
    load(
        &player,
        [flac(
            dir.path(),
            "slow.flac",
            48_000,
            &vec![500; 48_000 / 2],
        )],
    );
    player.play().unwrap();
    let events = wait_event(&events, |event| matches!(event, Event::QueueEnded));
    assert!(
        events
            .iter()
            .any(|event| matches!(event, Event::Underruns { count } if *count > 0))
    );
    let stats = player.stats();
    assert!(
        stats.underruns > 0 && stats.max_callback_lateness >= Duration::from_millis(60),
        "{stats:?}"
    );
}

#[test]
fn default_device_change_reopens_and_resumes() {
    let dir = tempfile::tempdir_in("..").unwrap();
    let (player, events, _samples) = capture_with_interruption(
        None,
        Settings::default(),
        Some(Interruption::DefaultDeviceChanged),
    );
    load(
        &player,
        [flac(
            dir.path(),
            "recover.flac",
            48_000,
            &vec![500; 48_000 / 2],
        )],
    );
    player.play().unwrap();
    let events = wait_event(&events, |event| matches!(event, Event::QueueEnded));
    let changes = events
        .iter()
        .filter_map(|event| match event {
            Event::OutputOpened { .. } => Some("open"),
            Event::DeviceChanged => Some("change"),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(changes, ["open", "change", "open"]);
    let starts = events
        .iter()
        .filter_map(|event| match event {
            Event::TrackStarted { sample, .. } => Some(*sample),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(starts, [0, 1_920]);
}

#[test]
fn native_rate_change_drains_then_reopens() {
    let dir = tempfile::tempdir_in("..").unwrap();
    let first = vec![7; 4_410];
    let second = vec![11; 4_800];
    let (player, events) = Player::with_output(
        Settings {
            format_change: FormatChange::ReopenNative,
            ..Settings::default()
        },
        NullSink::default(),
    )
    .unwrap();
    load(
        &player,
        [
            flac(dir.path(), "44.flac", 44_100, &first),
            flac(dir.path(), "48.flac", 48_000, &second),
        ],
    );
    player.play().unwrap();
    let events = wait_event(&events, |event| matches!(event, Event::QueueEnded));
    let boundaries: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            Event::OutputOpened { format, .. } => Some(format.sample_rate),
            Event::TrackEnded { index } => Some(*index as u32),
            _ => None,
        })
        .collect();
    assert_eq!(boundaries, [44_100, 0, 48_000, 1]);
}

#[test]
fn seek_starts_on_the_requested_sample() {
    let dir = tempfile::tempdir_in("..").unwrap();
    let original = signal(48_000, 19_973, 0.0);
    let sample = 8_357;
    let (player, events, samples) = capture(None, Settings::default());
    load(&player, [flac(dir.path(), "seek.flac", 48_000, &original)]);
    player.seek(sample as u64).unwrap();
    player.play().unwrap();
    let (actual, events) = played(&player, &events, &samples, original.len() - sample);
    assert_eq!(actual, normalized(&original[sample..]));
    assert!(events.iter().any(|event| matches!(
        event, Event::TrackStarted { index: 0, sample: start } if *start == sample as u64
    )));
}

#[test]
fn reopened_saved_region_plays_only_its_exact_native_frames() {
    let dir = tempfile::tempdir_in("..").unwrap();
    let database = dir.path().join("catalogue.sqlite3");
    let rate = 48_000;
    let original = signal(rate, 19_973, 0.0);
    let path = flac(dir.path(), "region.flac", rate, &original);
    let original_bytes = fs::read(&path).unwrap();
    let range = 8_357..14_381;
    let (track_id, saved) = {
        let mut catalogue = Catalogue::open(&database).unwrap();
        let candidates = catalogue.scan([&path]).unwrap();
        let Registration::Registered { track_id, .. } = catalogue.register(&candidates).unwrap()[0]
        else {
            panic!("source was not registered");
        };
        let region = catalogue
            .save_region(track_id, range.start as u64, range.end as u64)
            .unwrap();
        assert_eq!(region.sample_rate, rate);
        assert_eq!(
            Some(region.content_hash),
            candidates[0].content_hash().map(|hash| *hash.as_bytes())
        );
        (track_id, region)
    };

    let catalogue = Catalogue::open(database).unwrap();
    assert_eq!(catalogue.list_regions(track_id).unwrap(), [saved]);
    let region = catalogue.saved_region(track_id, saved.id).unwrap().unwrap();
    assert_eq!(region, saved);
    let track = catalogue.playable_track(track_id).unwrap().unwrap();
    let Source::File(source) = track.hit.source else {
        panic!("expected a file source");
    };
    let (player, events, samples) = capture(None, Settings::default());
    player.start_region(Track::new(source), region, 1).unwrap();
    let (actual, events) = played(&player, &events, &samples, range.len());
    assert_eq!(actual, normalized(&original[range]));
    assert!(events.iter().any(|event| matches!(
        event, Event::TrackStarted { index: 0, sample } if *sample == region.start_sample
    )));
    assert!(events.iter().any(|event| matches!(
        event, Event::Position { index: 0, sample } if *sample == region.end_sample
    )));
    assert_eq!(fs::read(&path).unwrap(), original_bytes);

    let substitute = flac(
        dir.path(),
        "substitute.flac",
        rate,
        &vec![1; original.len()],
    );
    let (player, events, samples) = capture(None, Settings::default());
    player
        .start_region(Track::new(substitute), region, 2)
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut rejected = false;
    loop {
        match events
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .unwrap()
        {
            Event::Error {
                error: Error::Io(error),
                ..
            } => {
                assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
                rejected = true;
            }
            Event::QueueEnded => break,
            event => assert!(!matches!(event, Event::OutputOpened { .. }), "{event:?}"),
        }
    }
    assert!(rejected);
    assert!(samples.try_iter().next().is_none());
}

#[test]
fn decoder_applies_volume_track_gain_global_gain_and_eq() {
    let dir = tempfile::tempdir_in("..").unwrap();
    let rate = 48_000;
    let input: Vec<_> = (0..9_600)
        .map(|n| (1_000.0 * (TAU * f64::from(n) / 48.0).sin()).round() as i16)
        .collect();
    let (player, events, samples) = capture(None, Settings::default());
    let boost = 20.0 * 2.0_f32.log10();
    player
        .load_queue(vec![Track {
            archive_entry: None,
            path: flac(dir.path(), "gain.flac", rate, &input),
            gain_db: boost,
        }])
        .unwrap();
    player.set_gain(boost).unwrap();
    player.set_volume(0.5).unwrap();
    player
        .set_eq(vec![EqBand {
            frequency_hz: 1_000.0,
            q: 1.0,
            gain_db: f64::from(boost),
        }])
        .unwrap();
    player.play().unwrap();
    let (audio, _) = played(&player, &events, &samples, input.len());
    // At the center frequency the settled EQ doubles amplitude. The two gains
    // and the volume contribute another factor of two.
    let error = audio[4_800..]
        .iter()
        .zip(&input[4_800..])
        .map(|(&actual, &sample)| (actual - 4.0 * f32::from(sample) / 32_768.0).abs())
        .fold(0.0_f32, f32::max);
    assert!(error < 0.0001, "gain/EQ error {error}");
}

#[test]
fn queue_next_previous_pause_and_stop() {
    let dir = tempfile::tempdir_in("..").unwrap();
    let samples = vec![100; 48_000];
    let paths = (0..3)
        .map(|index| flac(dir.path(), &format!("{index}.flac"), 48_000, &samples))
        .collect::<Vec<_>>();
    let (player, events) = Player::with_output(Settings::default(), NullSink::default()).unwrap();
    load(&player, paths);
    player.next().unwrap();
    player.play().unwrap();
    wait_event(&events, |event| {
        matches!(
            event,
            Event::TrackStarted {
                index: 1,
                sample: 0
            }
        )
    });
    player.pause().unwrap();
    player.previous().unwrap();
    player.play().unwrap();
    wait_event(&events, |event| {
        matches!(
            event,
            Event::TrackStarted {
                index: 0,
                sample: 0
            }
        )
    });
    player.next().unwrap();
    player.next().unwrap();
    wait_event(&events, |event| {
        matches!(
            event,
            Event::TrackStarted {
                index: 2,
                sample: 0
            }
        )
    });
    player.stop().unwrap();
    player.play().unwrap();
    wait_event(&events, |event| {
        matches!(
            event,
            Event::TrackStarted {
                index: 0,
                sample: 0
            }
        )
    });
}

#[cfg(windows)]
#[test]
#[ignore = "opens the Windows default render endpoint and sends only zero PCM"]
fn default_device_five_seconds_of_zeros() {
    let dir = tempfile::tempdir_in("..").unwrap();
    let silence = vec![0; 48_000 * 5];
    let path = flac(dir.path(), "zero.flac", 48_000, &silence);
    let (player, events) = Player::new(Settings::default()).unwrap();
    load(&player, [path]);
    let start = Instant::now();
    player.play().unwrap();
    let events = wait_event(&events, |event| matches!(event, Event::QueueEnded));
    let elapsed = start.elapsed();
    let stats = player.stats();
    println!(
        "elapsed={elapsed:?}, callbacks={}, late_callbacks={}, worst_lateness={:?}, zero_padded_callbacks={}, zero_padded_frames={}, underruns={}",
        stats.callbacks,
        stats.late_callbacks,
        stats.max_callback_lateness,
        stats.zero_padded_callbacks,
        stats.zero_padded_frames,
        stats.underruns
    );
    assert!(stats.callbacks > 0);
    assert!(elapsed >= Duration::from_millis(4_900));
    assert!(events.iter().any(|event| matches!(
        event,
        Event::Position {
            sample: 240_000,
            ..
        }
    )));
}
