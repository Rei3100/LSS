use std::{
    fs::File,
    io::{self, ErrorKind},
    path::Path,
};

use symphonia::core::{
    audio::SampleBuffer,
    codecs::{
        CODEC_TYPE_FLAC, CODEC_TYPE_MP1, CODEC_TYPE_MP2, CODEC_TYPE_MP3, CODEC_TYPE_VORBIS,
        Decoder, DecoderOptions,
    },
    errors::Error as SymphoniaError,
    formats::{FormatOptions, FormatReader, SeekMode, SeekTo},
    io::{MediaSource, MediaSourceStream},
    meta::MetadataOptions,
    probe::Hint,
};

use crate::open_zip_audio;

#[derive(Debug, thiserror::Error)]
pub enum NativeAudioError {
    #[error("{0}")]
    Invalid(&'static str),
    #[error("{0}")]
    Decode(String),
    #[error(transparent)]
    Io(#[from] io::Error),
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct AudioFormat {
    sample_rate: u32,
    channels: u16,
}

impl AudioFormat {
    fn validate(self) -> Result<Self, NativeAudioError> {
        if self.sample_rate == 0 || !(1..=32).contains(&self.channels) {
            return Err(NativeAudioError::Invalid(
                "invalid audio sample rate or channel count",
            ));
        }
        Ok(self)
    }
}

/// Decodes and seeks in native sample frames after gapless trimming.
pub struct NativeAudio {
    reader: Box<dyn FormatReader>,
    decoder: Box<dyn Decoder>,
    track: u32,
    decoder_trims: bool,
    format: AudioFormat,
    initial: Option<Vec<f32>>,
    start: u64,
}

impl NativeAudio {
    pub fn open(
        path: &Path,
        archive_entry: Option<(usize, &str)>,
        sample: u64,
        content_hash: Option<&[u8; 32]>,
    ) -> Result<Self, NativeAudioError> {
        let (path, mut source): (&Path, Box<dyn MediaSource>) = match archive_entry {
            Some((index, name)) => (Path::new(name), open_zip_audio(path, index, name)?),
            None => (path, Box::new(File::open(path)?)),
        };
        if let Some(hash) = content_hash {
            verify_content(&mut *source, hash)?;
        }
        let mut hint = Hint::new();
        if let Some(extension) = path.extension().and_then(|ext| ext.to_str()) {
            hint.with_extension(extension);
        }
        let media = MediaSourceStream::new(source, Default::default());
        let mut reader = symphonia::default::get_probe()
            .format(
                &hint,
                media,
                &FormatOptions {
                    enable_gapless: true,
                    ..Default::default()
                },
                &MetadataOptions::default(),
            )
            .map_err(decode_error)?
            .format;
        let codecs = symphonia::default::get_codecs();
        let (track, mut decoder) = reader
            .default_track()
            .into_iter()
            .chain(reader.tracks())
            .find_map(|track| {
                let decoder = codecs
                    .make(&track.codec_params, &DecoderOptions::default())
                    .ok()?;
                Some((track, decoder))
            })
            .ok_or(NativeAudioError::Invalid(
                "file has no audio track supported by Symphonia",
            ))?;
        let track_id = track.id;
        let parameters = &track.codec_params;
        let decoder_trims = matches!(
            parameters.codec,
            CODEC_TYPE_MP1 | CODEC_TYPE_MP2 | CODEC_TYPE_MP3 | CODEC_TYPE_VORBIS
        );
        let mut cursor = 0;
        // Native FLAC uses sample-frame timestamps and independent packets.
        // Decode and discard for other streams to preserve state and packet trims.
        if sample != 0
            && parameters.codec == CODEC_TYPE_FLAC
            && parameters.start_ts == 0
            && parameters
                .time_base
                .is_some_and(|time| time.numer == 1 && Some(time.denom) == parameters.sample_rate)
        {
            let target = parameters
                .n_frames
                .map_or(sample, |n| sample.min(n.saturating_sub(1)));
            let seek = reader
                .seek(
                    SeekMode::Accurate,
                    SeekTo::TimeStamp {
                        ts: target,
                        track_id,
                    },
                )
                .map_err(decode_error)?;
            cursor = seek.actual_ts;
            if cursor > target {
                return Err(NativeAudioError::Decode(
                    "FLAC seek skipped the requested sample".into(),
                ));
            }
            decoder.reset();
        }
        let mut source = Self {
            reader,
            decoder,
            track: track_id,
            decoder_trims,
            format: AudioFormat {
                sample_rate: 0,
                channels: 0,
            },
            initial: None,
            start: sample,
        };
        while let Some(mut pcm) = source.packet()? {
            let channels = usize::from(source.format.channels);
            let frames = (pcm.len() / channels) as u64;
            let skip = sample.saturating_sub(cursor);
            if skip < frames {
                pcm.drain(..skip as usize * channels);
                source.initial = Some(pcm);
                return Ok(source);
            }
            cursor += frames;
        }
        source.start = cursor;
        source.format.validate()?;
        Ok(source)
    }

    pub fn format(&self) -> (u32, u16) {
        (self.format.sample_rate, self.format.channels)
    }

    pub fn start(&self) -> u64 {
        self.start
    }

    pub fn read(&mut self) -> Result<Option<Vec<f32>>, NativeAudioError> {
        if let Some(initial) = self.initial.take() {
            return Ok(Some(initial));
        }
        self.packet()
    }

    fn packet(&mut self) -> Result<Option<Vec<f32>>, NativeAudioError> {
        loop {
            let packet = match self.reader.next_packet() {
                Ok(packet) => packet,
                Err(SymphoniaError::IoError(err)) if err.kind() == ErrorKind::UnexpectedEof => {
                    return Ok(None);
                }
                Err(err) => return Err(decode_error(err)),
            };
            if packet.track_id() != self.track {
                continue;
            }
            // Apply the demuxer's gapless trim counts exactly once.
            let audio = self.decoder.decode(&packet).map_err(decode_error)?;
            let spec = *audio.spec();
            let format = AudioFormat {
                sample_rate: spec.rate,
                channels: spec.channels.count() as u16,
            }
            .validate()?;
            if self.format.sample_rate != 0 && self.format != format {
                return Err(NativeAudioError::Decode(
                    "audio format changed within a track".into(),
                ));
            }
            self.format = format;
            let frames = audio.frames();
            let (start, end) = if self.decoder_trims {
                (0, frames)
            } else {
                let end = frames.saturating_sub(packet.trim_end() as usize);
                ((packet.trim_start() as usize).min(end), end)
            };
            if start == end {
                continue;
            }
            let mut buffer = SampleBuffer::<f32>::new(frames as u64, spec);
            buffer.copy_interleaved_ref(audio);
            let channels = usize::from(format.channels);
            return Ok(Some(
                buffer.samples()[start * channels..end * channels].to_vec(),
            ));
        }
    }
}

fn decode_error(error: SymphoniaError) -> NativeAudioError {
    NativeAudioError::Decode(error.to_string())
}

fn verify_content(source: &mut dyn MediaSource, expected: &[u8; 32]) -> io::Result<()> {
    let mut hasher = blake3::Hasher::new();
    hasher.update_reader(&mut *source)?;
    if hasher.finalize().as_bytes() != expected {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            "Audio source does not match the saved region",
        ));
    }
    source.rewind()
}
