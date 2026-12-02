use an_core::{NativeAudio, NativeAudioError};

use crate::{Error, Track, output::AudioFormat};

pub(crate) mod resample;

pub(crate) struct Source {
    audio: NativeAudio,
    pub format: AudioFormat,
    pub start: u64,
}

impl Source {
    pub fn open(
        track: &Track,
        sample: u64,
        content_hash: Option<&[u8; 32]>,
    ) -> Result<Self, Error> {
        let entry = track
            .archive_entry
            .as_ref()
            .map(|(index, name)| (*index, name.as_str()));
        let audio =
            NativeAudio::open(&track.path, entry, sample, content_hash).map_err(playback_error)?;
        let (sample_rate, channels) = audio.format();
        let format = AudioFormat {
            sample_rate,
            channels,
        };
        let start = audio.start();
        Ok(Self {
            audio,
            format,
            start,
        })
    }

    pub fn read(&mut self) -> Result<Option<Vec<f32>>, Error> {
        self.audio.read().map_err(playback_error)
    }
}

fn playback_error(error: NativeAudioError) -> Error {
    match error {
        NativeAudioError::Io(error) => Error::Io(error),
        NativeAudioError::Decode(error) => Error::Decode(error),
        NativeAudioError::Invalid(error) => Error::Invalid(error),
    }
}

pub(crate) fn remap(samples: Vec<f32>, from: usize, to: usize) -> Vec<f32> {
    if from == to {
        return samples;
    }
    let mut mapped = vec![0.0; samples.len() / from * to];
    for (input, output) in samples.chunks_exact(from).zip(mapped.chunks_exact_mut(to)) {
        match (from, to) {
            (1, _) => output[..2].fill(input[0]),
            (_, 1) => {
                output[0] = input.iter().sum::<f32>() / from as f32;
            }
            _ => {
                let shared = from.min(to);
                output[..shared].copy_from_slice(&input[..shared]);
                if from > to {
                    // Fold excess channels into the first stereo pair.
                    let surround = input[shared..].iter().sum::<f32>() / (from - shared) as f32;
                    output[0] = (output[0] + surround) * 0.5;
                    output[1] = (output[1] + surround) * 0.5;
                }
            }
        }
    }
    mapped
}
