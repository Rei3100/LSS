use std::io::ErrorKind;

use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::{MediaSource, MediaSourceStream};
use symphonia::core::meta::{MetadataOptions, StandardTagKey, Tag};
use symphonia::core::probe::Hint;
use symphonia::core::units::TimeBase;
use symphonia::default::{get_codecs, get_probe};

/// Metadata for the probed audio track. Missing values and an empty codec are unknown.
#[derive(Debug, Clone)]
pub struct AudioInfo {
    pub codec: String,
    pub sample_rate: Option<u32>,
    pub channels: Option<u32>,
    pub bit_depth: Option<u32>,
    /// Audio frames per channel, in source samples.
    pub duration_samples: Option<u64>,
    pub tags: Vec<Tag>,
}

impl AudioInfo {
    pub(crate) fn tag_text(&self, key: StandardTagKey) -> Option<String> {
        self.tags
            .iter()
            .filter(|tag| tag.std_key == Some(key))
            .map(|tag| tag.value.to_string())
            .find(|value| !value.trim().is_empty())
    }
}

pub(crate) fn probe(
    source: Box<dyn MediaSource>,
    extension: Option<&str>,
) -> Result<AudioInfo, Error> {
    let mut hint = Hint::new();
    if let Some(extension) = extension {
        hint.with_extension(extension);
    }
    let stream = MediaSourceStream::new(source, Default::default());
    let mut probed = get_probe().format(
        &hint,
        stream,
        &FormatOptions::default(),
        &MetadataOptions::default(),
    )?;
    let format = &mut probed.format;
    let supported = |track: &&symphonia::core::formats::Track| {
        get_codecs().get_codec(track.codec_params.codec).is_some()
    };
    let track = format
        .default_track()
        .filter(supported)
        .or_else(|| format.tracks().iter().find(supported))
        .ok_or(Error::Unsupported("no supported audio track"))?;
    let track_id = track.id;
    let params = track.codec_params.clone();
    let sample_rate = params.sample_rate.filter(|rate| *rate > 0);
    let channels = params
        .channels
        .or_else(|| params.channel_layout.map(|layout| layout.into_channels()))
        .map(|channels| channels.count() as u32)
        .filter(|count| *count > 0);
    let mut info = AudioInfo {
        codec: get_codecs()
            .get_codec(params.codec)
            .unwrap()
            .short_name
            .to_owned(),
        sample_rate,
        channels,
        bit_depth: params.bits_per_sample.filter(|bits| *bits > 0),
        duration_samples: params
            .n_frames
            .and_then(|frames| samples(frames, params.time_base, sample_rate)),
        tags: Vec::new(),
    };

    if info.duration_samples != Some(0) {
        // Checking the first decoded packet catches files with only a plausible header.
        let mut decoder = get_codecs().make(&params, &DecoderOptions::default())?;
        let mut last_end = None;
        loop {
            let packet = match format.next_packet() {
                Ok(packet) => packet,
                Err(Error::IoError(error))
                    if error.kind() == ErrorKind::UnexpectedEof && last_end.is_some() =>
                {
                    break;
                }
                Err(error) => return Err(error),
            };
            if packet.track_id() != track_id {
                continue;
            }
            if last_end.is_none() {
                let spec = *decoder.decode(&packet)?.spec();
                info.sample_rate = info.sample_rate.or(Some(spec.rate));
                info.channels = info.channels.or(Some(spec.channels.count() as u32));
                info.duration_samples = params
                    .n_frames
                    .and_then(|frames| samples(frames, params.time_base, info.sample_rate));
            }
            if info.duration_samples.is_some() {
                break;
            }
            let packet_end = packet.ts().saturating_add(packet.dur());
            last_end = Some(last_end.map_or(packet_end, |end: u64| end.max(packet_end)));
        }
        if let Some(end) = last_end {
            info.duration_samples = samples(
                end.saturating_sub(params.start_ts),
                params.time_base,
                info.sample_rate,
            );
        }
    }

    if let Some(revision) = format.metadata().skip_to_latest() {
        info.tags.extend_from_slice(revision.tags());
    }
    if let Some(mut metadata) = probed.metadata.get()
        && let Some(revision) = metadata.skip_to_latest()
    {
        info.tags.extend_from_slice(revision.tags());
    }
    Ok(info)
}

fn samples(ticks: u64, time_base: Option<TimeBase>, sample_rate: Option<u32>) -> Option<u64> {
    let Some(time_base) = time_base else {
        return Some(ticks);
    };
    let numerator = u128::from(ticks) * u128::from(time_base.numer) * u128::from(sample_rate?);
    let denominator = u128::from(time_base.denom);
    let frames = (numerator + denominator / 2).checked_div(denominator)?;
    frames.try_into().ok()
}
