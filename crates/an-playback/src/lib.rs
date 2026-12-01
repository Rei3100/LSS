//! Streaming audio playback. File decoding and DSP run outside the output thread.

mod decode;
mod dsp;
pub mod output;
mod player;

pub use dsp::EqBand;
pub use output::{AudioFormat, NullSink, RenderStats, WasapiMode, WasapiSink};
pub use player::{Event, FormatChange, Player, Settings, Track};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("playback worker is unavailable")]
    Closed,
    #[error("{0}")]
    Invalid(&'static str),
    #[error("{0}")]
    Output(String),
    #[error("audio endpoint lost: {0}")]
    DeviceLost(String),
    #[error("default audio endpoint changed")]
    DeviceChanged,
    #[error("{0}")]
    Decode(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}
