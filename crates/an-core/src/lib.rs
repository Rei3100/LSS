//! Catalogue and read-only audio import for a local library.

mod audio;
mod catalogue;
mod import;
mod native_audio;
mod zip_source;

pub use audio::AudioInfo;
pub use catalogue::{
    Catalogue, CatalogueError, Registration, SavedRegion, SearchHit, TrackDetails, TrackPage,
};
pub use import::{Candidate, Classification, Source};
pub use native_audio::{NativeAudio, NativeAudioError};

pub use zip_source::open_zip_audio;

pub use catalogue::{
    LibraryGroup, LibraryGroupPage, LibraryView, Listen, ListenOutcome, ListeningSummary,
    SourceGroup, SourceGroupTrack, SourceGroupTrackPage,
};
pub use catalogue::{TAG_FIELDS, TagChange, TagSnapshot};
pub mod extraction;
