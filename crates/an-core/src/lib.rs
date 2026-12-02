//! Catalogue and read-only audio import for a local library.

mod audio;
mod catalogue;
mod import;
mod zip_source;

pub use audio::AudioInfo;
pub use catalogue::{Catalogue, CatalogueError, Registration, SearchHit, TrackDetails, TrackPage};
pub use import::{Candidate, Classification, Source};

pub use zip_source::open_zip_audio;

pub use catalogue::{
    LibraryGroup, LibraryGroupPage, LibraryView, Listen, ListenOutcome, ListeningSummary,
    SourceGroup, SourceGroupTrack, SourceGroupTrackPage,
};
pub use catalogue::{TAG_FIELDS, TagChange, TagSnapshot};
pub mod extraction;
