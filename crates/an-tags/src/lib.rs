//! Read-only inspection, in-memory tag editing, and verified export of new files.

mod artwork;
mod encoding;
mod export;

pub use artwork::{
    estimate_resolution, inspect_image_sidecar, inspect_sidecar, inspect_sidecars, Artwork,
    ArtworkSource, Resolution,
};
pub use export::{audio_data_equal, check_ffprobe, export};
pub use lofty::file::FileType;
pub use lofty::picture::{MimeType, Picture, PictureType};
pub use lofty::tag::{ItemKey, ItemValue, TagType};

use lofty::config::ParseOptions;
use lofty::file::{AudioFile, TaggedFile, TaggedFileExt};
use lofty::ogg::{OpusFile, VorbisComments, VorbisFile};
use lofty::probe::Probe;
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek};
use std::path::Path;

#[derive(Debug)]
pub enum Error {
    Io(io::Error),
    Tag(lofty::error::LoftyError),
    UnsupportedFormat(FileType),
    UnwritableField(ItemKey),
    MetadataMismatch,
    AudioMismatch,
    AudioProbe(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "{error}"),
            Self::Tag(error) => write!(f, "{error}"),
            Self::UnsupportedFormat(format) => write!(f, "unsupported format: {format:?}"),
            Self::UnwritableField(key) => write!(f, "cannot write field {key:?}"),
            Self::MetadataMismatch => {
                f.write_str("tag format did not preserve the requested metadata")
            }
            Self::AudioMismatch => f.write_str("export changed the audio data"),
            Self::AudioProbe(message) => write!(f, "ffprobe: {message}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<lofty::error::LoftyError> for Error {
    fn from(error: lofty::error::LoftyError) -> Self {
        Self::Tag(error)
    }
}

pub type Result<T> = std::result::Result<T, Error>;
/// Common Lofty keys identify fields across containers. Unmapped keys use
/// ItemKey::Unknown with the native key. Values retain their order and type.
pub type Fields = HashMap<ItemKey, Vec<ItemValue>>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodingCandidate {
    pub key: ItemKey,
    pub tag_type: TagType,
    pub original_text: String,
    /// The bytes of the mislabelled text, excluding framing and terminators.
    pub original_bytes: Vec<u8>,
    pub shift_jis: String,
}

#[derive(Debug)]
pub struct Inspection {
    pub format: FileType,
    pub fields: Fields,
    pub artwork: Vec<Artwork>,
    pub encoding_candidates: Vec<EncodingCandidate>,
}

pub(crate) fn read_tags(path: &Path) -> Result<(TaggedFile, Fields)> {
    read_tags_from(BufReader::new(File::open(path)?))
}

fn read_tags_from(reader: impl Read + Seek) -> Result<(TaggedFile, Fields)> {
    let mut options = ParseOptions::new();
    options.read_properties(false);
    let probe = Probe::new(reader).guess_file_type()?;
    let (mut tagged, native) = match probe.file_type() {
        Some(FileType::Flac) => {
            let file = lofty::flac::FlacFile::read_from(&mut probe.into_inner(), options)?;
            let fields = file
                .vorbis_comments()
                .map(vorbis_fields)
                .unwrap_or_default();
            (file.into(), Some(fields))
        }
        Some(FileType::Vorbis) => {
            let file = VorbisFile::read_from(&mut probe.into_inner(), options)?;
            let fields = vorbis_fields(file.vorbis_comments());
            (file.into(), Some(fields))
        }
        Some(FileType::Opus) => {
            let file = OpusFile::read_from(&mut probe.into_inner(), options)?;
            let fields = vorbis_fields(file.vorbis_comments());
            (file.into(), Some(fields))
        }
        _ => (probe.options(options).read()?, None),
    };
    match tagged.file_type() {
        FileType::Flac
        | FileType::Mpeg
        | FileType::Mp4
        | FileType::Aac
        | FileType::Vorbis
        | FileType::Opus
        | FileType::Wav
        | FileType::Aiff
        | FileType::Ape
        | FileType::WavPack => {
            extract_ape_pictures(&mut tagged);
            let fields = collect_fields(&tagged, native);
            Ok((tagged, fields))
        }
        other => Err(Error::UnsupportedFormat(other)),
    }
}

fn extract_ape_pictures(tagged: &mut TaggedFile) {
    let Some(tag) = tagged.tag_mut(TagType::Ape) else {
        return;
    };
    let mut pictures = Vec::new();
    tag.retain(|item| {
        if let (ItemKey::Unknown(key), ItemValue::Binary(bytes)) = (item.key(), item.value()) {
            let kind = PictureType::from_ape_key(key);
            if kind.as_ape_key().is_some() {
                if let Ok(picture) = Picture::from_ape_bytes(key, bytes) {
                    pictures.push(picture);
                    return false;
                }
            }
        }
        true
    });
    for picture in pictures {
        tag.push_picture(picture);
    }
}

fn vorbis_fields(comments: &VorbisComments) -> Fields {
    let mut fields = Fields::new();
    for (key, value) in comments.items() {
        let mapped = ItemKey::from_key(TagType::VorbisComments, key);
        let key = match common_key(mapped, TagType::VorbisComments) {
            ItemKey::Unknown(_) => ItemKey::Unknown(key.to_owned()),
            known => known,
        };
        push_value(&mut fields, key, ItemValue::Text(value.to_owned()));
    }
    fields
}

pub(crate) fn common_key(key: ItemKey, tag_type: TagType) -> ItemKey {
    use ItemKey::*;
    match key {
        Unknown(ref key) => {
            let native = key.strip_prefix("----:com.apple.iTunes:").unwrap_or(key);
            match native.to_ascii_uppercase().as_str() {
                "ARRANGER" => Arranger,
                "COMPOSERSORT" => ComposerSortOrder,
                "ALBUM ARTIST" => AlbumArtist,
                "UNSYNCEDLYRICS" => Lyrics,
                "DATE" => RecordingDate,
                _ => Unknown(key.clone()),
            }
        }
        TrackTitle
        | TrackArtist
        | TrackArtists
        | AlbumArtist
        | AlbumTitle
        | TrackNumber
        | TrackTotal
        | DiscNumber
        | DiscTotal
        | Year
        | RecordingDate
        | ReleaseDate
        | OriginalReleaseDate
        | Genre
        | Composer
        | Lyricist
        | Arranger
        | Lyrics
        | Comment
        | ReplayGainAlbumGain
        | ReplayGainAlbumPeak
        | ReplayGainTrackGain
        | ReplayGainTrackPeak
        | MusicBrainzRecordingId
        | MusicBrainzTrackId
        | MusicBrainzReleaseId
        | MusicBrainzReleaseGroupId
        | MusicBrainzArtistId
        | MusicBrainzReleaseArtistId
        | MusicBrainzWorkId
        | Isrc
        | AlbumTitleSortOrder
        | AlbumArtistSortOrder
        | TrackTitleSortOrder
        | TrackArtistSortOrder
        | ComposerSortOrder
        | ShowNameSortOrder => key,
        other => other
            .map_key(tag_type, false)
            .map_or(other.clone(), |native| Unknown(native.to_owned())),
    }
}

fn push_value(fields: &mut Fields, key: ItemKey, value: ItemValue) {
    let total_key = match key {
        ItemKey::TrackNumber => Some(ItemKey::TrackTotal),
        ItemKey::DiscNumber => Some(ItemKey::DiscTotal),
        _ => None,
    };
    if let (Some(total_key), ItemValue::Text(text)) = (total_key, &value) {
        if let Some((number, total)) = text.split_once('/') {
            fields
                .entry(key)
                .or_default()
                .push(ItemValue::Text(number.trim().to_owned()));
            fields
                .entry(total_key)
                .or_default()
                .push(ItemValue::Text(total.trim().to_owned()));
            return;
        }
    }
    fields.entry(key).or_default().push(value);
}

pub(crate) fn ordered_tags(
    tagged: &lofty::file::TaggedFile,
) -> impl Iterator<Item = &lofty::tag::Tag> {
    let primary = tagged.primary_tag_type();
    tagged
        .tags()
        .iter()
        .filter(move |tag| tag.tag_type() == primary)
        .chain(
            tagged
                .tags()
                .iter()
                .filter(move |tag| tag.tag_type() != primary),
        )
}

fn collect_fields(tagged: &TaggedFile, native: Option<Fields>) -> Fields {
    let use_native_vorbis = native.is_some();
    let mut fields = native.unwrap_or_default();
    for tag in ordered_tags(tagged) {
        if use_native_vorbis && tag.tag_type() == TagType::VorbisComments {
            continue;
        }
        let mut current = Fields::new();
        for item in tag.items() {
            let key = common_key(item.key().clone(), tag.tag_type());
            if tag.tag_type() == TagType::Ape {
                if let ItemValue::Text(value) = item.value() {
                    for value in value.split('\0') {
                        push_value(&mut current, key.clone(), ItemValue::Text(value.to_owned()));
                    }
                    continue;
                }
            }
            push_value(&mut current, key, item.value().clone());
        }
        for (key, values) in current {
            fields.entry(key).or_insert(values);
        }
    }
    fields
}

/// Primary tags take precedence for each populated field. Secondary tags fill gaps.
/// Encoding candidates are presented separately so the caller can choose a correction.
pub fn inspect(path: &Path) -> Result<Inspection> {
    let mut inspection = inspect_reader(BufReader::new(File::open(path)?))?;
    inspection.artwork.extend(inspect_sidecars(path)?);
    Ok(inspection)
}

/// Reads tags and embedded pictures without requiring a standalone file.
pub fn inspect_reader(mut reader: impl Read + Seek) -> Result<Inspection> {
    let (tagged, fields) = read_tags_from(&mut reader)?;
    let mut artwork = Vec::new();
    for tag in ordered_tags(&tagged) {
        artwork.extend(
            tag.pictures()
                .iter()
                .cloned()
                .map(|picture| Artwork::new(ArtworkSource::Embedded(tag.tag_type()), picture)),
        );
    }
    Ok(Inspection {
        format: tagged.file_type(),
        fields,
        artwork,
        encoding_candidates: encoding::candidates(reader, &tagged)?,
    })
}

#[derive(Debug, PartialEq, Eq)]
pub enum SelectionValue<'a> {
    Empty,
    Same(&'a [ItemValue]),
    Mixed,
}

fn values<'a>(fields: &'a Fields, key: &ItemKey) -> &'a [ItemValue] {
    fields.get(key).map_or(&[], Vec::as_slice)
}

pub fn selection_value<'a>(selection: &[&'a Fields], key: &ItemKey) -> SelectionValue<'a> {
    let mut selected = selection.iter().map(|fields| values(fields, key));
    let first = selected.next().unwrap_or_default();
    if selected.any(|other| other != first) {
        SelectionValue::Mixed
    } else if first.is_empty() {
        SelectionValue::Empty
    } else {
        SelectionValue::Same(first)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Edit {
    Keep,
    Replace(Vec<ItemValue>),
    Delete,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Difference {
    pub index: usize,
    pub key: ItemKey,
    pub before: Vec<ItemValue>,
    pub after: Vec<ItemValue>,
}

/// Produces only changes, ordered by selection index and then by edit order.
/// If a key occurs more than once, its last edit wins.
pub fn preview(selection: &[&Fields], edits: &[(ItemKey, Edit)]) -> Vec<Difference> {
    let mut differences = Vec::new();
    for (index, fields) in selection.iter().enumerate() {
        for (position, (key, edit)) in edits.iter().enumerate() {
            if edits[position + 1..].iter().any(|(later, _)| later == key) {
                continue;
            }
            let before = values(fields, key);
            let after = match edit {
                Edit::Keep => continue,
                Edit::Replace(values) => values.as_slice(),
                Edit::Delete => &[],
            };
            if before != after {
                differences.push(Difference {
                    index,
                    key: key.clone(),
                    before: before.to_vec(),
                    after: after.to_vec(),
                });
            }
        }
    }
    differences
}
