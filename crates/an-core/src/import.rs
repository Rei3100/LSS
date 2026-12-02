use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fs::{self, File, Metadata};
use std::io::{self, BufReader, Read, Seek};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

use an_tags::{Artwork, ArtworkSource, Inspection, ItemValue, Resolution, TagType};
use symphonia::core::meta::StandardTagKey;
use zip::ZipArchive;

use crate::audio::{AudioInfo, probe};
use crate::zip_source::ZipSource;

/// A reference to original audio, including audio kept inside an archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Source {
    File(PathBuf),
    ZipEntry {
        archive: PathBuf,
        index: usize,
        entry: String,
    },
}

impl Source {
    pub fn path(&self) -> &Path {
        match self {
            Self::File(path) => path,
            Self::ZipEntry { archive, .. } => archive,
        }
    }

    /// The basename compared during import. ZIP entry paths are kept separately.
    pub fn name(&self) -> Cow<'_, str> {
        match self {
            Self::File(path) => path
                .file_name()
                .unwrap_or(path.as_os_str())
                .to_string_lossy(),
            Self::ZipEntry { entry, .. } => {
                entry.rsplit(['/', '\\']).next().unwrap_or(entry).into()
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Classification {
    New,
    Identical { file_id: i64 },
    AdditionalLocation { content_id: i64 },
    LocationNeedsRefresh { file_id: i64 },
    SameNameDifferentContent,
    Unreadable { reason: String },
}

#[derive(Debug, Clone)]
pub struct Candidate {
    pub(crate) source: Source,
    pub(crate) folder_roots: Vec<Arc<Path>>,
    pub(crate) adds_source_membership: bool,
    pub(crate) classification: Classification,
    pub(crate) hash: Option<blake3::Hash>,
    pub(crate) audio: Option<AudioInfo>,
    pub(crate) extraction_only: bool,
    pub(crate) size: Option<u64>,
    pub(crate) stamp: Option<SourceStamp>,
    pub(crate) tags: Option<Vec<ObservedTag>>,
    pub(crate) pictures: Vec<PictureLocation>,
}

impl Candidate {
    pub fn adds_source_membership(&self) -> bool {
        self.adds_source_membership
    }

    pub fn source(&self) -> &Source {
        &self.source
    }

    pub fn classification(&self) -> &Classification {
        &self.classification
    }

    pub fn content_hash(&self) -> Option<blake3::Hash> {
        self.hash
    }

    pub fn audio(&self) -> Option<&AudioInfo> {
        self.audio.as_ref()
    }

    pub fn title(&self) -> String {
        self.tag_text("title", StandardTagKey::TrackTitle)
            .unwrap_or_else(|| {
                let name = self.source.name();
                Path::new(name.as_ref())
                    .file_stem()
                    .and_then(|stem| stem.to_str())
                    .unwrap_or(&name)
                    .to_owned()
            })
    }

    pub(crate) fn tag_text(&self, field: &str, fallback: StandardTagKey) -> Option<String> {
        match &self.tags {
            Some(tags) => tags
                .iter()
                .find(|tag| tag.field == field && !tag.value.trim().is_empty())
                .map(|tag| tag.value.clone()),
            None => self
                .audio
                .as_ref()
                .and_then(|audio| audio.tag_text(fallback)),
        }
    }

    fn inspect(&mut self, inspection: Option<Inspection>) {
        let Some(inspection) = inspection else { return };
        let mut tags = Vec::new();
        for (key, field) in crate::TAG_FIELDS {
            for (index, value) in inspection
                .fields
                .get(key)
                .into_iter()
                .flatten()
                .enumerate()
            {
                let ItemValue::Text(value) = value else {
                    continue;
                };
                let candidate = inspection.encoding_candidates.iter().find(|candidate| {
                    &candidate.key == key && candidate.original_text.trim_end() == value.trim_end()
                });
                tags.push(ObservedTag {
                    field,
                    index,
                    value: candidate.map_or_else(|| value.clone(), |tag| tag.shift_jis.clone()),
                    original_bytes: candidate.map(|tag| tag.original_bytes.clone()),
                });
            }
        }
        self.tags = Some(tags);
        self.pictures
            .extend(inspection.artwork.into_iter().map(|art| {
                let source = match &art.source {
                    ArtworkSource::Embedded(tag) => PictureSource::Embedded(*tag),
                    ArtworkSource::Sidecar(path) => {
                        PictureSource::Sidecar(Source::File(path.clone()))
                    }
                };
                PictureLocation::new(source, art)
            }));
    }

    /// For ZIP entries this is the uncompressed size.
    pub fn size(&self) -> Option<u64> {
        self.size
    }

    /// For ZIP entries this is the outer archive's filesystem modification time.
    pub fn modified(&self) -> Option<SystemTime> {
        self.stamp.map(|stamp| stamp.modified)
    }

    fn unreadable(source: Source, error: impl ToString) -> Self {
        Self {
            source,
            folder_roots: Vec::new(),
            adds_source_membership: false,
            classification: Classification::Unreadable {
                reason: error.to_string(),
            },
            hash: None,
            audio: None,
            extraction_only: false,
            size: None,
            stamp: None,
            tags: None,
            pictures: Vec::new(),
        }
    }

    fn hashed(
        source: Source,
        hash: blake3::Hash,
        size: u64,
        stamp: SourceStamp,
        result: Result<AudioInfo, symphonia::core::errors::Error>,
    ) -> Self {
        let (classification, audio) = match result {
            Ok(audio) => (Classification::New, Some(audio)),
            Err(error) => (
                Classification::Unreadable {
                    reason: error.to_string(),
                },
                None,
            ),
        };
        Self {
            source,
            folder_roots: Vec::new(),
            adds_source_membership: false,
            classification,
            hash: Some(hash),
            audio,
            extraction_only: false,
            size: Some(size),
            stamp: Some(stamp),
            tags: None,
            pictures: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ObservedTag {
    pub field: &'static str,
    pub index: usize,
    pub value: String,
    pub original_bytes: Option<Vec<u8>>,
}

#[derive(Debug, Clone)]
pub(crate) enum PictureSource {
    Embedded(TagType),
    Sidecar(Source),
}

#[derive(Debug, Clone)]
pub(crate) struct PictureLocation {
    pub source: PictureSource,
    pub dimensions: Option<Resolution>,
    pub effective_resolution: Option<Resolution>,
}

impl PictureLocation {
    fn new(source: PictureSource, art: Artwork) -> Self {
        Self {
            source,
            dimensions: art.dimensions,
            effective_resolution: art.effective_resolution,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SourceStamp {
    pub(crate) size: u64,
    pub(crate) modified: SystemTime,
}

impl SourceStamp {
    pub(crate) fn read(metadata: Metadata) -> io::Result<Self> {
        if !metadata.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "source is no longer a regular file",
            ));
        }
        Ok(Self {
            size: metadata.len(),
            modified: metadata.modified()?,
        })
    }

    fn verify(self, path: &Path) -> io::Result<()> {
        if Self::read(fs::metadata(path)?)? != self {
            return Err(io::Error::other("source changed during scan"));
        }
        Ok(())
    }
}

type ScanError = Box<dyn Error>;

pub(crate) fn scan_paths<I, P>(
    paths: I,
    mut progress: impl FnMut(usize),
    mut video_probe: impl FnMut(&Path) -> Result<AudioInfo, String>,
) -> Vec<Candidate>
where
    I: IntoIterator<Item = P>,
    P: AsRef<Path>,
{
    let mut candidates = Vec::new();
    let mut pending = Vec::new();
    for path in paths {
        match std::path::absolute(path.as_ref()) {
            Ok(path) => pending.push((path, None)),
            Err(error) => candidates.push(Candidate::unreadable(
                Source::File(path.as_ref().into()),
                error,
            )),
        }
    }
    pending.reverse();
    let mut dirs = HashSet::new();
    let mut files = HashMap::new();
    let mut folder_pictures = HashMap::new();
    let mut processed = 0;
    let mut advance = |count| {
        processed += count;
        if count > 0 {
            progress(processed);
        }
    };
    advance(candidates.len());
    while let Some((path, folder_root)) = pending.pop() {
        let before = candidates.len();
        match fs::metadata(&path) {
            Ok(metadata) if metadata.is_dir() => {
                let root = folder_root
                    .unwrap_or_else(|| Arc::from(path.components().collect::<PathBuf>()));
                if let Err(error) =
                    enqueue_directory(&path, &root, &mut dirs, &mut pending, &mut candidates)
                {
                    candidates.push(Candidate::unreadable(Source::File(path), error));
                }
            }
            Ok(metadata) if metadata.is_file() => {
                let range = files.entry(path.clone()).or_insert_with(|| {
                    if let Err(error) = scan_file(
                        &path,
                        &mut candidates,
                        &mut folder_pictures,
                        || advance(1),
                        &mut video_probe,
                    ) {
                        candidates.push(Candidate::unreadable(Source::File(path), error));
                        advance(1);
                    }
                    before..candidates.len()
                });
                if let Some(root) = folder_root {
                    for candidate in &mut candidates[range.clone()] {
                        candidate.folder_roots.push(Arc::clone(&root));
                    }
                }
                continue;
            }
            Ok(_) => candidates.push(Candidate::unreadable(
                Source::File(path),
                "not a regular file or directory",
            )),
            Err(error) => candidates.push(Candidate::unreadable(Source::File(path), error)),
        }
        advance(candidates.len() - before);
    }
    candidates
}

fn enqueue_directory(
    path: &Path,
    root: &Arc<Path>,
    dirs: &mut HashSet<(PathBuf, Arc<Path>)>,
    pending: &mut Vec<(PathBuf, Option<Arc<Path>>)>,
    candidates: &mut Vec<Candidate>,
) -> io::Result<()> {
    if !dirs.insert((path.canonicalize()?, Arc::clone(root))) {
        return Ok(());
    }
    let mut children = Vec::new();
    for entry in path.read_dir()? {
        match entry {
            Ok(entry) => match entry.file_type() {
                Ok(kind) if kind.is_file() || kind.is_dir() => children.push(entry.path()),
                Ok(_) => {}
                Err(error) => {
                    candidates.push(Candidate::unreadable(Source::File(entry.path()), error))
                }
            },
            Err(error) => candidates.push(Candidate::unreadable(Source::File(path.into()), error)),
        }
    }
    children.sort_unstable();
    pending.extend(
        children
            .into_iter()
            .rev()
            .map(|path| (path, Some(Arc::clone(root)))),
    );
    Ok(())
}

fn scan_file(
    path: &Path,
    candidates: &mut Vec<Candidate>,
    folder_pictures: &mut HashMap<PathBuf, Vec<PictureLocation>>,
    mut on_probe: impl FnMut(),
    video_probe: &mut impl FnMut(&Path) -> Result<AudioInfo, String>,
) -> Result<(), ScanError> {
    let mut file = File::open(path)?;
    let stamp = SourceStamp::read(file.metadata()?)?;
    let extension = path.extension().and_then(|value| value.to_str());
    let mut signature = [0; 4];
    match file.read_exact(&mut signature) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {}
        Err(error) => return Err(error.into()),
    }
    file.rewind()?;
    if extension.is_some_and(|ext| ext.eq_ignore_ascii_case("zip"))
        || matches!(&signature, b"PK\x03\x04" | b"PK\x05\x06" | b"PK\x07\x08")
    {
        let entries = scan_archive(path, &file, stamp, &mut on_probe)?;
        stamp.verify(path)?;
        candidates.extend(entries);
    } else {
        let hash = hash_bytes(BufReader::new(&mut file), stamp.size)?;
        file.rewind()?;
        let audio = probe(Box::new(file), extension);
        let mut candidate =
            Candidate::hashed(Source::File(path.into()), hash, stamp.size, stamp, audio);
        if candidate.audio.is_some() {
            candidate.inspect(
                File::open(path)
                    .ok()
                    .and_then(|file| an_tags::inspect_reader(BufReader::new(file)).ok()),
            );
            let directory = path.parent().unwrap_or(Path::new("."));
            let pictures = folder_pictures.entry(directory.into()).or_insert_with(|| {
                an_tags::inspect_sidecars(path)
                    .unwrap_or_default()
                    .into_iter()
                    .filter_map(|art| {
                        let ArtworkSource::Sidecar(path) = &art.source else {
                            return None;
                        };
                        Some(PictureLocation::new(
                            PictureSource::Sidecar(Source::File(path.clone())),
                            art,
                        ))
                    })
                    .collect()
            });
            candidate.pictures.extend(pictures.iter().cloned());
        } else if extension.is_some_and(is_video_extension) {
            match video_probe(path) {
                Ok(audio) => {
                    candidate.audio = Some(audio);
                    candidate.extraction_only = true;
                    candidate.classification = Classification::New;
                }
                Err(reason) => candidate.classification = Classification::Unreadable { reason },
            }
        }
        stamp.verify(path)?;
        candidates.push(candidate);
        on_probe();
    }
    Ok(())
}

fn is_video_extension(extension: &str) -> bool {
    matches!(
        extension.to_ascii_lowercase().as_str(),
        "avi"
            | "flv"
            | "m2t"
            | "m2ts"
            | "m4v"
            | "mkv"
            | "mov"
            | "mp4"
            | "mpeg"
            | "mpg"
            | "mts"
            | "ogv"
            | "ts"
            | "vob"
            | "webm"
            | "wmv"
            | "3gp"
            | "3g2"
    )
}

fn scan_archive(
    path: &Path,
    file: &File,
    stamp: SourceStamp,
    on_probe: &mut impl FnMut(),
) -> Result<Vec<Candidate>, ScanError> {
    let mut archive = ZipArchive::new(file.try_clone()?)?;
    let mut entries = Vec::new();
    let mut sidecars: HashMap<String, Vec<PictureLocation>> = HashMap::new();
    for index in 0..archive.len() {
        let entry_name = archive
            .name_for_index(index)
            .ok_or(zip::result::ZipError::FileNotFound)?;
        let source = Source::ZipEntry {
            archive: path.into(),
            index,
            entry: entry_name.into(),
        };
        let result = (|| -> Result<_, ScanError> {
            let mut entry = archive.by_index(index)?;
            if !entry.is_file() {
                return Ok(None);
            }
            let name = source.name();
            let picture = an_tags::inspect_sidecar(Path::new(name.as_ref()), || {
                let mut bytes = Vec::new();
                (&mut entry)
                    .take(32 * 1024 * 1024 + 1)
                    .read_to_end(&mut bytes)?;
                if bytes.len() as u64 != entry.size() || bytes.len() > 32 * 1024 * 1024 {
                    return Err(io::Error::other("invalid or oversized ZIP artwork"));
                }
                Ok(bytes)
            });
            if let Some(art) = picture? {
                sidecars
                    .entry(archive_folder(entry.name()).into())
                    .or_default()
                    .push(PictureLocation::new(
                        PictureSource::Sidecar(source.clone()),
                        art,
                    ));
                return Ok(None);
            }
            let size = entry.size();
            let hash = hash_bytes(&mut entry, size)?;
            let zip_source = ZipSource::new(file.try_clone()?, &entry)?;
            let extension = Path::new(name.as_ref())
                .extension()
                .and_then(|value| value.to_str());
            let audio = probe(Box::new(zip_source), extension);
            let inspection = if audio.is_ok() {
                an_tags::inspect_reader(BufReader::new(ZipSource::new(file.try_clone()?, &entry)?))
                    .ok()
            } else {
                None
            };
            Ok(Some((hash, size, audio, inspection)))
        })();
        match result {
            Ok(Some((hash, size, audio, inspection))) => {
                let mut candidate = Candidate::hashed(source, hash, size, stamp, audio);
                candidate.inspect(inspection);
                entries.push(candidate);
                on_probe();
            }
            Ok(None) => {}
            Err(error) => {
                entries.push(Candidate::unreadable(source, error));
                on_probe();
            }
        }
    }
    for candidate in entries
        .iter_mut()
        .filter(|candidate| candidate.audio.is_some())
    {
        if let Source::ZipEntry { entry, .. } = &candidate.source {
            let mut folder = archive_folder(entry);
            loop {
                if let Some(pictures) = sidecars.get(folder) {
                    candidate.pictures.extend(pictures.iter().cloned());
                    break;
                }
                if folder.is_empty() {
                    break;
                }
                folder = archive_folder(folder);
            }
        }
    }
    Ok(entries)
}

pub(crate) fn archive_folder(entry: &str) -> &str {
    entry
        .rsplit_once(['/', '\\'])
        .map_or("", |(folder, _)| folder)
}

fn hash_bytes(reader: impl Read, expected_size: u64) -> io::Result<blake3::Hash> {
    let mut hasher = blake3::Hasher::new();
    let size = io::copy(
        &mut reader.take(expected_size.saturating_add(1)),
        &mut hasher,
    )?;
    if size != expected_size {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "source size differs from its metadata",
        ));
    }
    Ok(hasher.finalize())
}
