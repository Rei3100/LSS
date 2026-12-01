use std::{
    collections::HashMap,
    fs::{self, File},
    io::{self, BufReader},
    path::{Path, PathBuf},
    sync::Arc,
};

use an_core::{Source, TAG_FIELDS, TagChange, TagSnapshot, open_zip_audio};
use an_tags::{ArtworkSource, FileType, Inspection, ItemValue, Picture, PictureType};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde::Serialize;
use tauri::{State, ipc::Channel};

use super::{CommandResult, Desktop, blocking, message};

#[tauri::command]
pub async fn tag_snapshots(
    state: State<'_, Arc<Desktop>>,
    ids: Vec<i64>,
) -> CommandResult<Vec<TagSnapshot>> {
    blocking(state, move |desktop| {
        desktop.catalogue()?.tag_snapshots(&ids).map_err(message)
    })
    .await
}

#[tauri::command]
pub async fn apply_tags(
    state: State<'_, Arc<Desktop>>,
    changes: Vec<TagChange>,
) -> CommandResult<bool> {
    blocking(state, move |desktop| {
        let mut undo = desktop.tag_undo.lock().map_err(message)?;
        if !changes.is_empty() {
            *undo = desktop
                .catalogue()?
                .change_tags(&changes)
                .map_err(message)?;
        }
        Ok(!undo.is_empty())
    })
    .await
}

#[tauri::command]
pub async fn undo_tags(state: State<'_, Arc<Desktop>>) -> CommandResult<bool> {
    blocking(state, move |desktop| {
        let mut undo = desktop.tag_undo.lock().map_err(message)?;
        if undo.is_empty() {
            return Ok(false);
        }
        desktop.catalogue()?.change_tags(&undo).map_err(message)?;
        undo.clear();
        Ok(true)
    })
    .await
}

fn inspect(source: &Source) -> CommandResult<Inspection> {
    match source {
        Source::File(path) => {
            let reader = File::open(path).map_err(message)?;
            let mut result = an_tags::inspect_reader(BufReader::new(reader)).map_err(message)?;
            let mut sidecars = Vec::new();
            let folder = path
                .parent()
                .filter(|path| !path.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            for entry in fs::read_dir(folder).map_err(message)?.flatten() {
                let path = entry.path();
                if entry.file_type().is_ok_and(|kind| kind.is_file())
                    && let Ok(Some(art)) =
                        an_tags::inspect_image_sidecar(&path, || read_sidecar(File::open(&path)?))
                {
                    sidecars.push((path, art));
                }
            }
            sidecars.sort_by(|(left, _), (right, _)| left.cmp(right));
            result
                .artwork
                .extend(sidecars.into_iter().map(|(_, art)| art));
            Ok(result)
        }
        Source::ZipEntry {
            archive,
            index,
            entry,
        } => {
            let reader = open_zip_audio(archive, *index, entry).map_err(message)?;
            let mut result = an_tags::inspect_reader(BufReader::new(reader)).map_err(message)?;
            let mut zip =
                zip::ZipArchive::new(File::open(archive).map_err(message)?).map_err(message)?;
            let folder = |name: &str| {
                name.rsplit_once(['/', '\\'])
                    .map_or("", |(parent, _)| parent)
                    .to_owned()
            };
            let parent = folder(entry);
            for index in 0..zip.len() {
                let Some(name) = zip
                    .name_for_index(index)
                    .filter(|name| folder(name) == parent)
                else {
                    continue;
                };
                let name = name.rsplit(['/', '\\']).next().unwrap_or(name).to_owned();
                if let Some(art) = an_tags::inspect_image_sidecar(Path::new(&name), || {
                    let entry = zip.by_index(index)?;
                    if !entry.is_file() {
                        return Err(io::Error::other("ZIP artwork is not a file"));
                    }
                    read_sidecar(entry)
                })
                .ok()
                .flatten()
                {
                    result.artwork.push(art);
                }
            }
            Ok(result)
        }
    }
}

fn read_sidecar(reader: impl io::Read) -> io::Result<Vec<u8>> {
    use io::Read;
    const LIMIT: usize = 32 * 1024 * 1024;
    let mut bytes = Vec::new();
    reader.take(LIMIT as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > LIMIT {
        return Err(io::Error::other("artwork exceeds 32 MiB"));
    }
    Ok(bytes)
}

fn art_id(picture: &Picture) -> String {
    blake3::hash(picture.data()).to_hex().to_string()
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtworkRow {
    id: String,
    label: String,
    width: Option<u32>,
    height: Option<u32>,
    effective_width: Option<u32>,
    effective_height: Option<u32>,
    thumbnail: Option<String>,
}

fn thumbnail(cache: &Path, id: &str, picture: &Picture) -> CommandResult<String> {
    let path = cache.join(format!("{id}.png"));
    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            use std::io::Cursor;
            let image = image::load_from_memory(picture.data()).map_err(message)?;
            let mut bytes = Cursor::new(Vec::new());
            image
                .thumbnail(320, 320)
                .write_to(&mut bytes, image::ImageFormat::Png)
                .map_err(message)?;
            let bytes = bytes.into_inner();
            fs::create_dir_all(cache).map_err(message)?;
            let staging = tempfile::NamedTempFile::new_in(cache).map_err(message)?;
            fs::write(staging.path(), &bytes).map_err(message)?;
            match staging.persist_noclobber(&path) {
                Ok(_) => (),
                Err(error) if error.error.kind() == io::ErrorKind::AlreadyExists => (),
                Err(error) => return Err(message(error)),
            }
            bytes
        }
        Err(error) => return Err(message(error)),
    };
    Ok(format!("data:image/png;base64,{}", STANDARD.encode(bytes)))
}

pub(super) fn library_thumbnail(desktop: &Desktop, id: i64) -> CommandResult<Option<String>> {
    let catalogue = desktop.catalogue()?;
    let cache = desktop.database.with_file_name("artwork-preview-v1");
    if id < 0 {
        let Some(track) = catalogue.extraction_playback(-id).map_err(message)? else {
            return Ok(None);
        };
        let embedded = embedded_artwork(&track.hit.source)?;
        return Ok(embedded
            .artwork
            .first()
            .and_then(|art| thumbnail(&cache, &art_id(&art.picture), &art.picture).ok()));
    }
    let Some(track) = catalogue.playable_track(id).map_err(message)? else {
        return Ok(None);
    };
    let registered = catalogue
        .registered_artwork(track.hit.file_id)
        .map_err(message)?;
    let embedded = registered
        .iter()
        .any(|(_, source)| source.is_none())
        .then(|| embedded_artwork(&track.hit.source).ok())
        .flatten();
    let mut candidates = Vec::new();
    for (index, source) in registered {
        let picture = match source {
            None => embedded
                .as_ref()
                .and_then(|inspection| inspection.artwork.get(index))
                .map(|art| art.picture.clone()),
            Some(Source::File(path)) => {
                an_tags::inspect_image_sidecar(&path, || read_sidecar(File::open(&path)?))
                    .ok()
                    .flatten()
                    .map(|art| art.picture)
            }
            Some(Source::ZipEntry {
                archive,
                index,
                entry,
            }) => an_tags::inspect_image_sidecar(Path::new(&entry), || {
                let mut zip = zip::ZipArchive::new(File::open(archive)?)?;
                let image = zip.by_index(index)?;
                if image.name() != entry || !image.is_file() {
                    return Err(io::Error::other("registered ZIP artwork is unavailable"));
                }
                read_sidecar(image)
            })
            .ok()
            .flatten()
            .map(|art| art.picture),
        };
        if let Some(picture) = picture {
            candidates.push(picture);
        }
    }
    candidates.sort_by_key(|picture| picture.pic_type() != PictureType::CoverFront);
    Ok(candidates
        .into_iter()
        .find_map(|picture| thumbnail(&cache, &art_id(&picture), &picture).ok()))
}

fn embedded_artwork(source: &Source) -> CommandResult<Inspection> {
    match source {
        Source::File(path) => {
            an_tags::inspect_reader(BufReader::new(File::open(path).map_err(message)?))
        }
        Source::ZipEntry {
            archive,
            index,
            entry,
        } => an_tags::inspect_reader(BufReader::new(
            open_zip_audio(archive, *index, entry).map_err(message)?,
        )),
    }
    .map_err(message)
}

#[tauri::command]
pub async fn tag_artwork(
    state: State<'_, Arc<Desktop>>,
    id: i64,
) -> CommandResult<Vec<ArtworkRow>> {
    blocking(state, move |desktop| {
        let track = desktop
            .catalogue()?
            .playable_track(id)
            .map_err(message)?
            .ok_or("The original audio is unavailable")?;
        let cache = desktop.database.with_file_name("artwork-preview-v1");
        Ok(inspect(&track.hit.source)?
            .artwork
            .iter()
            .map(|art| {
                let id = art_id(&art.picture);
                let label = match &art.source {
                    ArtworkSource::Embedded(tag) => {
                        format!("{tag:?} / {:?}", art.picture.pic_type())
                    }
                    ArtworkSource::Sidecar(path) => path
                        .file_name()
                        .unwrap_or(path.as_os_str())
                        .to_string_lossy()
                        .into_owned(),
                };
                ArtworkRow {
                    thumbnail: thumbnail(&cache, &id, &art.picture).ok(),
                    id,
                    label,
                    width: art.dimensions.map(|size| size.width),
                    height: art.dimensions.map(|size| size.height),
                    effective_width: art.effective_resolution.map(|size| size.width),
                    effective_height: art.effective_resolution.map(|size| size.height),
                }
            })
            .collect())
    })
    .await
}

fn output_path(folder: &Path, name: &Path, id: i64) -> PathBuf {
    let base = name
        .file_stem()
        .unwrap_or(name.as_os_str())
        .to_string_lossy();
    let ext = name
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or_default();
    let suffix = if ext.is_empty() {
        String::new()
    } else {
        format!(".{ext}")
    };
    for copy in 1.. {
        let path = if copy == 1 {
            folder.join(format!("{base} - {id}{suffix}"))
        } else {
            folder.join(format!("{base} - {id} ({copy}){suffix}"))
        };
        if !path.exists() {
            return path;
        }
    }
    unreachable!()
}

pub(super) fn export_track(
    source: &Source,
    tags: &TagSnapshot,
    folder: &Path,
    artwork: Option<&str>,
) -> CommandResult<PathBuf> {
    let inspection = inspect(source)?;
    let mut fields = inspection.fields;
    for (key, field) in TAG_FIELDS {
        if let Some(values) = tags.overrides.get(*field) {
            fields.remove(key);
            if !values.is_empty() {
                fields.insert(
                    key.clone(),
                    values.iter().cloned().map(ItemValue::Text).collect(),
                );
            }
        }
    }
    // Older ID3 text may already be shown decoded in the catalogue.
    // Apply that observation to the corresponding source values on the copy.
    for (key, field) in TAG_FIELDS {
        if tags.overrides.contains_key(*field) {
            continue;
        }
        if let (Some(values), Some(candidates)) = (fields.get_mut(key), tags.encodings.get(*field))
        {
            for (index, value) in values
                .iter_mut()
                .filter(|value| matches!(value, ItemValue::Text(_)))
                .enumerate()
            {
                if let Some(candidate) = candidates.iter().find(|candidate| {
                    candidate.index == index
                        && value
                            .text()
                            .is_some_and(|text| text.trim_end() == candidate.original.trim_end())
                }) {
                    *value = ItemValue::Text(candidate.shift_jis.clone());
                }
            }
        }
    }
    let pictures = if let Some(id) = artwork {
        let selected = inspection
            .artwork
            .iter()
            .find(|art| art_id(&art.picture) == id)
            .ok_or("The selected artwork is unavailable")?;
        let kind = if inspection.format == FileType::Mp4 {
            PictureType::Other
        } else {
            PictureType::CoverFront
        };
        let picture = Picture::new_unchecked(
            kind,
            selected.picture.mime_type().cloned(),
            None,
            selected.picture.data().to_vec(),
        );
        vec![picture]
    } else {
        inspection
            .artwork
            .into_iter()
            .filter_map(|art| match art.source {
                ArtworkSource::Embedded(_) => Some(art.picture),
                ArtworkSource::Sidecar(_) => None,
            })
            .collect()
    };

    let extracted;
    let original = match source {
        Source::File(path) => path.as_path(),
        Source::ZipEntry {
            archive,
            index,
            entry,
        } => {
            let mut reader = open_zip_audio(archive, *index, entry).map_err(message)?;
            let mut file = tempfile::NamedTempFile::new_in(folder).map_err(message)?;
            io::copy(&mut reader, file.as_file_mut()).map_err(message)?;
            extracted = file;
            extracted.path()
        }
    };
    let name = source.name();
    let path = output_path(folder, Path::new(name.as_ref()), tags.id);
    an_tags::export(original, &path, &fields, &pictures).map_err(message)?;
    Ok(path)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportResult {
    id: i64,
    title: String,
    path: Option<PathBuf>,
    error: Option<String>,
}

#[tauri::command]
pub async fn export_tags(
    state: State<'_, Arc<Desktop>>,
    ids: Vec<i64>,
    folder: PathBuf,
    artwork: HashMap<i64, String>,
    progress: Channel<ExportResult>,
) -> CommandResult<()> {
    blocking(state, move |desktop| {
        an_tags::check_ffprobe().map_err(message)?;
        if !folder.is_absolute() || !folder.is_dir() {
            return Err("Choose an existing export folder".into());
        }
        let catalogue = desktop.catalogue()?;
        for tags in catalogue.tag_snapshots(&ids).map_err(message)? {
            let result = (|| {
                let track = catalogue
                    .playable_track(tags.id)
                    .map_err(message)?
                    .ok_or("The original audio is unavailable")?;
                export_track(
                    &track.hit.source,
                    &tags,
                    &folder,
                    artwork.get(&tags.id).map(String::as_str),
                )
            })();
            let (path, error) = match result {
                Ok(path) => (Some(path), None),
                Err(error) => (None, Some(error)),
            };
            let _ = progress.send(ExportResult {
                id: tags.id,
                title: tags.title,
                path,
                error,
            });
        }
        Ok(())
    })
    .await
}
