use super::{Catalogue, CatalogueError, TrackDetails, decode_path, encode_path};
use crate::import::{Candidate, Source, archive_folder};
use rusqlite::{Connection, params};
use std::path::{Path, PathBuf};

#[derive(Debug)]
pub struct SourceGroup {
    pub id: i64,
    pub path: PathBuf,
    pub is_archive: bool,
}

#[derive(Debug)]
pub struct SourceGroupTrack {
    pub track: TrackDetails,
    pub sub_folder: Option<String>,
}

pub struct SourceGroupTrackPage {
    pub rows: Vec<SourceGroupTrack>,
    pub total: u64,
}

impl Catalogue {
    pub fn source_groups(&self) -> Result<Vec<SourceGroup>, CatalogueError> {
        let mut statement = self.conn.prepare_cached(
            "SELECT id, path, is_archive FROM source_group ORDER BY path, is_archive",
        )?;
        Ok(statement
            .query_map([], |row| {
                Ok(SourceGroup {
                    id: row.get(0)?,
                    path: decode_path(row.get_ref(1)?.as_blob()?)?.into(),
                    is_archive: row.get(2)?,
                })
            })?
            .collect::<rusqlite::Result<_>>()?)
    }
}

fn memberships(candidate: &Candidate) -> impl Iterator<Item = (&Path, bool, Option<&str>)> {
    let archive = match candidate.source() {
        Source::ZipEntry { archive, entry, .. } => Some((archive.as_path(), archive_folder(entry))),
        Source::File(_) => None,
    };
    candidate
        .folder_roots
        .iter()
        .map(move |root| {
            (
                root.as_ref(),
                false,
                archive.map(|(_, sub_folder)| sub_folder),
            )
        })
        .chain(archive.map(|(path, sub_folder)| (path, true, Some(sub_folder))))
}

pub(super) fn has_new_membership(
    conn: &Connection,
    candidate: &Candidate,
    file_id: i64,
) -> rusqlite::Result<bool> {
    for (path, is_archive, _) in memberships(candidate) {
        if !conn
            .prepare_cached(
                "SELECT 1 FROM source_group g JOIN source_group_location m ON m.group_id = g.id
                 WHERE g.path = ?1 AND g.is_archive = ?2 AND m.location_id = ?3",
            )?
            .exists(params![encode_path(path), is_archive, file_id])?
        {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(super) fn store_memberships(
    conn: &Connection,
    candidate: &Candidate,
    file_id: i64,
) -> rusqlite::Result<bool> {
    let mut added = 0;
    for (path, is_archive, sub_folder) in memberships(candidate) {
        let relative_path = candidate
            .source()
            .path()
            .strip_prefix(path)
            .unwrap_or_else(|_| candidate.source().path())
            .to_string_lossy();
        let path = encode_path(path);
        conn.prepare_cached(
            "INSERT INTO source_group (path, is_archive) VALUES (?1, ?2)
             ON CONFLICT(path, is_archive) DO NOTHING",
        )?
        .execute(params![path, is_archive])?;
        added += conn
            .prepare_cached(
            "INSERT INTO source_group_location (group_id, location_id, sub_folder, relative_path)
             SELECT id, ?3, ?4, ?5 FROM source_group WHERE path = ?1 AND is_archive = ?2
             ON CONFLICT(group_id, location_id) DO NOTHING",
            )?
        .execute(params![path, is_archive, file_id, sub_folder, relative_path])?;
    }
    Ok(added > 0)
}
