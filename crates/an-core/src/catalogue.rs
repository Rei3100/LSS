use std::collections::HashMap;
use std::ffi::OsString;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use rusqlite::{Connection, OptionalExtension, Row, TransactionBehavior, params};
use symphonia::core::meta::StandardTagKey;
use unicode_normalization::UnicodeNormalization;

use crate::import::{Candidate, Classification, PictureSource, Source, SourceStamp, scan_paths};

#[path = "catalogue_tags.rs"]
mod tags;
pub use tags::{TAG_FIELDS, TagChange, TagSnapshot};

#[path = "catalogue_source_groups.rs"]
mod source_groups;
pub use source_groups::*;
#[path = "catalogue_regions.rs"]
mod regions;
pub use regions::SavedRegion;

const MIGRATIONS: &[&str] = &[
    include_str!("../migrations/001_catalogue.sql"),
    include_str!("../migrations/002_search.sql"),
    include_str!("../migrations/003_content_locations.sql"),
    include_str!("../migrations/004_extraction.sql"),
    include_str!("../migrations/005_listening.sql"),
    include_str!("../migrations/006_source_groups.sql"),
    include_str!("../migrations/007_extraction_sources.sql"),
];

#[derive(Debug, thiserror::Error)]
pub enum CatalogueError {
    #[error("unsupported tag field {0}")]
    InvalidTagField(String),
    #[error("the tag corrections changed since this preview")]
    TagConflict,
    #[error("the sample range must be nonempty and within a track with known audio bounds")]
    InvalidRegion,
    #[error("no readable audio location for track {0}")]
    RegionSourceUnavailable(i64),
    #[error(transparent)]
    RegionDecode(#[from] crate::NativeAudioError),
    #[error(transparent)]
    Sqlite(#[from] rusqlite::Error),
    #[error("catalogue migration would leave invalid foreign keys")]
    MigrationForeignKeys,
    #[error("unsupported catalogue schema version {0}")]
    UnsupportedSchema(i64),
    #[error("SQLite returned journal mode {0:?} when WAL was requested")]
    WalUnavailable(String),
    #[error("unreadable import candidate {source_ref:?}: {reason}")]
    UnreadableCandidate { source_ref: Source, reason: String },
    #[error("could not verify import source {path:?}: {error}")]
    SourceMetadata {
        path: PathBuf,
        #[source]
        error: io::Error,
    },
    #[error("import source changed after scanning: {0:?}")]
    SourceChanged(PathBuf),
    #[error("import metadata is outside SQLite's integer range")]
    IntegerRange(#[from] std::num::TryFromIntError),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Registration {
    Registered { file_id: i64, track_id: i64 },
    AlreadyPresent { file_id: i64 },
    LocationAdded { file_id: i64, content_id: i64 },
    SourceMembershipAdded { file_id: i64 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchHit {
    pub track_id: i64,
    pub file_id: i64,
    pub source: Source,
    pub title: String,
    pub artist: Option<String>,
    pub album: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackDetails {
    pub hit: SearchHit,
    pub extraction_only: bool,
    pub codec: String,
    pub sample_rate: Option<u32>,
    pub channels: Option<u32>,
    pub bit_depth: Option<u32>,
    pub duration_samples: Option<u64>,
    pub size: u64,
    pub recording_id: Option<i64>,
    pub release_id: Option<i64>,
}

pub struct TrackPage {
    pub rows: Vec<TrackDetails>,
    pub total: u64,
}

const TRACK_COLUMNS: &str = "t.id, f.id, f.path, f.archive_entry, f.archive_index,
    CASE WHEN EXISTS (SELECT 1 FROM track_tag_override WHERE track_id=t.id AND field='title')
         THEN coalesce((SELECT value FROM track_tag_override WHERE track_id=t.id AND field='title' ORDER BY value_index LIMIT 1), '')
         ELSE coalesce((SELECT value FROM observed_tag WHERE content_id=t.content_id AND field='title' ORDER BY value_index LIMIT 1), t.title) END,
    coalesce(
      CASE WHEN EXISTS (SELECT 1 FROM track_tag_override WHERE track_id=t.id AND field='artist')
           THEN (SELECT value FROM track_tag_override WHERE track_id=t.id AND field='artist' ORDER BY value_index LIMIT 1)
           ELSE coalesce(
             (SELECT value FROM observed_tag WHERE content_id=t.content_id AND field='artist' ORDER BY value_index LIMIT 1),
             CASE WHEN NOT EXISTS (SELECT 1 FROM observed_tag WHERE content_id=t.content_id AND field='artists') THEN t.artist END
           ) END,
      CASE WHEN EXISTS (SELECT 1 FROM track_tag_override WHERE track_id=t.id AND field='artists')
           THEN (SELECT value FROM track_tag_override WHERE track_id=t.id AND field='artists' ORDER BY value_index LIMIT 1)
           ELSE (SELECT value FROM observed_tag WHERE content_id=t.content_id AND field='artists' ORDER BY value_index LIMIT 1) END),
    CASE WHEN EXISTS (SELECT 1 FROM track_tag_override WHERE track_id=t.id AND field='album')
         THEN (SELECT value FROM track_tag_override WHERE track_id=t.id AND field='album' ORDER BY value_index LIMIT 1)
         ELSE coalesce((SELECT value FROM observed_tag WHERE content_id=t.content_id AND field='album' ORDER BY value_index LIMIT 1), t.album) END";
const DETAIL_COLUMNS: &str = "c.codec, c.sample_rate, c.channels, c.bit_depth,
    c.duration_samples, f.size, t.recording_id, t.release_id, c.extraction_only";
const TRACK_FROM: &str = "FROM track t JOIN content c ON c.id = t.content_id
    JOIN location f ON f.id = (SELECT id FROM location WHERE content_id = c.id ORDER BY missing, id LIMIT 1)";

/// A file-backed SQLite catalogue. Opening it applies pending schema migrations.
pub struct Catalogue {
    pub(crate) conn: Connection,
}

#[path = "catalogue_views.rs"]
mod views;
pub use views::*;

impl Catalogue {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, CatalogueError> {
        let mut conn = Connection::open(path)?;
        conn.busy_timeout(Duration::from_secs(5))?;
        conn.pragma_update(None, "foreign_keys", true)?;
        let mode: String = conn.query_row("PRAGMA journal_mode = WAL", [], |row| row.get(0))?;
        if !mode.eq_ignore_ascii_case("wal") {
            return Err(CatalogueError::WalUnavailable(mode));
        }
        migrate(&mut conn)?;
        Ok(Self { conn })
    }

    /// Recursively looks for audio and classifies it against already registered files.
    /// Byte equality takes precedence over a basename match. Candidate I/O and
    /// format failures are reported with the candidate so the rest can be scanned.
    pub fn scan<I, P>(&self, paths: I) -> Result<Vec<Candidate>, CatalogueError>
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>,
    {
        self.scan_with_progress(paths, |_| {})
    }

    /// Reports completed candidate probes as they happen, before classification
    /// against the catalogue. ZIP entries are counted individually.
    pub fn scan_with_progress<I, P>(
        &self,
        paths: I,
        progress: impl FnMut(usize),
    ) -> Result<Vec<Candidate>, CatalogueError>
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>,
    {
        self.scan_with_video_probe(paths, progress, crate::extraction::video_probe(self))
    }

    /// Scans with a caller-supplied, read-only probe for video files rejected by Symphonia.
    pub fn scan_with_video_probe<I, P>(
        &self,
        paths: I,
        progress: impl FnMut(usize),
        video_probe: impl FnMut(&Path) -> Result<crate::AudioInfo, String>,
    ) -> Result<Vec<Candidate>, CatalogueError>
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>,
    {
        let mut candidates = scan_paths(paths, progress, video_probe);
        let mut classify = self.conn.prepare_cached(
            "SELECT c.id,
                    l.id, coalesce(l.missing = 0 AND l.mtime = ?6 AND l.size = ?7, 0),
                    EXISTS(SELECT 1 FROM location WHERE name = ?2 AND missing = 0)
             FROM (SELECT 1) LEFT JOIN content c ON c.content_hash = ?1
             LEFT JOIN location l ON l.content_id = c.id AND l.path = ?3
                  AND l.archive_entry IS ?4 AND l.archive_index IS ?5",
        )?;
        for candidate in &mut candidates {
            if let (Some(hash), Some(stamp), Some(size), Some(_)) = (
                candidate.hash,
                candidate.stamp,
                candidate.size,
                &candidate.audio,
            ) {
                let (entry, index) = archive_parts(&candidate.source)?;
                let (content_id, file_id, current, same_name): (
                    Option<i64>,
                    Option<i64>,
                    bool,
                    bool,
                ) = classify.query_row(
                    params![
                        hash.as_bytes().as_slice(),
                        candidate.source.name().as_ref(),
                        encode_path(candidate.source.path()),
                        entry,
                        index,
                        milliseconds(stamp.modified)?,
                        i64::try_from(size)?
                    ],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
                )?;
                candidate.classification = match (content_id, file_id) {
                    (_, Some(file_id)) if current => Classification::Identical { file_id },
                    (_, Some(file_id)) => Classification::LocationNeedsRefresh { file_id },
                    (Some(content_id), None) => Classification::AdditionalLocation { content_id },
                    _ if same_name => Classification::SameNameDifferentContent,
                    _ => Classification::New,
                };
                if let Classification::Identical { file_id } = candidate.classification {
                    candidate.adds_source_membership =
                        source_groups::has_new_membership(&self.conn, candidate, file_id)?;
                }
            }
        }
        Ok(candidates)
    }

    /// Registers selected references atomically, returning results in selection order.
    /// Source metadata is checked before the write transaction. If an input is
    /// unreadable or its size or modification time changed, the batch is rejected.
    pub fn register<'a>(
        &mut self,
        candidates: impl IntoIterator<Item = &'a Candidate>,
    ) -> Result<Vec<Registration>, CatalogueError> {
        let mut prepared = Vec::new();
        let mut checked = HashMap::new();
        for candidate in candidates {
            let path = candidate.source.path();
            if let Classification::Unreadable { reason } = &candidate.classification {
                return Err(CatalogueError::UnreadableCandidate {
                    source_ref: candidate.source.clone(),
                    reason: reason.clone(),
                });
            }
            let actual = match checked.get(path) {
                Some(stamp) => *stamp,
                None => {
                    let stamp =
                        fs::metadata(path)
                            .and_then(SourceStamp::read)
                            .map_err(|error| CatalogueError::SourceMetadata {
                                path: path.into(),
                                error,
                            })?;
                    checked.insert(path, stamp);
                    stamp
                }
            };
            if candidate.stamp != Some(actual) {
                return Err(CatalogueError::SourceChanged(path.into()));
            }
            prepared.push(PreparedFile::new(candidate, actual.modified)?);
        }
        if prepared.is_empty() {
            return Ok(Vec::new());
        }

        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut results = Vec::with_capacity(prepared.len());
        let seen_at = milliseconds(SystemTime::now())?;
        for file in prepared {
            let hash = file.hash.as_bytes().as_slice();
            let new_content: Option<i64> = tx.prepare_cached(
                "INSERT INTO content (content_hash, codec, sample_rate, channels, bit_depth, duration_samples, extraction_only)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7) ON CONFLICT(content_hash) DO NOTHING RETURNING id",
            )?.query_row(params![hash, file.audio.codec, file.audio.sample_rate, file.audio.channels,
                file.audio.bit_depth, file.duration_samples, file.candidate.extraction_only], |row| row.get(0)).optional()?;
            let content_id = match new_content {
                Some(id) => id,
                None => tx
                    .prepare_cached("SELECT id FROM content WHERE content_hash = ?1")?
                    .query_row([hash], |row| row.get(0))?,
            };
            let new_location: Option<i64> = tx.prepare_cached(
                "INSERT INTO location (content_id, path, archive_entry, archive_index, name, size, mtime, last_seen_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8) ON CONFLICT DO NOTHING RETURNING id",
            )?.query_row(params![content_id, file.path, file.entry, file.index, file.name.as_ref(),
                file.size, file.mtime, seen_at], |row| row.get(0)).optional()?;
            let file_id = match new_location {
                Some(id) => id,
                None => tx.prepare_cached(
                    "UPDATE location SET size = ?5, mtime = ?6, last_seen_at = ?7, missing = 0
                     WHERE content_id = ?1 AND path = ?2 AND archive_entry IS ?3 AND archive_index IS ?4
                     RETURNING id",
                )?.query_row(params![content_id, file.path, file.entry, file.index, file.size,
                    file.mtime, seen_at], |row| row.get(0))?,
            };
            tx.prepare_cached(
                "UPDATE location SET missing = 1 WHERE path = ?1 AND archive_index IS ?2 AND id <> ?3",
            )?.execute(params![file.path, file.index, file_id])?;
            let track_id = if new_content.is_some() {
                Some(
                    tx.prepare_cached(
                        "INSERT INTO track (content_id, title, artist, album, title_normalized,
                         artist_normalized, album_normalized, registered_at_ms)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8) RETURNING id",
                    )?
                    .query_row(
                        params![
                            content_id,
                            file.title,
                            file.artist,
                            file.album,
                            file.title_normalized,
                            file.artist_normalized,
                            file.album_normalized,
                            seen_at,
                        ],
                        |row| row.get(0),
                    )?,
                )
            } else {
                None
            };
            store_observations(&tx, file.candidate, content_id, file_id, track_id)?;
            let membership_added = source_groups::store_memberships(&tx, file.candidate, file_id)?;
            results.push(match (track_id, new_location) {
                (Some(track_id), _) => Registration::Registered { file_id, track_id },
                (None, Some(_)) => Registration::LocationAdded {
                    file_id,
                    content_id,
                },
                (None, None) if membership_added => Registration::SourceMembershipAdded { file_id },
                (None, None) => Registration::AlreadyPresent { file_id },
            });
        }
        tx.commit()?;
        Ok(results)
    }

    /// Searches literal substrings of title, artist and album in track ID order.
    /// Uses Unicode character count after normalization to select the search path.
    pub fn search(
        &self,
        query: &str,
        limit: u32,
        offset: u32,
    ) -> Result<Vec<SearchHit>, CatalogueError> {
        let Some((predicate, pattern)) = search_filter(query) else {
            return Ok(Vec::new());
        };
        if limit == 0 {
            return Ok(Vec::new());
        }
        let sql = format!(
            "SELECT {TRACK_COLUMNS} {TRACK_FROM} {predicate} ORDER BY t.id LIMIT ?2 OFFSET ?3"
        );
        let mut statement = self.conn.prepare_cached(&sql)?;
        let hits = statement.query_map(params![pattern, limit, offset], search_hit)?;
        Ok(hits.collect::<rusqlite::Result<_>>()?)
    }

    /// Selects IDs in the same order and filter as the library grid.
    pub fn track_ids(
        &self,
        query: &str,
        offset: u32,
        limit: u32,
    ) -> Result<Vec<i64>, CatalogueError> {
        let (predicate, pattern) = if query.trim().is_empty() {
            ("", None)
        } else if let Some((predicate, pattern)) = search_filter(query) {
            (predicate, Some(pattern))
        } else {
            return Ok(Vec::new());
        };
        let sql = format!("SELECT t.id {TRACK_FROM} {predicate} ORDER BY t.id LIMIT ?2 OFFSET ?3");
        let mut stmt = self.conn.prepare_cached(&sql)?;
        Ok(stmt
            .query_map(params![pattern, limit, offset], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?)
    }

    /// Returns a window and its matching count from the same read snapshot.
    /// An empty query lists the library in track ID order.
    pub fn track_page(
        &self,
        query: &str,
        limit: u32,
        offset: u32,
    ) -> Result<TrackPage, CatalogueError> {
        let (predicate, pattern) = if query.trim().is_empty() {
            ("", None)
        } else if let Some((predicate, pattern)) = search_filter(query) {
            (predicate, Some(pattern))
        } else {
            return Ok(TrackPage {
                rows: Vec::new(),
                total: 0,
            });
        };
        let tx = self.conn.unchecked_transaction()?;
        let count_sql = format!("SELECT count(*) {TRACK_FROM} {predicate}");
        let total: i64 = if let Some(pattern) = &pattern {
            tx.prepare_cached(&count_sql)?
                .query_row([pattern], |row| row.get(0))?
        } else {
            tx.prepare_cached(&count_sql)?
                .query_row([], |row| row.get(0))?
        };
        let rows = if i64::from(offset) < total && limit > 0 {
            let pagination = if pattern.is_some() {
                "?2 OFFSET ?3"
            } else {
                "?1 OFFSET ?2"
            };
            let sql = format!(
                "SELECT {TRACK_COLUMNS}, {DETAIL_COLUMNS} {TRACK_FROM} {predicate}
                 ORDER BY t.id LIMIT {pagination}"
            );
            let mut statement = tx.prepare_cached(&sql)?;
            let rows = if let Some(pattern) = pattern {
                statement.query_map(params![pattern, limit, offset], track_details)?
            } else {
                statement.query_map(params![limit, offset], track_details)?
            };
            rows.collect::<rusqlite::Result<_>>()?
        } else {
            Vec::new()
        };
        tx.commit()?;
        Ok(TrackPage {
            rows,
            total: total as u64,
        })
    }

    /// Uses the same search and order as the library view, starting at its selected ID.
    pub fn playback_queue(
        &self,
        query: &str,
        first_id: i64,
    ) -> Result<Vec<TrackDetails>, CatalogueError> {
        let (predicate, pattern) = if query.trim().is_empty() {
            ("WHERE t.id >= ?1", None)
        } else if let Some((predicate, pattern)) = search_filter(query) {
            (predicate, Some(pattern))
        } else {
            return Ok(Vec::new());
        };
        let sql = if pattern.is_some() {
            format!(
                "SELECT {TRACK_COLUMNS}, {DETAIL_COLUMNS} {TRACK_FROM} {predicate}
                     AND t.id >= ?2 ORDER BY t.id"
            )
        } else {
            format!(
                "SELECT {TRACK_COLUMNS}, {DETAIL_COLUMNS} {TRACK_FROM} {predicate} ORDER BY t.id"
            )
        };
        let mut statement = self.conn.prepare_cached(&sql)?;
        let rows = if let Some(pattern) = pattern {
            statement.query_map(params![pattern, first_id], track_details)?
        } else {
            statement.query_map([first_id], track_details)?
        };
        let tracks = rows.collect::<rusqlite::Result<Vec<_>>>()?;
        let mut playable = Vec::new();
        for mut track in tracks {
            if self.select_playback_location(&mut track, None)? {
                playable.push(track);
            }
        }
        Ok(playable)
    }

    pub fn playable_track(&self, track_id: i64) -> Result<Option<TrackDetails>, CatalogueError> {
        let Some(mut track) = self.track_details(track_id)? else {
            return Ok(None);
        };
        Ok(self
            .select_playback_location(&mut track, None)?
            .then_some(track))
    }

    pub(crate) fn extraction_track(
        &self,
        track_id: i64,
    ) -> Result<Option<TrackDetails>, CatalogueError> {
        let Some(mut track) = self.track_details(track_id)? else {
            return Ok(None);
        };
        Ok(self
            .select_location_from(&mut track, None)?
            .then_some(track))
    }

    fn select_playback_location(
        &self,
        track: &mut TrackDetails,
        location_id: Option<i64>,
    ) -> Result<bool, CatalogueError> {
        if track.extraction_only {
            return Ok(false);
        }
        self.select_location_from(track, location_id)
    }

    fn select_location_from(
        &self,
        track: &mut TrackDetails,
        location_id: Option<i64>,
    ) -> Result<bool, CatalogueError> {
        let mut statement = self.conn.prepare_cached(
            "SELECT l.id, l.path, l.archive_entry, l.archive_index, l.size, l.mtime
             FROM track t JOIN location l ON l.content_id = t.content_id
             WHERE t.id = ?1 AND l.missing = 0 AND (?2 IS NULL OR l.id = ?2) ORDER BY l.id",
        )?;
        let locations = statement
            .query_map(params![track.hit.track_id, location_id], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    source_from_row(row, 1)?,
                    row.get::<_, i64>(4)?,
                    row.get::<_, i64>(5)?,
                ))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        for (id, source, size, mtime) in locations {
            if location_available(&source, size as u64, mtime) {
                track.hit.file_id = id;
                track.hit.source = source;
                track.size = size as u64;
                return Ok(true);
            }
            self.conn
                .prepare_cached(
                    "UPDATE location SET missing = 1 WHERE id = ?1 AND size = ?2 AND mtime = ?3",
                )?
                .execute(params![id, size, mtime])?;
        }
        Ok(false)
    }

    pub fn track_details(&self, track_id: i64) -> Result<Option<TrackDetails>, CatalogueError> {
        let sql = format!("SELECT {TRACK_COLUMNS}, {DETAIL_COLUMNS} {TRACK_FROM} WHERE t.id = ?1");
        Ok(self
            .conn
            .prepare_cached(&sql)?
            .query_row([track_id], track_details)
            .optional()?)
    }
}

fn schema_version(conn: &Connection) -> Result<usize, CatalogueError> {
    let version: i64 = conn.pragma_query_value(None, "user_version", |row| row.get(0))?;
    usize::try_from(version)
        .ok()
        .filter(|version| *version <= MIGRATIONS.len())
        .ok_or(CatalogueError::UnsupportedSchema(version))
}

fn migrate(conn: &mut Connection) -> Result<(), CatalogueError> {
    if schema_version(conn)? == MIGRATIONS.len() {
        return Ok(());
    }
    // Rebuild the content parent table while keeping the IDs of all dependent rows.
    conn.pragma_update(None, "foreign_keys", false)?;
    let result = (|| {
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let version = schema_version(&tx)?;
        for (index, sql) in MIGRATIONS.iter().enumerate().skip(version) {
            tx.execute_batch(sql)?;
            tx.pragma_update(None, "user_version", (index + 1) as i64)?;
        }
        if tx.prepare("PRAGMA foreign_key_check")?.exists([])? {
            return Err(CatalogueError::MigrationForeignKeys);
        }
        tx.commit()?;
        Ok(())
    })();
    conn.pragma_update(None, "foreign_keys", true)?;
    result
}

fn archive_parts(source: &Source) -> Result<(Option<&str>, Option<i64>), CatalogueError> {
    Ok(match source {
        Source::File(_) => (None, None),
        Source::ZipEntry { entry, index, .. } => (Some(entry), Some(i64::try_from(*index)?)),
    })
}

pub(crate) fn milliseconds(time: SystemTime) -> Result<i64, CatalogueError> {
    Ok(match time.duration_since(SystemTime::UNIX_EPOCH) {
        Ok(duration) => i64::try_from(duration.as_millis())?,
        Err(error) => -i64::try_from(error.duration().as_millis())?,
    })
}

fn location_available(source: &Source, size: u64, mtime: i64) -> bool {
    let Ok(file) = fs::File::open(source.path()) else {
        return false;
    };
    let Ok(stamp) = file.metadata().and_then(SourceStamp::read) else {
        return false;
    };
    if milliseconds(stamp.modified).ok() != Some(mtime) {
        return false;
    }
    match source {
        Source::File(_) => stamp.size == size,
        Source::ZipEntry { entry, index, .. } => {
            let Ok(mut archive) = zip::ZipArchive::new(file) else {
                return false;
            };
            archive.by_index(*index).is_ok_and(|member| {
                member.is_file()
                    && member.name() == entry
                    && member.size() == size
                    && match member.compression() {
                        zip::CompressionMethod::Stored => member.compressed_size() == size,
                        zip::CompressionMethod::Deflated => {
                            size <= crate::zip_source::MAX_DEFLATED_BYTES
                        }
                        _ => false,
                    }
            })
        }
    }
}

fn store_observations(
    tx: &Connection,
    candidate: &Candidate,
    content_id: i64,
    location_id: i64,
    new_track: Option<i64>,
) -> Result<(), CatalogueError> {
    if let Some(tags) = &candidate.tags {
        let mut insert = tx.prepare_cached(
            "INSERT INTO observed_tag (content_id, field, value_index, value, original_bytes)
             VALUES (?1, ?2, ?3, ?4, ?5) ON CONFLICT DO NOTHING",
        )?;
        for tag in tags {
            insert.execute(params![
                content_id,
                tag.field,
                i64::try_from(tag.index)?,
                tag.value,
                tag.original_bytes
            ])?;
        }
        tags::refresh_search(tx, content_id)?;
    }
    if candidate.tags.is_some() || new_track.is_some() || !candidate.pictures.is_empty() {
        tx.prepare_cached("DELETE FROM artwork WHERE location_id = ?1")?
            .execute([location_id])?;
        let mut insert = tx.prepare_cached(
            "INSERT INTO artwork (location_id, picture_index, embedded_tag, sidecar_path,
                 sidecar_archive_entry, sidecar_archive_index, width, height, effective_width, effective_height)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
        )?;
        for (index, picture) in candidate.pictures.iter().enumerate() {
            let (tag, path, entry, archive_index) = match &picture.source {
                PictureSource::Embedded(tag) => (Some(format!("{tag:?}")), None, None, None),
                PictureSource::Sidecar(source) => {
                    let (entry, index) = archive_parts(source)?;
                    (None, Some(encode_path(source.path())), entry, index)
                }
            };
            insert.execute(params![
                location_id,
                i64::try_from(index)?,
                tag,
                path,
                entry,
                archive_index,
                picture.dimensions.map(|res| res.width),
                picture.dimensions.map(|res| res.height),
                picture.effective_resolution.map(|res| res.width),
                picture.effective_resolution.map(|res| res.height)
            ])?;
        }
    }
    Ok(())
}

struct PreparedFile<'a> {
    candidate: &'a Candidate,
    audio: &'a crate::AudioInfo,
    hash: blake3::Hash,
    size: i64,
    mtime: i64,
    path: Vec<u8>,
    name: std::borrow::Cow<'a, str>,
    entry: Option<&'a str>,
    index: Option<i64>,
    duration_samples: Option<i64>,
    title: String,
    artist: Option<String>,
    album: Option<String>,
    title_normalized: String,
    artist_normalized: String,
    album_normalized: String,
}

impl<'a> PreparedFile<'a> {
    fn new(candidate: &'a Candidate, modified: SystemTime) -> Result<Self, CatalogueError> {
        // Only a successful probe reaches registration.
        let audio = candidate.audio.as_ref().unwrap();
        let name = candidate.source.name();
        let title = candidate.title();
        let artist = candidate
            .tag_text("artist", StandardTagKey::Artist)
            .or_else(|| candidate.tag_text("artists", StandardTagKey::Artist));
        let album = candidate.tag_text("album", StandardTagKey::Album);
        let (entry, index) = archive_parts(&candidate.source)?;
        let mtime = milliseconds(modified)?;
        Ok(Self {
            candidate,
            audio,
            hash: candidate.hash.unwrap(),
            size: i64::try_from(candidate.size.unwrap())?,
            mtime,
            path: encode_path(candidate.source.path()),
            name,
            entry,
            index,
            duration_samples: audio.duration_samples.map(i64::try_from).transpose()?,
            title_normalized: normalize(&title),
            artist_normalized: normalize(artist.as_deref().unwrap_or_default()),
            album_normalized: normalize(album.as_deref().unwrap_or_default()),
            title,
            artist,
            album,
        })
    }
}

fn normalize(value: &str) -> String {
    value.nfkc().flat_map(char::to_lowercase).collect()
}

fn search_filter(query: &str) -> Option<(&'static str, String)> {
    let query = normalize(query.trim());
    if query.is_empty() || query.contains('\0') {
        return None;
    }
    Some(if query.chars().take(3).count() < 3 {
        (
            "WHERE (t.title_normalized LIKE ?1 ESCAPE '\\' OR t.artist_normalized LIKE ?1 ESCAPE '\\'
                   OR t.album_normalized LIKE ?1 ESCAPE '\\' OR t.tags_normalized LIKE ?1 ESCAPE '\\')",
            format!("%{}%", query.replace('\\', "\\\\").replace('%', "\\%").replace('_', "\\_")),
        )
    } else {
        (
            "JOIN track_fts ON track_fts.rowid = t.id WHERE track_fts MATCH ?1",
            format!("\"{}\"", query.replace('"', "\"\"")),
        )
    })
}

fn track_details(row: &Row<'_>) -> rusqlite::Result<TrackDetails> {
    Ok(TrackDetails {
        hit: search_hit(row)?,
        codec: row.get(8)?,
        sample_rate: row.get(9)?,
        channels: row.get(10)?,
        bit_depth: row.get(11)?,
        duration_samples: row.get::<_, Option<i64>>(12)?.map(|samples| samples as u64),
        size: row.get::<_, i64>(13)? as u64,
        recording_id: row.get(14)?,
        release_id: row.get(15)?,
        extraction_only: row.get(16)?,
    })
}

pub(crate) fn source_from_row(row: &Row<'_>, column: usize) -> rusqlite::Result<Source> {
    let path = PathBuf::from(decode_path(row.get_ref(column)?.as_blob()?)?);
    Ok(match row.get::<_, Option<String>>(column + 1)? {
        Some(entry) => {
            let index: i64 = row.get(column + 2)?;
            let index = usize::try_from(index)
                .map_err(|_| rusqlite::Error::IntegralValueOutOfRange(column + 2, index))?;
            Source::ZipEntry {
                archive: path,
                index,
                entry,
            }
        }
        None => Source::File(path),
    })
}

fn search_hit(row: &Row<'_>) -> rusqlite::Result<SearchHit> {
    Ok(SearchHit {
        track_id: row.get(0)?,
        file_id: row.get(1)?,
        source: source_from_row(row, 2)?,
        title: row.get(5)?,
        artist: row.get(6)?,
        album: row.get(7)?,
    })
}

// The local catalogue preserves native path code units, including paths that
// cannot be represented as Unicode text.
#[cfg(windows)]
pub(crate) fn encode_path(path: &Path) -> Vec<u8> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str()
        .encode_wide()
        .flat_map(u16::to_le_bytes)
        .collect()
}

#[cfg(windows)]
pub(crate) fn decode_path(bytes: &[u8]) -> rusqlite::Result<OsString> {
    use std::os::windows::ffi::OsStringExt;
    let (words, remainder) = bytes.as_chunks::<2>();
    if !remainder.is_empty() {
        let error = io::Error::new(io::ErrorKind::InvalidData, "invalid UTF-16LE path length");
        return Err(rusqlite::Error::FromSqlConversionFailure(
            2,
            rusqlite::types::Type::Blob,
            Box::new(error),
        ));
    }
    let words: Vec<_> = words.iter().copied().map(u16::from_le_bytes).collect();
    Ok(OsString::from_wide(&words))
}

#[cfg(unix)]
pub(crate) fn encode_path(path: &Path) -> Vec<u8> {
    use std::os::unix::ffi::OsStrExt;
    path.as_os_str().as_bytes().to_vec()
}

#[cfg(unix)]
pub(crate) fn decode_path(bytes: &[u8]) -> rusqlite::Result<OsString> {
    use std::os::unix::ffi::OsStringExt;
    Ok(OsString::from_vec(bytes.to_vec()))
}
