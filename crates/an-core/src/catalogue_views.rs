use super::*;
use serde::{Deserialize, Serialize};

#[cfg(test)]
#[path = "catalogue_views_tests.rs"]
mod tests;

#[derive(Clone, Debug, Deserialize)]
#[serde(
    tag = "kind",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub enum LibraryView {
    Album {
        artist: Option<String>,
        album: Option<String>,
    },
    Artist {
        artist: Option<String>,
    },
    Source {
        group_id: i64,
    },
    Recent,
    Frequent,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LibraryGroup {
    pub artist: Option<String>,
    pub album: Option<String>,
    pub count: u64,
    pub artwork_track_id: Option<i64>,
}

#[derive(Debug, Serialize)]
pub struct LibraryGroupPage {
    pub total: u64,
    pub rows: Vec<LibraryGroup>,
}

#[derive(Clone, Copy)]
pub enum ListenOutcome {
    Playing,
    Ended,
    Skipped,
    Interrupted,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Listen {
    pub id: i64,
    pub started_at_ms: i64,
    pub listened_ms: u64,
    pub counted: bool,
    pub outcome: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ListeningSummary {
    pub count: u64,
    pub last_at_ms: Option<i64>,
    pub recent: Vec<Listen>,
}

const BASE_COLUMNS: &str = "id, location_id, path, archive_entry, archive_index, title, artist,
    album, codec, sample_rate, channels, bit_depth, duration_samples, size, recording_id, release_id, extraction_only";

fn tag(field: &str) -> String {
    format!("CASE WHEN EXISTS (SELECT 1 FROM track_tag_override WHERE track_id=t.id AND field='{field}')
        THEN (SELECT value FROM track_tag_override WHERE track_id=t.id AND field='{field}' ORDER BY value_index LIMIT 1)
        ELSE (SELECT value FROM observed_tag WHERE content_id=t.content_id AND field='{field}' ORDER BY value_index LIMIT 1) END")
}

fn library_sql(query: &str, source_group: Option<i64>) -> (String, Option<String>) {
    let (predicate, pattern) = if query.trim().is_empty() {
        ("", None)
    } else if let Some((predicate, pattern)) = search_filter(query) {
        (predicate, Some(pattern))
    } else {
        ("WHERE 0", None)
    };
    let (track_from, source_columns) = if source_group.is_some() {
        (
            "FROM source_group_location m JOIN location f ON f.id = m.location_id
             JOIN content c ON c.id = f.content_id JOIN track t ON t.content_id = c.id
             AND m.group_id = (SELECT source_group FROM arguments)",
            "m.sub_folder, m.relative_path",
        )
    } else {
        (TRACK_FROM, "NULL, NULL")
    };
    let sql = format!(
        "WITH arguments AS (SELECT ?1 AS search, ?2 AS selected_artist, ?3 AS selected_album, ?4 AS source_group),
        base ({BASE_COLUMNS}, registered, album_artist_tag, disc, track_no, artwork, sub_folder, relative_path) AS (
            SELECT {TRACK_COLUMNS}, {DETAIL_COLUMNS}, t.registered_at_ms, {album_artist},
                   {disc}, {track_no},
                   EXISTS (SELECT 1 FROM location l JOIN artwork a ON a.location_id=l.id
                           WHERE l.content_id=c.id AND l.missing=0), {source_columns}
            {track_from} {predicate}
        ), library AS (
            SELECT *, coalesce(nullif(album_artist_tag, ''), artist) AS album_artist
            FROM base CROSS JOIN arguments
        )",
        album_artist = tag("album_artist"),
        disc = tag("disc_number"),
        track_no = tag("track_number"),
    );
    (sql, pattern)
}

impl LibraryView {
    fn source_group(&self) -> Option<i64> {
        match self {
            Self::Source { group_id } => Some(*group_id),
            _ => None,
        }
    }

    fn clauses(&self) -> (&'static str, &'static str, Option<&str>, Option<&str>) {
        match self {
            Self::Album { artist, album } => (
                "FROM library WHERE album_artist IS selected_artist AND album IS selected_album",
                "coalesce(nullif(CAST(disc AS INTEGER), 0), 1), CAST(track_no AS INTEGER) <= 0 OR track_no IS NULL, CAST(track_no AS INTEGER), id",
                artist.as_deref(), album.as_deref(),
            ),
            Self::Artist { artist } => ("FROM library WHERE artist IS selected_artist", "id", artist.as_deref(), None),
            Self::Source { .. } => (
                "FROM library",
                "sub_folder, coalesce(nullif(CAST(disc AS INTEGER), 0), 1),
                 CAST(track_no AS INTEGER) <= 0 OR track_no IS NULL, CAST(track_no AS INTEGER),
                 relative_path, archive_entry, path, archive_index, location_id, id",
                None, None,
            ),
            Self::Recent => ("FROM library", "registered DESC, id DESC", None, None),
            Self::Frequent => (
                "FROM library JOIN (SELECT track_id, count(*) AS plays, max(started_at_ms) AS last_play
                 FROM listening WHERE counted=1 AND track_id IS NOT NULL GROUP BY track_id) h
                 ON h.track_id=library.id",
                "plays DESC, last_play DESC, id",
                None, None,
            ),
        }
    }
}

impl Catalogue {
    /// Artwork observed at import for the currently available audio location.
    pub fn registered_artwork(
        &self,
        location_id: i64,
    ) -> Result<Vec<(usize, Option<Source>)>, CatalogueError> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT picture_index, sidecar_path, sidecar_archive_entry, sidecar_archive_index
             FROM artwork WHERE location_id=?1 ORDER BY picture_index",
        )?;
        Ok(stmt
            .query_map([location_id], |row| {
                let index = row.get::<_, u32>(0)? as usize;
                let sidecar = if matches!(row.get_ref(1)?, rusqlite::types::ValueRef::Null) {
                    None
                } else {
                    Some(source_from_row(row, 1)?)
                };
                Ok((index, sidecar))
            })?
            .collect::<rusqlite::Result<_>>()?)
    }

    pub fn library_groups(
        &self,
        albums: bool,
        query: &str,
        limit: u32,
        offset: u32,
    ) -> Result<LibraryGroupPage, CatalogueError> {
        let (base, pattern) = library_sql(query, None);
        let columns = if albums {
            "album_artist AS artist, album"
        } else {
            "artist, NULL AS album"
        };
        let group = if albums {
            "album_artist, album"
        } else {
            "artist"
        };
        let sql = format!(
            "{base}, groups AS (
            SELECT {columns}, count(*) AS count, min(CASE WHEN artwork THEN id END) AS art
            FROM library GROUP BY {group}
        )"
        );
        let tx = self.conn.unchecked_transaction()?;
        let total: i64 = tx.query_row(
            &format!("{sql} SELECT count(*) FROM groups"),
            params![pattern, None::<String>, None::<String>, None::<i64>],
            |r| r.get(0),
        )?;
        let rows = tx
            .prepare_cached(&format!(
                "{sql} SELECT * FROM groups
            ORDER BY artist IS NULL, artist COLLATE NOCASE, artist, album COLLATE NOCASE, album
            LIMIT ?5 OFFSET ?6"
            ))?
            .query_map(
                params![
                    pattern,
                    None::<String>,
                    None::<String>,
                    None::<i64>,
                    limit,
                    offset
                ],
                |r| {
                    Ok(LibraryGroup {
                        artist: r.get(0)?,
                        album: r.get(1)?,
                        count: r.get::<_, i64>(2)? as u64,
                        artwork_track_id: r.get(3)?,
                    })
                },
            )?
            .collect::<rusqlite::Result<_>>()?;
        tx.commit()?;
        Ok(LibraryGroupPage {
            total: total as u64,
            rows,
        })
    }

    pub fn library_view_page(
        &self,
        view: &LibraryView,
        query: &str,
        limit: u32,
        offset: u32,
    ) -> Result<TrackPage, CatalogueError> {
        let (rows, total) = self.library_page(view, query, limit, offset, track_details)?;
        Ok(TrackPage { rows, total })
    }

    pub fn source_group_tracks(
        &self,
        group_id: i64,
        query: &str,
        limit: u32,
        offset: u32,
    ) -> Result<SourceGroupTrackPage, CatalogueError> {
        let (rows, total) = self.library_page(
            &LibraryView::Source { group_id },
            query,
            limit,
            offset,
            |row| {
                Ok(SourceGroupTrack {
                    track: track_details(row)?,
                    sub_folder: row.get("sub_folder")?,
                })
            },
        )?;
        Ok(SourceGroupTrackPage { rows, total })
    }

    fn library_page<T>(
        &self,
        view: &LibraryView,
        query: &str,
        limit: u32,
        offset: u32,
        read: impl FnMut(&Row<'_>) -> rusqlite::Result<T>,
    ) -> Result<(Vec<T>, u64), CatalogueError> {
        let group_id = view.source_group();
        let (base, pattern) = library_sql(query, group_id);
        let (from, order, artist, album) = view.clauses();
        let tx = self.conn.unchecked_transaction()?;
        let total: i64 = tx.query_row(
            &format!("{base} SELECT count(*) {from}"),
            params![pattern, artist, album, group_id],
            |r| r.get(0),
        )?;
        let rows = tx
            .prepare_cached(&format!(
                "{base} SELECT {BASE_COLUMNS}, sub_folder {from}
            ORDER BY {order} LIMIT ?5 OFFSET ?6"
            ))?
            .query_map(
                params![pattern, artist, album, group_id, limit, offset],
                read,
            )?
            .collect::<rusqlite::Result<_>>()?;
        tx.commit()?;
        Ok((rows, total as u64))
    }

    pub fn library_view_queue(
        &self,
        view: &LibraryView,
        query: &str,
        first_id: i64,
    ) -> Result<Vec<TrackDetails>, CatalogueError> {
        self.library_view_queue_from(view, query, first_id, None)
    }

    pub fn library_view_queue_from(
        &self,
        view: &LibraryView,
        query: &str,
        first_id: i64,
        first_location_id: Option<i64>,
    ) -> Result<Vec<TrackDetails>, CatalogueError> {
        let group_id = view.source_group();
        let (base, pattern) = library_sql(query, group_id);
        let (from, order, artist, album) = view.clauses();
        let sql = format!(
            "{base}, ordered AS (
            SELECT {BASE_COLUMNS}, row_number() OVER (ORDER BY {order}) AS ordinal {from}
        ) SELECT {BASE_COLUMNS} FROM ordered WHERE ordinal >=
            (SELECT min(ordinal) FROM ordered WHERE id=?5 AND (?6 IS NULL OR location_id=?6))
            ORDER BY ordinal"
        );
        let mut statement = self.conn.prepare_cached(&sql)?;
        let mut tracks = Vec::new();
        for track in statement.query_map(
            params![
                pattern,
                artist,
                album,
                group_id,
                first_id,
                first_location_id
            ],
            track_details,
        )? {
            let mut track = track?;
            let location_id = group_id.map(|_| track.hit.file_id);
            if self.select_playback_location(&mut track, location_id)? {
                tracks.push(track);
            }
        }
        Ok(tracks)
    }

    pub fn save_listen(
        &self,
        row: Option<i64>,
        playback_id: i64,
        started_at_ms: i64,
        listened_ms: u64,
        counted: bool,
        outcome: ListenOutcome,
    ) -> Result<i64, CatalogueError> {
        let listened_ms = i64::try_from(listened_ms)?;
        let outcome = match outcome {
            ListenOutcome::Playing => "playing",
            ListenOutcome::Ended => "ended",
            ListenOutcome::Skipped => "skipped",
            ListenOutcome::Interrupted => "interrupted",
        };
        if let Some(id) = row {
            self.conn.execute(
                "UPDATE listening SET listened_ms=?2, counted=?3, outcome=?4 WHERE id=?1",
                params![id, listened_ms, counted, outcome],
            )?;
            return Ok(id);
        }
        self.conn.execute("INSERT INTO listening (track_id, extraction_id, started_at_ms, listened_ms, counted, outcome)
            VALUES (CASE WHEN ?1 > 0 THEN ?1 END, CASE WHEN ?1 < 0 THEN -?1 END, ?2, ?3, ?4, ?5)",
            params![playback_id, started_at_ms, listened_ms, counted, outcome])?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn listening_summary(&self, playback_id: i64) -> Result<ListeningSummary, CatalogueError> {
        let (column, id) = if playback_id < 0 {
            ("extraction_id", i64::try_from(playback_id.unsigned_abs())?)
        } else {
            ("track_id", playback_id)
        };
        let tx = self.conn.unchecked_transaction()?;
        let (count, last_at_ms) = tx.query_row(
            &format!(
                "SELECT count(*), max(started_at_ms)
            FROM listening WHERE {column}=?1 AND counted=1"
            ),
            [id],
            |r| Ok((r.get::<_, i64>(0)? as u64, r.get(1)?)),
        )?;
        let recent = tx
            .prepare_cached(&format!(
                "SELECT id, started_at_ms, listened_ms, counted, outcome
            FROM listening WHERE {column}=?1 ORDER BY started_at_ms DESC, id DESC LIMIT 20"
            ))?
            .query_map([id], |r| {
                Ok(Listen {
                    id: r.get(0)?,
                    started_at_ms: r.get(1)?,
                    listened_ms: r.get::<_, i64>(2)? as u64,
                    counted: r.get(3)?,
                    outcome: r.get(4)?,
                })
            })?
            .collect::<rusqlite::Result<_>>()?;
        tx.commit()?;
        Ok(ListeningSummary {
            count,
            last_at_ms,
            recent,
        })
    }
}
