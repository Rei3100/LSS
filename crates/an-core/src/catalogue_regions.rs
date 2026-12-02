use rusqlite::{OptionalExtension, Row, params};
use serde::Serialize;

use super::{Catalogue, CatalogueError};
use crate::{NativeAudio, Source};

/// A half-open range of native sample frames on one source content identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SavedRegion {
    pub id: i64,
    pub content_id: i64,
    pub sample_rate: u32,
    pub start_sample: u64,
    pub end_sample: u64,
    #[serde(skip)]
    pub content_hash: [u8; 32],
}

const SAVED_REGIONS: &str = "SELECT r.id, r.content_id, c.sample_rate, r.start_sample,
        r.end_sample, c.content_hash
    FROM track t JOIN content c ON c.id = t.content_id
    JOIN region r ON r.content_id = c.id
    WHERE t.id = ?1 AND r.kind = 'saved'";

impl Catalogue {
    pub fn save_region(
        &self,
        track_id: i64,
        start_sample: u64,
        end_sample: u64,
    ) -> Result<SavedRegion, CatalogueError> {
        if start_sample >= end_sample {
            return Err(CatalogueError::InvalidRegion);
        }
        let start = i64::try_from(start_sample).map_err(|_| CatalogueError::InvalidRegion)?;
        let end = i64::try_from(end_sample).map_err(|_| CatalogueError::InvalidRegion)?;
        let (content_id, sample_rate, content_hash): (i64, u32, [u8; 32]) = self
            .conn
            .query_row(
                "SELECT c.id, c.sample_rate, c.content_hash
                 FROM track t JOIN content c ON c.id = t.content_id
                 WHERE t.id = ?1 AND c.sample_rate IS NOT NULL AND ?2 <= c.duration_samples",
                params![track_id, end],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()?
            .ok_or(CatalogueError::InvalidRegion)?;

        let track = self
            .playable_track(track_id)?
            .ok_or(CatalogueError::RegionSourceUnavailable(track_id))?;
        let source = track.hit.source;
        let entry = match &source {
            Source::File(_) => None,
            Source::ZipEntry { index, entry, .. } => Some((*index, entry.as_str())),
        };
        // Imported durations can include codec padding. Check the last included
        // frame with the same trimming and native seeking as playback.
        let mut audio =
            NativeAudio::open(source.path(), entry, end_sample - 1, Some(&content_hash))?;
        if audio.start() != end_sample - 1
            || audio.format().0 != sample_rate
            || audio.read()?.is_none()
        {
            return Err(CatalogueError::InvalidRegion);
        }
        let id = self
            .conn
            .query_row(
                "INSERT INTO region (content_id, start_sample, end_sample, kind)
                 SELECT content_id, ?3, ?4, 'saved' FROM track WHERE id = ?1 AND content_id = ?2
                 RETURNING id",
                params![track_id, content_id, start, end],
                |row| row.get(0),
            )
            .optional()?
            .ok_or(CatalogueError::InvalidRegion)?;
        Ok(SavedRegion {
            id,
            content_id,
            sample_rate,
            start_sample,
            end_sample,
            content_hash,
        })
    }

    pub fn list_regions(&self, track_id: i64) -> Result<Vec<SavedRegion>, CatalogueError> {
        let mut stmt = self
            .conn
            .prepare_cached(&format!("{SAVED_REGIONS} ORDER BY r.id"))?;
        Ok(stmt
            .query_map([track_id], saved_region)?
            .collect::<rusqlite::Result<_>>()?)
    }

    pub fn saved_region(
        &self,
        track_id: i64,
        region_id: i64,
    ) -> Result<Option<SavedRegion>, CatalogueError> {
        Ok(self
            .conn
            .prepare_cached(&format!("{SAVED_REGIONS} AND r.id = ?2"))?
            .query_row(params![track_id, region_id], saved_region)
            .optional()?)
    }
}

fn saved_region(row: &Row<'_>) -> rusqlite::Result<SavedRegion> {
    Ok(SavedRegion {
        id: row.get(0)?,
        content_id: row.get(1)?,
        sample_rate: row.get(2)?,
        start_sample: row.get::<_, i64>(3)? as u64,
        end_sample: row.get::<_, i64>(4)? as u64,
        content_hash: row.get(5)?,
    })
}
