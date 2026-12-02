//! Persistent extraction queue and registration of worker results.
mod runner;

pub use runner::ExtractionRunner;
pub(crate) use runner::video_probe;

use std::{
    error::Error,
    path::{Path, PathBuf},
};

use rusqlite::{OptionalExtension, Row, params};
use serde::Serialize;
use serde_json::Value;

use crate::catalogue::{decode_path, encode_path, source_from_row};
use crate::{Catalogue, SearchHit, Source, TrackDetails};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Job {
    pub id: i64,
    pub track_id: i64,
    pub title: String,
    pub request: String,
    pub state: String,
    pub input: String,
    pub archive_entry: Option<String>,
    pub range_start: Option<i64>,
    pub range_end: Option<i64>,
    pub output_dir: String,
    pub created_at: i64,
    pub started_at: Option<i64>,
    pub finished_at: Option<i64>,
    pub reason: Option<String>,
    pub method: Value,
    pub events: Vec<JobEvent>,
}

#[derive(Serialize)]
pub struct JobEvent {
    pub at: i64,
    pub phase: String,
    pub details: Value,
}

#[derive(Serialize)]
pub struct ExtractionResult {
    pub id: i64,
    pub label: String,
    pub status: String,
    pub details: Value,
}

fn json_column(row: &Row<'_>, index: usize) -> rusqlite::Result<Value> {
    serde_json::from_str(&row.get::<_, String>(index)?).map_err(|err| {
        rusqlite::Error::FromSqlConversionFailure(index, rusqlite::types::Type::Text, Box::new(err))
    })
}

impl Catalogue {
    pub fn submit_extraction(&self, root: &Path, track_id: i64, request: &str) -> Result<i64> {
        let request = request.trim();
        if request.is_empty() || request.chars().count() > 500 {
            return Err("Enter a sound request of 1–500 characters".into());
        }
        let track = self
            .extraction_track(track_id)?
            .ok_or("No readable input location")?;
        let (entry, index) = match &track.hit.source {
            Source::File(_) => (None, None),
            Source::ZipEntry { entry, index, .. } => {
                (Some(entry.as_str()), Some(i64::try_from(*index)?))
            }
        };
        let tx = self.conn.unchecked_transaction()?;
        let id: i64 = tx.query_row(
            "INSERT INTO extraction_job (track_id, content_id, location_id, input_path,
             archive_entry, archive_index, title, request, range_start, range_end, output_dir)
             SELECT id, content_id, ?2, ?3, ?4, ?5, title, ?6, ?7, ?8, '' FROM track WHERE id = ?1
             RETURNING id",
            params![
                track_id,
                track.hit.file_id,
                encode_path(track.hit.source.path()),
                entry,
                index,
                request,
                track.duration_samples.filter(|&n| n > 0).map(|_| 0),
                track
                    .duration_samples
                    .filter(|&n| n > 0)
                    .map(i64::try_from)
                    .transpose()?
            ],
            |row| row.get(0),
        )?;
        tx.execute(
            "UPDATE extraction_job SET output_dir = ?2 WHERE id = ?1",
            params![
                id,
                root.join("derived")
                    .join(format!("extraction-{id}"))
                    .to_str()
                    .ok_or("Output path is not Unicode")?
            ],
        )?;
        tx.commit()?;
        Ok(id)
    }

    pub fn extraction_jobs(&self) -> Result<Vec<Job>> {
        let mut query = self.conn.prepare(
            "SELECT id, track_id, title, request, state, input_path, archive_entry, range_start,
             range_end, output_dir, created_at, started_at, finished_at, reason,
             coalesce(json_extract(worker_result, '$.provenance'), 'null')
             FROM extraction_job ORDER BY id DESC",
        )?;
        let mut events = self.conn.prepare_cached(
            "SELECT at, phase, details FROM extraction_event WHERE job_id = ?1 ORDER BY id",
        )?;
        let jobs = query.query_map([], |row| {
            let id = row.get(0)?;
            let events = events
                .query_map([id], |row| {
                    Ok(JobEvent {
                        at: row.get(0)?,
                        phase: row.get(1)?,
                        details: json_column(row, 2)?,
                    })
                })?
                .collect::<rusqlite::Result<_>>()?;
            Ok(Job {
                id,
                track_id: row.get(1)?,
                title: row.get(2)?,
                request: row.get(3)?,
                state: row.get(4)?,
                input: decode_path(&row.get::<_, Vec<u8>>(5)?)?
                    .to_string_lossy()
                    .into_owned(),
                archive_entry: row.get(6)?,
                range_start: row.get(7)?,
                range_end: row.get(8)?,
                output_dir: row.get(9)?,
                created_at: row.get(10)?,
                started_at: row.get(11)?,
                finished_at: row.get(12)?,
                reason: row.get(13)?,
                method: json_column(row, 14)?,
                events,
            })
        })?;
        Ok(jobs.collect::<rusqlite::Result<_>>()?)
    }

    pub fn cancel_extraction(&self, id: i64) -> Result<()> {
        self.conn.execute(
            "UPDATE extraction_job SET state = CASE WHEN state = 'running' THEN 'stop_requested' ELSE 'stopped' END,
             reason = NULL, finished_at = CASE WHEN state = 'running' THEN NULL ELSE unixepoch() END
             WHERE id = ?1 AND state IN ('running', 'queued', 'resumable')", [id])?;
        Ok(())
    }

    pub fn retry_extraction(&self, id: i64) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        if tx.execute(
            "UPDATE extraction_job SET state = 'queued', reason = NULL, started_at = NULL, finished_at = NULL
             WHERE id = ?1 AND state IN ('stopped', 'resumable', 'failed')", [id])? > 0 {
            tx.execute("DELETE FROM extraction_event WHERE job_id = ?1", [id])?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn extraction_results(&self, track_id: i64) -> Result<Vec<ExtractionResult>> {
        let mut query = self.conn.prepare(
            "SELECT r.id, r.label, r.status, r.details FROM extraction_result r
             JOIN extraction_job j ON j.id = r.job_id WHERE j.track_id = ?1 ORDER BY r.id DESC",
        )?;
        let rows = query.query_map([track_id], |row| {
            Ok(ExtractionResult {
                id: row.get(0)?,
                label: row.get(1)?,
                status: row.get(2)?,
                details: json_column(row, 3)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn extraction_playback(&self, id: i64) -> Result<Option<TrackDetails>> {
        Ok(self.conn.query_row(
            "SELECT r.label, r.path, c.codec, c.sample_rate, c.channels, c.bit_depth,
             c.duration_samples, l.id, l.size, t.artist, t.album
             FROM extraction_result r JOIN derived_item d ON d.id = r.derived_id
             JOIN content c ON c.id = d.content_id JOIN location l ON l.content_id = c.id AND l.path = r.path
             JOIN extraction_job j ON j.id = r.job_id JOIN track t ON t.id = j.track_id WHERE r.id = ?1",
            [id], |row| Ok(TrackDetails {
                extraction_only: false,
                hit: SearchHit {
                    track_id: -id, file_id: row.get(7)?,
                    source: Source::File(PathBuf::from(decode_path(&row.get::<_, Vec<u8>>(1)?)?)),
                    title: row.get(0)?, artist: row.get(9)?, album: row.get(10)?,
                },
                codec: row.get(2)?, sample_rate: row.get(3)?, channels: row.get(4)?,
                bit_depth: row.get(5)?, duration_samples: row.get::<_, Option<i64>>(6)?.map(|n| n as u64), size: row.get::<_, i64>(8)? as u64,
                recording_id: None, release_id: None,
            })).optional()?)
    }
}
