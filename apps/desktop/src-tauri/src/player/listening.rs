use std::{path::Path, time::SystemTime};

use an_core::{Catalogue, ListenOutcome, TrackDetails};

pub(super) struct Listening {
    pub track_id: i64,
    started_at_ms: i64,
    sample: u64,
    frames: u64,
    rate: u64,
    duration: Option<u64>,
    row: Option<i64>,
}

impl Listening {
    pub fn new(track: &TrackDetails, sample: u64) -> Self {
        Self {
            track_id: track.hit.track_id,
            started_at_ms: SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .map_or(0, |time| time.as_millis() as i64),
            sample,
            frames: 0,
            rate: u64::from(track.sample_rate.unwrap_or_default()),
            duration: track.duration_samples.filter(|duration| *duration > 0),
            row: None,
        }
    }

    pub fn reset_position(&mut self, sample: u64) {
        self.sample = sample;
    }

    pub fn position(&mut self, sample: u64) {
        self.frames = self
            .frames
            .saturating_add(sample.saturating_sub(self.sample));
        self.sample = sample;
    }

    fn counted(&self) -> bool {
        let cap = self.rate * 240;
        cap > 0
            && self.frames
                >= self
                    .duration
                    .map_or(cap, |frames| frames.div_ceil(2).min(cap))
    }

    pub fn needs_record(&self) -> bool {
        self.row.is_none() && self.counted()
    }

    pub fn ended(&mut self) {
        if self.duration.is_none() && self.sample > 0 {
            self.duration = Some(self.sample);
        }
    }

    pub fn save(
        &mut self,
        database: &Path,
        outcome: ListenOutcome,
    ) -> Result<(), an_core::CatalogueError> {
        let millis = self
            .frames
            .saturating_mul(1000)
            .checked_div(self.rate)
            .unwrap_or(0);
        self.row = Some(Catalogue::open(database)?.save_listen(
            self.row,
            self.track_id,
            self.started_at_ms,
            millis,
            self.counted(),
            outcome,
        )?);
        Ok(())
    }
}
