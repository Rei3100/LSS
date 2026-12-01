ALTER TABLE track ADD COLUMN registered_at_ms INTEGER;
CREATE INDEX track_registered ON track(registered_at_ms DESC, id DESC);

CREATE TABLE listening (
    id INTEGER PRIMARY KEY,
    track_id INTEGER REFERENCES track(id),
    extraction_id INTEGER REFERENCES extraction_result(id),
    started_at_ms INTEGER NOT NULL,
    listened_ms INTEGER NOT NULL CHECK (listened_ms >= 0),
    counted INTEGER NOT NULL CHECK (counted IN (0, 1)),
    outcome TEXT NOT NULL CHECK (outcome IN ('playing', 'ended', 'skipped', 'interrupted')),
    CHECK ((track_id IS NULL) <> (extraction_id IS NULL))
) STRICT;

CREATE INDEX listening_track ON listening(track_id, started_at_ms DESC, id DESC);
CREATE INDEX listening_extraction ON listening(extraction_id, started_at_ms DESC, id DESC);
CREATE INDEX listening_counted_track ON listening(track_id, started_at_ms DESC)
    WHERE counted = 1 AND track_id IS NOT NULL;
