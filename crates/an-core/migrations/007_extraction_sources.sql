ALTER TABLE content ADD COLUMN extraction_only INTEGER NOT NULL DEFAULT 0
    CHECK (extraction_only IN (0, 1));
