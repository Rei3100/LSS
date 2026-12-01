ALTER TABLE file RENAME TO content;
ALTER TABLE track RENAME COLUMN file_id TO content_id;
ALTER TABLE region RENAME COLUMN file_id TO content_id;
ALTER TABLE derived_item RENAME COLUMN file_id TO content_id;
ALTER TABLE provenance_input RENAME COLUMN file_id TO content_id;

CREATE TABLE content_v3 (
    id INTEGER PRIMARY KEY,
    content_hash BLOB NOT NULL UNIQUE CHECK (length(content_hash) = 32),
    codec TEXT NOT NULL,
    sample_rate INTEGER CHECK (sample_rate > 0),
    channels INTEGER CHECK (channels > 0),
    bit_depth INTEGER CHECK (bit_depth > 0),
    duration_samples INTEGER CHECK (duration_samples >= 0)
) STRICT;

CREATE TABLE location (
    id INTEGER PRIMARY KEY,
    content_id INTEGER NOT NULL REFERENCES content(id),
    path BLOB NOT NULL,
    archive_entry TEXT,
    archive_index INTEGER CHECK (archive_index >= 0),
    name TEXT NOT NULL COLLATE NOCASE,
    size INTEGER NOT NULL CHECK (size >= 0),
    mtime INTEGER NOT NULL,
    last_seen_at INTEGER,
    missing INTEGER NOT NULL DEFAULT 0 CHECK (missing IN (0, 1)),
    CHECK ((archive_entry IS NULL) = (archive_index IS NULL))
) STRICT;

INSERT INTO content_v3
SELECT id, content_hash, codec, sample_rate, channels, bit_depth, duration_samples FROM content;

INSERT INTO location (id, content_id, path, archive_entry, archive_index, name, size, mtime)
SELECT id, id, path, archive_entry, archive_index, name, size, mtime FROM content;

DROP TABLE content;
ALTER TABLE content_v3 RENAME TO content;

CREATE UNIQUE INDEX location_source ON location(
    path, coalesce(archive_index, -1), coalesce(archive_entry, ''), content_id
);
CREATE INDEX location_content ON location(content_id, missing, id);
CREATE INDEX location_name ON location(name);
DROP INDEX track_file;
CREATE INDEX track_content ON track(content_id);

CREATE TABLE observed_tag (
    content_id INTEGER NOT NULL REFERENCES content(id),
    field TEXT NOT NULL,
    value_index INTEGER NOT NULL,
    value TEXT NOT NULL,
    original_bytes BLOB,
    PRIMARY KEY (content_id, field, value_index)
) STRICT;

CREATE TABLE track_tag_override (
    track_id INTEGER NOT NULL REFERENCES track(id),
    field TEXT NOT NULL,
    value_index INTEGER NOT NULL,
    value TEXT,
    PRIMARY KEY (track_id, field, value_index)
) STRICT;

CREATE TABLE artwork (
    location_id INTEGER NOT NULL REFERENCES location(id),
    picture_index INTEGER NOT NULL,
    embedded_tag TEXT,
    sidecar_path BLOB,
    sidecar_archive_entry TEXT,
    sidecar_archive_index INTEGER,
    width INTEGER,
    height INTEGER,
    effective_width INTEGER,
    effective_height INTEGER,
    CHECK ((embedded_tag IS NULL) <> (sidecar_path IS NULL)),
    CHECK ((sidecar_archive_entry IS NULL) = (sidecar_archive_index IS NULL)),
    PRIMARY KEY (location_id, picture_index)
) STRICT;

DROP TRIGGER track_insert;
DROP TRIGGER track_delete;
DROP TRIGGER track_update;
DROP TABLE track_fts;
ALTER TABLE track ADD COLUMN tags_normalized TEXT NOT NULL DEFAULT '';
CREATE VIRTUAL TABLE track_fts USING fts5(
    title_normalized, artist_normalized, album_normalized, tags_normalized,
    content='track', content_rowid='id', tokenize='trigram case_sensitive 1'
);

INSERT INTO track_fts(track_fts) VALUES ('rebuild');

CREATE TRIGGER track_insert AFTER INSERT ON track BEGIN
    INSERT INTO track_fts(rowid, title_normalized, artist_normalized, album_normalized, tags_normalized)
    VALUES (new.id, new.title_normalized, new.artist_normalized, new.album_normalized, new.tags_normalized);
END;

CREATE TRIGGER track_delete AFTER DELETE ON track BEGIN
    INSERT INTO track_fts(track_fts, rowid, title_normalized, artist_normalized, album_normalized, tags_normalized)
    VALUES ('delete', old.id, old.title_normalized, old.artist_normalized, old.album_normalized, old.tags_normalized);
END;

CREATE TRIGGER track_update AFTER UPDATE ON track BEGIN
    INSERT INTO track_fts(track_fts, rowid, title_normalized, artist_normalized, album_normalized, tags_normalized)
    VALUES ('delete', old.id, old.title_normalized, old.artist_normalized, old.album_normalized, old.tags_normalized);
    INSERT INTO track_fts(rowid, title_normalized, artist_normalized, album_normalized, tags_normalized)
    VALUES (new.id, new.title_normalized, new.artist_normalized, new.album_normalized, new.tags_normalized);
END;
