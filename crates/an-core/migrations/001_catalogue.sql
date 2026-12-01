CREATE TABLE work (
    id INTEGER PRIMARY KEY,
    title TEXT
) STRICT;

CREATE TABLE song (
    id INTEGER PRIMARY KEY,
    work_id INTEGER REFERENCES work(id),
    title TEXT
) STRICT;

CREATE TABLE recording (
    id INTEGER PRIMARY KEY,
    song_id INTEGER REFERENCES song(id),
    title TEXT
) STRICT;

CREATE TABLE release (
    id INTEGER PRIMARY KEY,
    title TEXT,
    artist TEXT
) STRICT;

CREATE TABLE file (
    id INTEGER PRIMARY KEY,
    path BLOB NOT NULL,
    archive_entry TEXT,
    archive_index INTEGER CHECK (archive_index >= 0),
    name TEXT NOT NULL COLLATE NOCASE,
    size INTEGER NOT NULL CHECK (size >= 0),
    mtime INTEGER NOT NULL,
    content_hash BLOB NOT NULL UNIQUE CHECK (length(content_hash) = 32),
    codec TEXT NOT NULL,
    sample_rate INTEGER CHECK (sample_rate > 0),
    channels INTEGER CHECK (channels > 0),
    bit_depth INTEGER CHECK (bit_depth > 0),
    duration_samples INTEGER CHECK (duration_samples >= 0),
    CHECK ((archive_entry IS NULL) = (archive_index IS NULL))
) STRICT;

CREATE INDEX file_name ON file(name);

CREATE TABLE track (
    id INTEGER PRIMARY KEY,
    recording_id INTEGER REFERENCES recording(id),
    release_id INTEGER REFERENCES release(id),
    file_id INTEGER NOT NULL REFERENCES file(id),
    title TEXT NOT NULL,
    artist TEXT,
    album TEXT,
    title_normalized TEXT NOT NULL,
    artist_normalized TEXT NOT NULL,
    album_normalized TEXT NOT NULL
) STRICT;

CREATE INDEX track_file ON track(file_id);

CREATE TABLE region (
    id INTEGER PRIMARY KEY,
    file_id INTEGER NOT NULL REFERENCES file(id),
    start_sample INTEGER NOT NULL CHECK (start_sample >= 0),
    end_sample INTEGER NOT NULL CHECK (end_sample > start_sample),
    kind TEXT NOT NULL,
    label TEXT
) STRICT;

CREATE TABLE derived_item (
    id INTEGER PRIMARY KEY,
    file_id INTEGER NOT NULL REFERENCES file(id),
    previous_item_id INTEGER REFERENCES derived_item(id),
    kind TEXT NOT NULL,
    label TEXT
) STRICT;

CREATE TABLE provenance (
    id INTEGER PRIMARY KEY,
    derived_item_id INTEGER NOT NULL UNIQUE REFERENCES derived_item(id),
    tool TEXT NOT NULL,
    tool_version TEXT NOT NULL,
    model TEXT,
    model_version TEXT,
    runtime_version TEXT,
    parameters_json TEXT NOT NULL CHECK (json_valid(parameters_json)),
    output_hash BLOB NOT NULL CHECK (length(output_hash) = 32)
) STRICT;

CREATE TABLE provenance_input (
    provenance_id INTEGER NOT NULL REFERENCES provenance(id),
    input_index INTEGER NOT NULL CHECK (input_index >= 0),
    file_id INTEGER NOT NULL REFERENCES file(id),
    start_sample INTEGER CHECK (start_sample >= 0),
    end_sample INTEGER CHECK (end_sample > start_sample),
    CHECK ((start_sample IS NULL) = (end_sample IS NULL)),
    PRIMARY KEY (provenance_id, input_index)
) STRICT;

CREATE TABLE history (
    id INTEGER PRIMARY KEY,
    track_id INTEGER NOT NULL REFERENCES track(id),
    played_at INTEGER NOT NULL,
    position_samples INTEGER CHECK (position_samples >= 0)
) STRICT;

CREATE TABLE preference (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL CHECK (json_valid(value_json))
) STRICT;
