CREATE TABLE IF NOT EXISTS setting (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
) STRICT;

CREATE TABLE extraction_job (
    id INTEGER PRIMARY KEY,
    track_id INTEGER NOT NULL REFERENCES track(id),
    content_id INTEGER NOT NULL REFERENCES content(id),
    location_id INTEGER NOT NULL REFERENCES location(id),
    input_path BLOB NOT NULL,
    archive_entry TEXT,
    archive_index INTEGER,
    title TEXT NOT NULL,
    request TEXT NOT NULL,
    range_start INTEGER,
    range_end INTEGER,
    output_dir TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'queued' CHECK (state IN
        ('queued', 'running', 'stop_requested', 'stopped', 'resumable', 'failed', 'completed')),
    created_at INTEGER NOT NULL DEFAULT (unixepoch()),
    started_at INTEGER,
    finished_at INTEGER,
    reason TEXT,
    worker_result TEXT CHECK (json_valid(worker_result))
) STRICT;

CREATE TABLE extraction_event (
    id INTEGER PRIMARY KEY,
    job_id INTEGER NOT NULL REFERENCES extraction_job(id),
    at INTEGER NOT NULL DEFAULT (unixepoch()),
    phase TEXT NOT NULL,
    details TEXT NOT NULL CHECK (json_valid(details))
) STRICT;

CREATE TABLE extraction_result (
    id INTEGER PRIMARY KEY,
    job_id INTEGER NOT NULL REFERENCES extraction_job(id),
    derived_id INTEGER UNIQUE REFERENCES derived_item(id),
    label TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('done', 'none', 'held', 'unsupported')),
    path BLOB,
    details TEXT NOT NULL CHECK (json_valid(details)),
    CHECK ((path IS NULL) = (derived_id IS NULL)),
    CHECK ((status = 'done') = (derived_id IS NOT NULL))
) STRICT;

CREATE INDEX extraction_queue ON extraction_job(state, id);
CREATE INDEX extraction_events ON extraction_event(job_id, id);
CREATE INDEX extraction_results ON extraction_result(job_id, id);
