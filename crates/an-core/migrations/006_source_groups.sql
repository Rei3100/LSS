CREATE TABLE source_group (
    id INTEGER PRIMARY KEY,
    path BLOB NOT NULL,
    is_archive INTEGER NOT NULL CHECK (is_archive IN (0, 1)),
    UNIQUE (path, is_archive)
) STRICT;

CREATE TABLE source_group_location (
    group_id INTEGER NOT NULL REFERENCES source_group(id) ON DELETE CASCADE,
    location_id INTEGER NOT NULL REFERENCES location(id) ON DELETE CASCADE,
    sub_folder TEXT,
    relative_path TEXT NOT NULL,
    PRIMARY KEY (group_id, location_id)
) STRICT;

CREATE INDEX source_group_location_by_location ON source_group_location(location_id);

-- Existing ZIP locations retain their archive paths and member names.
INSERT INTO source_group (path, is_archive)
SELECT DISTINCT path, 1 FROM location WHERE archive_entry IS NOT NULL;

WITH RECURSIVE members(group_id, location_id, folder_prefix, remaining, separator) AS (
    SELECT g.id, l.id, '', l.archive_entry, instr(replace(l.archive_entry, char(92), '/'), '/')
    FROM location l JOIN source_group g ON g.path = l.path AND g.is_archive = 1
    WHERE l.archive_entry IS NOT NULL
    UNION ALL
    SELECT group_id, location_id, folder_prefix || substr(remaining, 1, separator),
           substr(remaining, separator + 1),
           instr(replace(substr(remaining, separator + 1), char(92), '/'), '/')
    FROM members WHERE separator > 0
)
INSERT INTO source_group_location (group_id, location_id, sub_folder, relative_path)
SELECT group_id, location_id, substr(folder_prefix, 1, length(folder_prefix) - 1), ''
FROM members WHERE separator = 0;
