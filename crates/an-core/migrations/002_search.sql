CREATE VIRTUAL TABLE track_fts USING fts5(
    title_normalized, artist_normalized, album_normalized,
    content='track', content_rowid='id', tokenize='trigram case_sensitive 1'
);

INSERT INTO track_fts(track_fts) VALUES ('rebuild');

CREATE TRIGGER track_insert AFTER INSERT ON track BEGIN
    INSERT INTO track_fts(rowid, title_normalized, artist_normalized, album_normalized)
    VALUES (new.id, new.title_normalized, new.artist_normalized, new.album_normalized);
END;

CREATE TRIGGER track_delete AFTER DELETE ON track BEGIN
    INSERT INTO track_fts(track_fts, rowid, title_normalized, artist_normalized, album_normalized)
    VALUES ('delete', old.id, old.title_normalized, old.artist_normalized, old.album_normalized);
END;

CREATE TRIGGER track_update AFTER UPDATE ON track BEGIN
    INSERT INTO track_fts(track_fts, rowid, title_normalized, artist_normalized, album_normalized)
    VALUES ('delete', old.id, old.title_normalized, old.artist_normalized, old.album_normalized);
    INSERT INTO track_fts(rowid, title_normalized, artist_normalized, album_normalized)
    VALUES (new.id, new.title_normalized, new.artist_normalized, new.album_normalized);
END;
