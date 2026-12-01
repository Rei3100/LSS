use std::collections::BTreeMap;

use an_tags::ItemKey;
use rusqlite::{Connection, TransactionBehavior, params};
use serde::{Deserialize, Serialize};

use super::{Catalogue, CatalogueError, normalize};

pub const TAG_FIELDS: &[(ItemKey, &str)] = &[
    (ItemKey::TrackTitle, "title"),
    (ItemKey::TrackArtist, "artist"),
    (ItemKey::TrackArtists, "artists"),
    (ItemKey::AlbumArtist, "album_artist"),
    (ItemKey::AlbumTitle, "album"),
    (ItemKey::TrackNumber, "track_number"),
    (ItemKey::TrackTotal, "track_total"),
    (ItemKey::DiscNumber, "disc_number"),
    (ItemKey::DiscTotal, "disc_total"),
    (ItemKey::RecordingDate, "recording_date"),
    (ItemKey::ReleaseDate, "release_date"),
    (ItemKey::OriginalReleaseDate, "original_release_date"),
    (ItemKey::Year, "year"),
    (ItemKey::Genre, "genre"),
    (ItemKey::Composer, "composer"),
    (ItemKey::Lyricist, "lyricist"),
    (ItemKey::Arranger, "arranger"),
    (ItemKey::Comment, "comment"),
    (ItemKey::Lyrics, "lyrics"),
];

pub type TagValues = BTreeMap<String, Vec<String>>;

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TagSnapshot {
    pub id: i64,
    pub title: String,
    pub observed: TagValues,
    pub overrides: TagValues,
    pub encodings: BTreeMap<String, Vec<EncodingChoice>>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EncodingChoice {
    pub index: usize,
    pub original: String,
    pub shift_jis: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TagChange {
    pub id: i64,
    pub field: String,
    pub before: Option<Vec<String>>,
    pub after: Option<Vec<String>>,
}

impl Catalogue {
    pub fn tag_snapshots(&self, ids: &[i64]) -> Result<Vec<TagSnapshot>, CatalogueError> {
        let tx = self.conn.unchecked_transaction()?;
        let result = ids.iter().map(|&id| snapshot(&tx, id)).collect();
        tx.commit()?;
        result
    }

    /// Applies the batch atomically and returns a checked inverse for one-level undo.
    pub fn change_tags(&mut self, changes: &[TagChange]) -> Result<Vec<TagChange>, CatalogueError> {
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut tracks = BTreeMap::new();
        let mut inverse = Vec::with_capacity(changes.len());
        for change in changes {
            if !TAG_FIELDS.iter().any(|(_, field)| *field == change.field) {
                return Err(CatalogueError::InvalidTagField(change.field.clone()));
            }
            let tags = match tracks.entry(change.id) {
                std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert(snapshot(&tx, change.id)?)
                }
            };
            if tags.overrides.get(&change.field) != change.before.as_ref() {
                return Err(CatalogueError::TagConflict);
            }
            tx.execute(
                "DELETE FROM track_tag_override WHERE track_id = ?1 AND field = ?2",
                params![change.id, change.field],
            )?;
            if let Some(values) = &change.after {
                let mut insert =
                    tx.prepare_cached("INSERT INTO track_tag_override VALUES (?1, ?2, ?3, ?4)")?;
                if values.is_empty() {
                    insert.execute(params![change.id, change.field, 0, Option::<String>::None])?;
                }
                for (index, value) in values.iter().enumerate() {
                    insert.execute(params![
                        change.id,
                        change.field,
                        i64::try_from(index)?,
                        value
                    ])?;
                }
                tags.overrides.insert(change.field.clone(), values.clone());
            } else {
                tags.overrides.remove(&change.field);
            }
            inverse.push(TagChange {
                id: change.id,
                field: change.field.clone(),
                before: change.after.clone(),
                after: change.before.clone(),
            });
        }
        for id in tracks.keys() {
            update_search(&tx, &snapshot(&tx, *id)?)?;
        }
        tx.commit()?;
        inverse.reverse();
        Ok(inverse)
    }
}

fn snapshot(conn: &Connection, id: i64) -> Result<TagSnapshot, CatalogueError> {
    let (title, content, artist, album, name): (String, i64, Option<String>, Option<String>, String) =
        conn.prepare_cached("SELECT t.title, t.content_id, t.artist, t.album, l.name FROM track t
            JOIN location l ON l.id = (SELECT id FROM location WHERE content_id=t.content_id ORDER BY missing,id LIMIT 1)
            WHERE t.id=?1")?.query_row([id], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?)))?;
    let mut observed = TagValues::new();
    let mut encodings = BTreeMap::<String, Vec<EncodingChoice>>::new();
    let mut stmt = conn.prepare_cached(
        "SELECT field, value, original_bytes FROM observed_tag
        WHERE content_id=?1 ORDER BY field,value_index",
    )?;
    let mut rows = stmt.query([content])?;
    while let Some(row) = rows.next()? {
        let field: String = row.get(0)?;
        let value: String = row.get(1)?;
        let values = observed.entry(field.clone()).or_default();
        if let Some(bytes) = row.get::<_, Option<Vec<u8>>>(2)? {
            encodings.entry(field).or_default().push(EncodingChoice {
                index: values.len(),
                original: bytes.into_iter().map(char::from).collect(),
                shift_jis: value.clone(),
            });
        }
        values.push(value);
    }

    // Older catalogues only retained the three library display columns.
    let stem = std::path::Path::new(&name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(&name);
    if title != stem {
        observed
            .entry("title".into())
            .or_insert_with(|| vec![title.clone()]);
    }
    if let Some(artist) = artist.filter(|_| !observed.contains_key("artists")) {
        observed
            .entry("artist".into())
            .or_insert_with(|| vec![artist]);
    }
    if let Some(album) = album {
        observed
            .entry("album".into())
            .or_insert_with(|| vec![album]);
    }
    let mut overrides = TagValues::new();
    let mut stmt = conn.prepare_cached(
        "SELECT field, value FROM track_tag_override
        WHERE track_id=?1 ORDER BY field,value_index",
    )?;
    let mut rows = stmt.query([id])?;
    while let Some(row) = rows.next()? {
        let values = overrides.entry(row.get(0)?).or_default();
        if let Some(value) = row.get(1)? {
            values.push(value);
        }
    }
    let title = overrides.get("title").map_or_else(
        || {
            observed
                .get("title")
                .and_then(|values| values.first())
                .cloned()
                .unwrap_or(title)
        },
        |values| values.first().cloned().unwrap_or_default(),
    );
    Ok(TagSnapshot {
        id,
        title,
        observed,
        overrides,
        encodings,
    })
}

fn update_search(conn: &Connection, tags: &TagSnapshot) -> Result<(), CatalogueError> {
    let mut effective = tags.observed.clone();
    effective.extend(tags.overrides.clone());
    let first = |field| {
        effective
            .get(field)
            .and_then(|values| values.first())
            .map(String::as_str)
    };
    let all = effective
        .values()
        .flatten()
        .map(|value| normalize(value))
        .collect::<Vec<_>>()
        .join("\n");
    conn.prepare_cached(
        "UPDATE track SET title_normalized=?1, artist_normalized=?2,
        album_normalized=?3, tags_normalized=?4 WHERE id=?5",
    )?
    .execute(params![
        normalize(&tags.title),
        normalize(
            first("artist")
                .or_else(|| first("artists"))
                .unwrap_or_default()
        ),
        normalize(first("album").unwrap_or_default()),
        all,
        tags.id
    ])?;
    Ok(())
}

pub(super) fn refresh_search(conn: &Connection, content_id: i64) -> Result<(), CatalogueError> {
    let mut stmt = conn.prepare_cached("SELECT id FROM track WHERE content_id=?1")?;
    for id in stmt.query_map([content_id], |row| row.get(0))? {
        update_search(conn, &snapshot(conn, id?)?)?;
    }
    Ok(())
}
