use super::*;

fn silent_wav(frames: u32) -> Vec<u8> {
    let mut wav = b"RIFF".to_vec();
    wav.extend((36 + frames * 2).to_le_bytes());
    wav.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    wav.extend(16_000u32.to_le_bytes());
    wav.extend(32_000u32.to_le_bytes());
    wav.extend(b"\x02\0\x10\0data");
    wav.extend((frames * 2).to_le_bytes());
    wav.resize(44 + frames as usize * 2, 0);
    wav
}

#[test]
fn views_page_groups_and_keep_queue_order() {
    let dir = tempfile::tempdir().unwrap();
    let mut catalogue = Catalogue::open(dir.path().join("library.sqlite")).unwrap();
    let mut ids = Vec::new();
    for (index, artist, album_artist, disc, number) in [
        (1, "Soloist", "Band", "2/2", "1"),
        (2, "Band", "Band", "1/2", "10"),
        (3, "Other", "Other", "1", "1"),
        (4, "Band", "Band", "1/2", "2/10"),
    ] {
        let path = dir.path().join(format!("Track {index}.wav"));
        std::fs::write(&path, silent_wav(400 + index)).unwrap();
        let candidates = catalogue.scan([path]).unwrap();
        let Registration::Registered { track_id, .. } = catalogue.register(&candidates).unwrap()[0]
        else {
            panic!("silent fixture was not registered");
        };
        ids.push(track_id);
        catalogue
            .change_tags(
                &[
                    ("artist", artist),
                    ("album_artist", album_artist),
                    ("album", "Live"),
                    ("disc_number", disc),
                    ("track_number", number),
                ]
                .map(|(field, value)| TagChange {
                    id: track_id,
                    field: field.into(),
                    before: None,
                    after: Some(vec![value.into()]),
                }),
            )
            .unwrap();
        let actual: Option<i64> = catalogue
            .conn
            .query_row(
                "SELECT registered_at_ms FROM track WHERE id=?1",
                [track_id],
                |r| r.get(0),
            )
            .unwrap();
        assert!(actual.is_some());
        catalogue
            .conn
            .execute(
                "UPDATE track SET registered_at_ms=?2 WHERE id=?1",
                params![track_id, 10 - index],
            )
            .unwrap();
    }
    let [a, b, c, d] = ids[..] else {
        unreachable!()
    };
    let albums = catalogue.library_groups(true, "", 1, 0).unwrap();
    assert_eq!(albums.total, 2);
    assert_eq!(
        (albums.rows[0].artist.as_deref(), albums.rows[0].count),
        (Some("Band"), 3)
    );
    let next = catalogue.library_groups(true, "", 1, 1).unwrap();
    assert_eq!(
        (next.rows[0].artist.as_deref(), next.rows[0].count),
        (Some("Other"), 1)
    );
    assert_eq!(next.rows[0].album.as_deref(), Some("Live"));
    assert!(
        catalogue
            .library_groups(true, "", 1, 2)
            .unwrap()
            .rows
            .is_empty()
    );
    let artists = catalogue.library_groups(false, "", 2, 1).unwrap();
    assert_eq!(artists.total, 3);
    assert_eq!(
        artists
            .rows
            .iter()
            .map(|row| (row.artist.as_deref(), row.count))
            .collect::<Vec<_>>(),
        [(Some("Other"), 1), (Some("Soloist"), 1)]
    );

    let track_ids = |tracks: Vec<TrackDetails>| {
        tracks
            .into_iter()
            .map(|track| track.hit.track_id)
            .collect::<Vec<_>>()
    };
    let album = LibraryView::Album {
        artist: Some("Band".into()),
        album: Some("Live".into()),
    };
    let page = catalogue.library_view_page(&album, "", 2, 0).unwrap();
    assert_eq!(page.total, 3);
    assert_eq!(track_ids(page.rows), [d, b]);
    assert_eq!(
        track_ids(catalogue.library_view_page(&album, "", 2, 2).unwrap().rows),
        [a]
    );
    assert_eq!(
        track_ids(catalogue.library_view_queue(&album, "", b).unwrap()),
        [b, a]
    );
    assert_eq!(
        track_ids(
            catalogue
                .library_view_page(&album, "Track 2", 3, 0)
                .unwrap()
                .rows
        ),
        [b]
    );
    assert!(
        catalogue
            .library_view_queue(&album, "", c)
            .unwrap()
            .is_empty()
    );
    let artist = LibraryView::Artist {
        artist: Some("Band".into()),
    };
    assert_eq!(
        track_ids(catalogue.library_view_page(&artist, "", 1, 1).unwrap().rows),
        [d]
    );
    assert_eq!(
        track_ids(
            catalogue
                .library_view_page(&LibraryView::Recent, "", 3, 1)
                .unwrap()
                .rows
        ),
        [b, c, d]
    );
    assert_eq!(
        track_ids(
            catalogue
                .library_view_queue(&LibraryView::Recent, "", c)
                .unwrap()
        ),
        [c, d]
    );

    for (id, at, counted) in [
        (a, 10, true),
        (a, 11, true),
        (b, 12, true),
        (c, 13, true),
        (d, 14, false),
    ] {
        catalogue
            .save_listen(None, id, at, 100, counted, ListenOutcome::Skipped)
            .unwrap();
    }
    let frequent = catalogue
        .library_view_page(&LibraryView::Frequent, "", 2, 1)
        .unwrap();
    assert_eq!(frequent.total, 3);
    assert_eq!(track_ids(frequent.rows), [c, b]);
    assert_eq!(
        track_ids(
            catalogue
                .library_view_queue(&LibraryView::Frequent, "", a)
                .unwrap()
        ),
        [a, c, b]
    );
    let summary = catalogue.listening_summary(a).unwrap();
    assert_eq!((summary.count, summary.last_at_ms), (2, Some(11)));
    assert_eq!(summary.recent[0].outcome, "skipped");
    assert_eq!(catalogue.listening_summary(d).unwrap().count, 0);
    for at in 20..45 {
        catalogue
            .save_listen(None, a, at, 5, false, ListenOutcome::Skipped)
            .unwrap();
    }
    let summary = catalogue.listening_summary(a).unwrap();
    assert_eq!((summary.count, summary.recent.len()), (2, 20));
    assert_eq!(summary.recent.last().unwrap().started_at_ms, 25);

    catalogue.conn.execute_batch(
        "INSERT INTO derived_item (id, content_id, kind)
           SELECT 1, content_id, 'extraction' FROM track ORDER BY id LIMIT 1;
         INSERT INTO extraction_job (id, track_id, content_id, location_id, input_path, title, request, output_dir)
           SELECT 1, t.id, t.content_id, l.id, l.path, t.title, 'music', ''
           FROM track t JOIN location l ON t.content_id=l.content_id ORDER BY t.id LIMIT 1;
         INSERT INTO extraction_result (id, job_id, derived_id, label, status, path, details)
           VALUES (1, 1, 1, 'Music', 'done', X'', '{}');",
    ).unwrap();
    catalogue
        .save_listen(None, -1, 99, 20, true, ListenOutcome::Ended)
        .unwrap();
    let derived = catalogue.listening_summary(-1).unwrap();
    assert_eq!((derived.count, derived.last_at_ms), (1, Some(99)));
    assert_eq!(catalogue.listening_summary(a).unwrap().count, 2);
}
