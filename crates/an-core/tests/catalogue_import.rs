use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use an_core::{
    AudioInfo, Candidate, Catalogue, CatalogueError, Classification, LibraryView, Registration,
    Source,
};
use flacenc::component::BitRepr;
use flacenc::error::Verify;
use rusqlite::Connection;
use tempfile::tempdir;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

const RATE: u32 = 16_000;
const SAMPLES: u32 = 2_048;

fn sine(hz: f64) -> impl Iterator<Item = i16> {
    (0..SAMPLES).map(move |i| {
        let phase = std::f64::consts::TAU * hz * f64::from(i) / f64::from(RATE);
        (phase.sin() * 16_000.0) as i16
    })
}

fn wav(hz: f64) -> Vec<u8> {
    let data_bytes = SAMPLES * 2;
    let mut bytes = b"RIFF".to_vec();
    bytes.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    bytes.extend_from_slice(&RATE.to_le_bytes());
    bytes.extend_from_slice(&(RATE * 2).to_le_bytes());
    bytes.extend_from_slice(b"\x02\0\x10\0data");
    bytes.extend_from_slice(&data_bytes.to_le_bytes());
    bytes.extend(sine(hz).flat_map(i16::to_le_bytes));
    bytes
}

fn tagged_flac(hz: f64, tags: &[&str]) -> Vec<u8> {
    let mut config = flacenc::config::Encoder::default();
    config.block_size = 1024;
    let config = config.into_verified().unwrap();
    let samples: Vec<i32> = sine(hz).map(i32::from).collect();
    let source = flacenc::source::MemSource::from_samples(&samples, 1, 16, RATE as usize);
    let stream = flacenc::encode_with_fixed_block_size(&config, source, config.block_size).unwrap();
    let mut sink = flacenc::bitsink::ByteSink::new();
    stream.write(&mut sink).unwrap();
    let bytes = sink.as_slice();

    // The encoder emits just STREAMINFO. Append a final VORBIS_COMMENT block.
    assert_eq!(&bytes[..8], b"fLaC\x80\0\0\x22");
    let mut comments = Vec::new();
    let vendor = b"an-core test";
    comments.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    comments.extend_from_slice(vendor);
    comments.extend_from_slice(&(tags.len() as u32).to_le_bytes());
    for tag in tags {
        comments.extend_from_slice(&(tag.len() as u32).to_le_bytes());
        comments.extend_from_slice(tag.as_bytes());
    }
    let mut tagged = bytes[..42].to_vec();
    tagged[4] &= 0x7f;
    tagged.push(0x84);
    tagged.extend_from_slice(&(comments.len() as u32).to_be_bytes()[1..]);
    tagged.extend(comments);
    tagged.extend_from_slice(&bytes[42..]);
    tagged
}

fn hash(path: &Path) -> blake3::Hash {
    blake3::hash(&fs::read(path).unwrap())
}

fn candidate_named<'a>(candidates: &'a [Candidate], name: &str, archived: bool) -> &'a Candidate {
    candidates
        .iter()
        .find(|candidate| {
            candidate.source().name() == name
                && matches!(candidate.source(), Source::ZipEntry { .. }) == archived
        })
        .unwrap()
}

#[test]
fn creates_and_reopens_the_versioned_wal_catalogue() {
    let temp = tempdir().unwrap();
    let path = temp.path().join("catalogue.sqlite");
    let catalogue = Catalogue::open(&path).unwrap();
    assert!(catalogue.search("星空夜", 10, 0).unwrap().is_empty());
    drop(catalogue);
    let conn = Connection::open(&path).unwrap();
    let version: i64 = conn
        .pragma_query_value(None, "user_version", |row| row.get(0))
        .unwrap();
    let mode: String = conn
        .pragma_query_value(None, "journal_mode", |row| row.get(0))
        .unwrap();
    assert_eq!(version, 7);
    assert_eq!(mode, "wal");
    for table in [
        "work",
        "song",
        "recording",
        "release",
        "track",
        "content",
        "location",
        "region",
        "derived_item",
        "provenance",
        "provenance_input",
        "history",
        "listening",
        "preference",
        "source_group",
        "source_group_location",
        "track_fts",
    ] {
        let exists: bool = conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = ?1)",
                [table],
                |row| row.get(0),
            )
            .unwrap();
        assert!(exists, "missing {table}");
    }
    Catalogue::open(&path).unwrap();
    conn.pragma_update(None, "user_version", 8).unwrap();
    assert!(matches!(
        Catalogue::open(path),
        Err(CatalogueError::UnsupportedSchema(8))
    ));
}

fn video_audio_info() -> AudioInfo {
    AudioInfo {
        codec: "eac3".into(),
        sample_rate: Some(48_000),
        channels: Some(2),
        bit_depth: None,
        duration_samples: Some(96_000),
        tags: Vec::new(),
    }
}

#[test]
fn scan_registers_finished_video_via_fallback_probe() {
    let temp = tempdir().unwrap();
    let media = temp.path().join("media");
    fs::create_dir(&media).unwrap();
    let video = media.join("finished.MKV");
    let invalid = media.join("unreadable.mkv");
    let unrelated = media.join("unreadable.txt");
    let original = b"synthetic video input for the fake stream probe";
    fs::write(&video, original).unwrap();
    fs::write(&invalid, b"broken input").unwrap();
    fs::write(&unrelated, b"text").unwrap();
    let mut catalogue = Catalogue::open(temp.path().join("catalogue.sqlite")).unwrap();
    let candidates = catalogue
        .scan_with_video_probe(
            [&media],
            |_| {},
            |path| {
                if path == video {
                    Ok(video_audio_info())
                } else {
                    assert_eq!(path, invalid);
                    Err("Probe rejected the unreadable video".into())
                }
            },
        )
        .unwrap();
    let candidate = candidate_named(&candidates, "finished.MKV", false);
    assert_eq!(candidate.classification(), &Classification::New);
    assert_eq!(
        candidate_named(&candidates, "unreadable.mkv", false).classification(),
        &Classification::Unreadable {
            reason: "Probe rejected the unreadable video".into()
        },
    );
    let [Registration::Registered { track_id, .. }] = catalogue.register([candidate]).unwrap()[..]
    else {
        panic!("expected a registered video");
    };
    let track = catalogue.track_details(track_id).unwrap().unwrap();
    assert_eq!(track.hit.source, Source::File(video.clone()));
    assert!(track.extraction_only);
    assert_eq!(track.codec, "eac3");
    assert_eq!(track.sample_rate, Some(48_000));
    assert_eq!(track.channels, Some(2));
    assert_eq!(track.bit_depth, None);
    assert_eq!(track.duration_samples, Some(96_000));
    assert_eq!(fs::read(&video).unwrap(), original);
    assert_eq!(media.read_dir().unwrap().count(), 3);
}

#[test]
fn registered_video_submits_original_path_for_extraction() {
    let temp = tempdir().unwrap();
    let audio = temp.path().join("01 original.wav");
    let video = temp.path().join("02 original.mkv");
    fs::write(&audio, wav(440.0)).unwrap();
    fs::write(&video, b"synthetic video input for the fake stream probe").unwrap();
    let mut catalogue = Catalogue::open(temp.path().join("catalogue.sqlite")).unwrap();
    let candidates = catalogue
        .scan_with_video_probe(
            [&audio, &video],
            |_| {},
            |path| {
                assert_eq!(path, video);
                Ok(video_audio_info())
            },
        )
        .unwrap();
    catalogue.register(&candidates).unwrap();
    let view = LibraryView::Artist { artist: None };
    let page = catalogue.library_view_page(&view, "", 20, 0).unwrap();
    let [audio_row, video_row] = &page.rows[..] else {
        panic!("expected audio and video library rows");
    };
    assert!(video_row.extraction_only);
    let video_id = video_row.hit.track_id;
    let audio_id = audio_row.hit.track_id;
    let id = catalogue
        .submit_extraction(temp.path(), video_id, "background music")
        .unwrap();
    let jobs = catalogue.extraction_jobs().unwrap();
    assert_eq!(jobs[0].id, id);
    assert_eq!(jobs[0].track_id, video_id);
    assert_eq!(Path::new(&jobs[0].input), video);
    assert_eq!(jobs[0].archive_entry, None);
    assert!(catalogue.playable_track(video_id).unwrap().is_none());
    assert_eq!(
        catalogue.playback_queue("original", audio_id).unwrap(),
        std::slice::from_ref(audio_row)
    );
    assert_eq!(
        catalogue.library_view_queue(&view, "", audio_id).unwrap(),
        std::slice::from_ref(audio_row)
    );
}

#[test]
fn migration_indexes_existing_tracks() {
    let temp = tempdir().unwrap();
    let path = temp.path().join("catalogue.sqlite");
    for old_version in [1, 2] {
        let path = path.with_extension(old_version.to_string());
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch(include_str!("../migrations/001_catalogue.sql"))
            .unwrap();
        conn.execute_batch(
            "PRAGMA foreign_keys = ON;
             INSERT INTO file (id, path, name, size, mtime, content_hash, codec, archive_entry, archive_index)
             VALUES (7, X'', 'test.wav', 0, 0, zeroblob(32), 'pcm_s16le', 'Album/Disc 1/test.wav', 3);
             INSERT INTO track (id, file_id, title, title_normalized, artist_normalized, album_normalized)
             VALUES (9, 7, '日本語', '日本語', '', '');
             INSERT INTO region VALUES (10, 7, 0, 1, 'cue', NULL);
             INSERT INTO derived_item VALUES (11, 7, NULL, 'edit', NULL);
             INSERT INTO provenance VALUES (12, 11, 'test', '1', NULL, NULL, NULL, '{}', zeroblob(32));
             INSERT INTO provenance_input VALUES (12, 0, 7, 0, 1);
             INSERT INTO history VALUES (13, 9, 0, 0);",
        ).unwrap();
        if old_version == 2 {
            conn.execute_batch(include_str!("../migrations/002_search.sql"))
                .unwrap();
        }
        conn.pragma_update(None, "user_version", old_version)
            .unwrap();
        drop(conn);

        let catalogue = Catalogue::open(&path).unwrap();
        for query in ["日", "日本", "日本語"] {
            let hits = catalogue.search(query, 10, 0).unwrap();
            assert_eq!(hits[0].track_id, 9);
            assert_eq!(hits[0].file_id, 7);
            assert_eq!(hits[0].title, "日本語");
        }
        let groups = catalogue.source_groups().unwrap();
        assert_eq!(groups.len(), 1);
        assert!(groups[0].is_archive);
        let page = catalogue
            .source_group_tracks(groups[0].id, "", 1, 0)
            .unwrap();
        assert_eq!(page.total, 1);
        assert_eq!(page.rows[0].track.hit.file_id, 7);
        assert_eq!(page.rows[0].sub_folder.as_deref(), Some("Album/Disc 1"));
        let conn = Connection::open(&path).unwrap();
        assert!(
            !conn
                .prepare("PRAGMA foreign_key_check")
                .unwrap()
                .exists([])
                .unwrap()
        );
        for table in [
            "track",
            "location",
            "region",
            "derived_item",
            "provenance_input",
        ] {
            let content_id: i64 = conn
                .query_row(&format!("SELECT content_id FROM {table}"), [], |row| {
                    row.get(0)
                })
                .unwrap();
            assert_eq!(content_id, 7);
        }
        let history: i64 = conn
            .query_row("SELECT track_id FROM history", [], |row| row.get(0))
            .unwrap();
        assert_eq!(history, 9);
    }
}

#[test]
fn folder_group_survives_registration_and_reopen() {
    let temp = tempdir().unwrap();
    let database = temp.path().join("catalogue.sqlite");
    let root = temp.path().join("Music");
    let nested = root.join("Disc 1/first.wav");
    let top = root.join("last.wav");
    fs::create_dir_all(nested.parent().unwrap()).unwrap();
    fs::write(&nested, wav(220.0)).unwrap();
    fs::write(&top, wav(440.0)).unwrap();

    let mut catalogue = Catalogue::open(&database).unwrap();
    let file_scan = catalogue.scan([&nested]).unwrap();
    catalogue.register(&file_scan).unwrap();
    assert!(catalogue.source_groups().unwrap().is_empty());
    let folder_scan = catalogue.scan([&nested, &root]).unwrap();
    assert_eq!(folder_scan.len(), 2);
    assert!(folder_scan[0].adds_source_membership());
    let results = catalogue.register(&folder_scan).unwrap();
    assert!(matches!(
        results[0],
        Registration::SourceMembershipAdded { .. }
    ));
    assert!(
        catalogue
            .register(&folder_scan)
            .unwrap()
            .iter()
            .all(|result| matches!(result, Registration::AlreadyPresent { .. }))
    );
    drop(catalogue);

    let catalogue = Catalogue::open(database).unwrap();
    let groups = catalogue.source_groups().unwrap();
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].path, root);
    assert!(!groups[0].is_archive);
    let group = catalogue
        .source_group_tracks(groups[0].id, "", 10, 0)
        .unwrap();
    assert_eq!(group.total, 2);
    assert_eq!(group.rows[0].track.hit.source, Source::File(nested.clone()));
    assert_eq!(group.rows[1].track.hit.source, Source::File(top.clone()));
    assert_eq!(fs::read(nested).unwrap(), wav(220.0));
    assert_eq!(fs::read(top).unwrap(), wav(440.0));
}

#[test]
fn untagged_multidisc_zip_keeps_source_groups() {
    let temp = tempdir().unwrap();
    let first = temp.path().join("first.zip");
    let second = temp.path().join("second.zip");
    let mut zip = ZipWriter::new(File::create(&first).unwrap());
    let untagged = wav(220.0);
    for (entry, bytes) in [
        ("Album/Disc 2/song.wav", untagged.clone()),
        ("Album/Disc 1/song.wav", untagged),
        (
            "Album/Disc 1/a.flac",
            tagged_flac(330.0, &["ALBUM=Album", "DISCNUMBER=2", "TRACKNUMBER=1"]),
        ),
        (
            "Album/Disc 1/b.flac",
            tagged_flac(440.0, &["ALBUM=Album", "DISCNUMBER=1", "TRACKNUMBER=10/12"]),
        ),
        (
            "Album/Disc 1/z.flac",
            tagged_flac(550.0, &["ALBUM=Album", "DISCNUMBER=1", "TRACKNUMBER=2/12"]),
        ),
    ] {
        zip.start_file(entry, SimpleFileOptions::default()).unwrap();
        zip.write_all(&bytes).unwrap();
    }
    zip.finish().unwrap();
    fs::copy(&first, &second).unwrap();
    let database = temp.path().join("catalogue.sqlite");
    let mut catalogue = Catalogue::open(&database).unwrap();
    let candidates = catalogue.scan([&first, &second]).unwrap();
    catalogue.register(&candidates).unwrap();
    drop(catalogue);

    let catalogue = Catalogue::open(database).unwrap();
    let groups = catalogue.source_groups().unwrap();
    assert_eq!(groups.len(), 2);
    let mut members = Vec::new();
    for (group, archive) in groups.iter().zip([first, second]) {
        assert!(group.is_archive);
        assert_eq!(group.path, archive);
        let page = catalogue.source_group_tracks(group.id, "", 10, 0).unwrap();
        assert_eq!(page.total, 5);
        for (row, (sub_folder, name, index)) in page.rows.iter().zip([
            ("Album/Disc 1", "z.flac", 4),
            ("Album/Disc 1", "b.flac", 3),
            ("Album/Disc 1", "song.wav", 1),
            ("Album/Disc 1", "a.flac", 2),
            ("Album/Disc 2", "song.wav", 0),
        ]) {
            assert_eq!(row.sub_folder.as_deref(), Some(sub_folder));
            assert_eq!(
                row.track.hit.source,
                Source::ZipEntry {
                    archive: archive.clone(),
                    index,
                    entry: format!("{sub_folder}/{name}"),
                }
            );
        }
        let disc_one = &page.rows[2].track.hit;
        let disc_two = &page.rows[4].track.hit;
        assert_eq!(disc_one.album, None);
        assert_eq!(disc_two.album, None);
        assert_eq!(disc_one.track_id, disc_two.track_id);
        assert_ne!(disc_one.file_id, disc_two.file_id);
        let queue = catalogue
            .library_view_queue_from(
                &LibraryView::Source { group_id: group.id },
                "",
                disc_two.track_id,
                Some(disc_two.file_id),
            )
            .unwrap();
        assert_eq!(queue.len(), 1);
        assert_eq!(&queue[0].hit, disc_two);
        members.push(disc_one.file_id);
    }
    assert_ne!(members[0], members[1]);
}

#[test]
fn saved_region_rejects_the_first_frame_past_decoded_eof() {
    let temp = tempdir().unwrap();
    let db = temp.path().join("catalogue.sqlite");
    let path = temp.path().join("source.wav");
    fs::write(&path, wav(440.0)).unwrap();
    let mut catalogue = Catalogue::open(&db).unwrap();
    let candidates = catalogue.scan([path]).unwrap();
    let Registration::Registered { track_id, .. } = catalogue.register(&candidates).unwrap()[0]
    else {
        panic!("source was not registered");
    };

    // Container metadata can count frames which the playback decoder trims.
    Connection::open(&db)
        .unwrap()
        .execute(
            "UPDATE content SET duration_samples = duration_samples + 1",
            [],
        )
        .unwrap();
    let end = u64::from(SAMPLES);
    let valid = catalogue.save_region(track_id, end - 1, end).unwrap();
    assert!(matches!(
        catalogue.save_region(track_id, end - 1, end + 1),
        Err(CatalogueError::InvalidRegion)
    ));
    assert_eq!(catalogue.list_regions(track_id).unwrap(), [valid]);
}

#[test]
fn scans_folders_and_zip_entries_and_preserves_original_bytes() {
    let temp = tempdir().unwrap();
    let root = temp.path().join("input");
    let sub = root.join("sub");
    fs::create_dir_all(&sub).unwrap();
    let seed = temp.path().join("同名.wav");
    let same_name = sub.join("同名.wav");
    let new_wav = root.join("新しい曲.wav");
    let broken = root.join("broken.wav");
    let zip_path = root.join("音声.zip");
    fs::write(&seed, wav(220.0)).unwrap();
    fs::write(&same_name, wav(330.0)).unwrap();
    fs::write(&new_wav, wav(440.0)).unwrap();
    fs::write(&broken, b"broken audio").unwrap();
    let mut archive = ZipWriter::new(File::create(&zip_path).unwrap());
    archive
        .add_directory("disc/", SimpleFileOptions::default())
        .unwrap();
    for (name, method, bytes) in [
        (
            "disc/種のコピー.wav",
            CompressionMethod::Deflated,
            fs::read(&seed).unwrap(),
        ),
        (
            "disc/同名.wav",
            CompressionMethod::Stored,
            fs::read(&same_name).unwrap(),
        ),
        (
            "disc/新しい曲.wav",
            CompressionMethod::Deflated,
            fs::read(&new_wav).unwrap(),
        ),
        ("disc/収録限定.wav", CompressionMethod::Deflated, wav(550.0)),
        (
            "disc/broken.wav",
            CompressionMethod::Stored,
            fs::read(&broken).unwrap(),
        ),
    ] {
        archive
            .start_file(
                name,
                SimpleFileOptions::default().compression_method(method),
            )
            .unwrap();
        archive.write_all(&bytes).unwrap();
    }
    drop(archive.finish().unwrap());
    let originals = [&seed, &same_name, &new_wav, &broken, &zip_path];
    let before =
        originals.map(|path| (hash(path), fs::metadata(path).unwrap().modified().unwrap()));

    let mut catalogue = Catalogue::open(temp.path().join("catalogue.sqlite")).unwrap();
    let seed_scan = catalogue.scan([&seed]).unwrap();
    let [Registration::Registered { file_id: 1, .. }] = catalogue.register(&seed_scan).unwrap()[..]
    else {
        panic!("seed file was not registered");
    };

    let candidates = catalogue.scan([&root, &zip_path]).unwrap();
    assert_eq!(candidates.len(), 8);
    let archived_seed = candidate_named(&candidates, "種のコピー.wav", true);
    assert_eq!(
        archived_seed.classification(),
        &Classification::AdditionalLocation { content_id: 1 }
    );
    assert_eq!(archived_seed.content_hash(), Some(before[0].0));
    for archived in [false, true] {
        let same = candidate_named(&candidates, "同名.wav", archived);
        assert_eq!(
            same.classification(),
            &Classification::SameNameDifferentContent
        );
        assert_eq!(same.content_hash(), Some(before[1].0));
        let new = candidate_named(&candidates, "新しい曲.wav", archived);
        assert_eq!(new.classification(), &Classification::New);
        assert_eq!(new.content_hash(), Some(before[2].0));
        let audio = new.audio().unwrap();
        assert_eq!(audio.codec, "pcm_s16le");
        assert_eq!(audio.sample_rate, Some(RATE));
        assert_eq!(audio.channels, Some(1));
        assert_eq!(audio.bit_depth, Some(16));
        assert_eq!(audio.duration_samples, Some(u64::from(SAMPLES)));
        let corrupt = candidate_named(&candidates, "broken.wav", archived);
        assert!(matches!(
            corrupt.classification(),
            Classification::Unreadable { .. }
        ));
        assert_eq!(corrupt.content_hash(), Some(before[3].0));
    }

    let direct = candidate_named(&candidates, "新しい曲.wav", false);
    let archived_copy = candidate_named(&candidates, "新しい曲.wav", true);
    let zip_only = candidate_named(&candidates, "収録限定.wav", true);
    let selected = [direct, archived_copy, zip_only, archived_seed];
    let results = catalogue.register(selected).unwrap();
    assert!(matches!(results[0], Registration::Registered { .. }));
    assert!(matches!(
        results[1],
        Registration::LocationAdded { content_id: 2, .. }
    ));
    assert!(matches!(results[2], Registration::Registered { .. }));
    assert!(matches!(
        results[3],
        Registration::LocationAdded { content_id: 1, .. }
    ));
    let repeated = catalogue.register(selected).unwrap();
    assert!(
        repeated
            .iter()
            .all(|result| matches!(result, Registration::AlreadyPresent { .. }))
    );
    assert_eq!(catalogue.search("新しい曲", 10, 0).unwrap().len(), 1);
    let zip_hit = &catalogue.search("収録限定", 10, 0).unwrap()[0];
    assert_eq!(&zip_hit.source, zip_only.source());
    assert!(
        matches!(&zip_hit.source, Source::ZipEntry { entry, .. } if entry == "disc/収録限定.wav")
    );
    assert_eq!(
        originals.map(|path| (hash(path), fs::metadata(path).unwrap().modified().unwrap())),
        before
    );
    assert_eq!(fs::read_dir(&root).unwrap().count(), 4);
    assert_eq!(fs::read_dir(&sub).unwrap().count(), 1);
}

#[test]
fn searches_japanese_and_nfkc_normalized_flac_tags() {
    let temp = tempdir().unwrap();
    let first = temp.path().join("first.flac");
    let second = temp.path().join("second.flac");
    let tags = [
        "TITLE=月光夜 ＡＢＣ ｶﾞ 火\"雪 %_",
        "ARTIST=山田太郎",
        "ALBUM=夜の作品集",
    ];
    fs::write(&first, tagged_flac(440.0, &tags)).unwrap();
    fs::write(&second, tagged_flac(550.0, &tags)).unwrap();
    let mut catalogue = Catalogue::open(temp.path().join("catalogue.sqlite")).unwrap();
    let candidates = catalogue.scan([&first, &second]).unwrap();
    let audio = candidates[0].audio().unwrap_or_else(|| {
        panic!(
            "generated FLAC was not readable: {:?}",
            candidates[0].classification()
        )
    });
    assert_eq!(audio.codec, "flac");
    assert_eq!(audio.sample_rate, Some(RATE));
    assert_eq!(audio.channels, Some(1));
    assert_eq!(audio.bit_depth, Some(16));
    assert_eq!(audio.duration_samples, Some(u64::from(SAMPLES)));
    assert_eq!(audio.tags.len(), 3);
    catalogue.register(&candidates).unwrap();

    for query in [
        "月",
        "月光",
        "月光夜",
        "山",
        "山田",
        "田太郎",
        "作",
        "作品",
        "作品集",
        "ABC",
        "ＡＢ",
        "ガ",
        "火\"雪",
        "%_",
        "\\",
    ] {
        let hits = catalogue.search(query, 10, 0).unwrap();
        if query == "\\" {
            assert!(hits.is_empty());
        } else {
            assert_eq!(hits.len(), 2, "query {query:?}");
            assert_eq!(hits[0].title, "月光夜 ＡＢＣ ｶﾞ 火\"雪 %_");
            assert_eq!(hits[0].artist.as_deref(), Some("山田太郎"));
            assert_eq!(hits[0].album.as_deref(), Some("夜の作品集"));
        }
    }
    assert!(catalogue.search("月鳥", 10, 0).unwrap().is_empty());
    for query in ["月", "月光夜"] {
        let hits = catalogue.search(query, 10, 0).unwrap();
        assert_eq!(catalogue.search(query, 1, 1).unwrap(), hits[1..]);
        assert!(catalogue.search(query, 1, 2).unwrap().is_empty());
    }
}

#[test]
fn rolls_back_batch_errors_and_rejects_changed_sources() {
    let temp = tempdir().unwrap();
    let path = temp.path().join("catalogue.sqlite");
    let first = temp.path().join("first.wav");
    let later = temp.path().join("later.wav");
    let broken = temp.path().join("broken.wav");
    fs::write(&first, wav(180.0)).unwrap();
    fs::write(&later, wav(440.0)).unwrap();
    fs::write(&broken, b"bad audio").unwrap();
    let mut catalogue = Catalogue::open(&path).unwrap();
    let candidates = catalogue.scan([&first, &later, &broken]).unwrap();
    assert!(matches!(
        catalogue.register(&candidates),
        Err(CatalogueError::UnreadableCandidate { .. })
    ));

    let inspector = Connection::open(&path).unwrap();
    inspector
        .execute_batch(
            "CREATE TRIGGER reject_later BEFORE INSERT ON track WHEN new.title = 'later' BEGIN
            SELECT RAISE(ABORT, 'test registration failure');
         END;",
        )
        .unwrap();
    assert!(matches!(
        catalogue.register(&candidates[..2]),
        Err(CatalogueError::Sqlite(_))
    ));
    for table in ["content", "location", "track"] {
        let count: i64 = inspector
            .query_row(&format!("SELECT count(*) FROM {table}"), [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(count, 0, "partial writes in {table}");
    }
    assert!(catalogue.search("first", 10, 0).unwrap().is_empty());
    inspector
        .execute_batch("DROP TRIGGER reject_later;")
        .unwrap();
    fs::OpenOptions::new()
        .append(true)
        .open(&later)
        .unwrap()
        .write_all(b"changed")
        .unwrap();
    assert!(
        matches!(catalogue.register(&candidates[..2]), Err(CatalogueError::SourceChanged(p)) if p == later)
    );
    assert!(catalogue.search("first", 10, 0).unwrap().is_empty());
    assert!(matches!(
        catalogue.register(&candidates[..1]).unwrap()[0],
        Registration::Registered { .. }
    ));
}

#[test]
fn one_track_has_three_locations_and_playback_falls_back() {
    let temp = tempdir().unwrap();
    let path = temp.path().join("catalogue.sqlite");
    let first = temp.path().join("first/song.wav");
    let copy = temp.path().join("copy/song.wav");
    for path in [&first, &copy] {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, wav(0.0)).unwrap();
    }
    let zipped = temp.path().join("music.zip");
    let mut archive = ZipWriter::new(File::create(&zipped).unwrap());
    archive
        .start_file(
            "album/song.wav",
            SimpleFileOptions::default().compression_method(CompressionMethod::Deflated),
        )
        .unwrap();
    archive.write_all(&wav(0.0)).unwrap();
    archive.finish().unwrap();

    let mut catalogue = Catalogue::open(&path).unwrap();
    let candidates = catalogue.scan([&first, &copy, &zipped]).unwrap();
    let results = catalogue.register(&candidates).unwrap();
    let Registration::Registered { track_id, file_id } = results[0] else {
        panic!("expected a new track");
    };
    assert_eq!(catalogue.track_page("", 10, 0).unwrap().total, 1);
    let conn = Connection::open(&path).unwrap();
    let count: i64 = conn
        .query_row("SELECT count(*) FROM location", [], |row| row.get(0))
        .unwrap();
    assert_eq!(count, 3);
    assert_eq!(
        catalogue
            .playable_track(track_id)
            .unwrap()
            .unwrap()
            .hit
            .source
            .path(),
        first
    );

    fs::remove_file(&first).unwrap();
    let queue = catalogue.playback_queue("", track_id).unwrap();
    assert_eq!(queue.len(), 1);
    assert_eq!(queue[0].hit.source.path(), copy);
    assert!(
        conn.query_row(
            "SELECT missing FROM location WHERE id = ?1",
            [file_id],
            |row| row.get::<_, bool>(0)
        )
        .unwrap()
    );
    fs::remove_file(copy).unwrap();
    let source = catalogue
        .playable_track(track_id)
        .unwrap()
        .unwrap()
        .hit
        .source;
    assert!(matches!(source, Source::ZipEntry { archive, .. } if archive == zipped));
    fs::remove_file(zipped).unwrap();
    assert!(catalogue.playable_track(track_id).unwrap().is_none());
    fs::write(&first, wav(0.0)).unwrap();
    File::options()
        .write(true)
        .open(&first)
        .unwrap()
        .set_modified(
            std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(946_684_800),
        )
        .unwrap();
    let restored = catalogue.scan([&first]).unwrap();
    assert_eq!(
        restored[0].classification(),
        &Classification::LocationNeedsRefresh { file_id }
    );
    catalogue.register(&restored).unwrap();
    assert_eq!(
        catalogue
            .playable_track(track_id)
            .unwrap()
            .unwrap()
            .hit
            .source
            .path(),
        first
    );
    assert_eq!(catalogue.track_page("", 10, 0).unwrap().total, 1);
    // Replacing a registered source may keep its metadata but change its content.
    let original_mtime = fs::metadata(&first).unwrap().modified().unwrap();
    fs::write(&first, wav(220.0)).unwrap();
    File::options()
        .write(true)
        .open(&first)
        .unwrap()
        .set_modified(original_mtime)
        .unwrap();
    let replacement = catalogue.scan([&first]).unwrap();
    assert_eq!(
        replacement[0].classification(),
        &Classification::SameNameDifferentContent
    );
    let [
        Registration::Registered {
            track_id: replacement_id,
            ..
        },
    ] = catalogue.register(&replacement).unwrap()[..]
    else {
        panic!("expected a new track for the replacement content");
    };
    assert!(catalogue.playable_track(track_id).unwrap().is_none());
    assert!(catalogue.playable_track(replacement_id).unwrap().is_some());
}

fn checkerboard_bmp() -> Vec<u8> {
    let mut bmp = b"BM".to_vec();
    bmp.extend((54_u32 + 32 * 32 * 3).to_le_bytes());
    bmp.extend([0; 4]);
    bmp.extend(54_u32.to_le_bytes());
    bmp.extend(40_u32.to_le_bytes());
    bmp.extend(32_u32.to_le_bytes());
    bmp.extend(32_u32.to_le_bytes());
    bmp.extend([1, 0, 24, 0]);
    bmp.extend([0; 24]);
    for y in 0..32 {
        for x in 0..32 {
            bmp.extend([if (x + y) % 2 == 0 { 255 } else { 0 }; 3]);
        }
    }
    bmp
}

#[test]
fn zip_member_errors_keep_readable_siblings_registrable() {
    let temp = tempdir().unwrap();
    let zipped = temp.path().join("music.zip");
    let cover = checkerboard_bmp();
    let mut archive = ZipWriter::new(File::create(&zipped).unwrap());
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    for (name, data) in [
        ("Album/broken.wav", b"not audio".as_slice()),
        ("Album/cover.bmp", cover.as_slice()),
        ("Album/good.wav", wav(440.0).as_slice()),
    ] {
        archive.start_file(name, options).unwrap();
        archive.write_all(data).unwrap();
    }
    drop(archive.finish().unwrap());

    // Change the stored cover payload without updating its ZIP checksum.
    let mut bytes = fs::read(&zipped).unwrap();
    let offset = bytes
        .windows(cover.len())
        .position(|bytes| bytes == cover)
        .unwrap();
    bytes[offset] ^= 1;
    fs::write(&zipped, bytes).unwrap();

    let mut catalogue = Catalogue::open(temp.path().join("catalogue.sqlite")).unwrap();
    let candidates = catalogue.scan([&zipped]).unwrap();
    assert_eq!(candidates.len(), 3);
    for (index, name) in ["broken.wav", "cover.bmp"].into_iter().enumerate() {
        let candidate = candidate_named(&candidates, name, true);
        assert_eq!(
            candidate.source(),
            &Source::ZipEntry {
                archive: zipped.clone(),
                index,
                entry: format!("Album/{name}"),
            }
        );
        assert!(matches!(
            candidate.classification(),
            Classification::Unreadable { reason } if !reason.trim().is_empty()
        ));
    }
    let good = candidate_named(&candidates, "good.wav", true);
    assert!(matches!(
        catalogue.register([good]).unwrap().as_slice(),
        [Registration::Registered { .. }]
    ));
}

#[test]
fn zip_cover_inherits_from_album_folder() {
    let temp = tempdir().unwrap();
    let zipped = temp.path().join("music.zip");
    let cover = checkerboard_bmp();
    let mut archive = ZipWriter::new(File::create(&zipped).unwrap());
    for (name, data) in [
        ("Album/Disc 1/first.wav", wav(440.0).as_slice()),
        ("Album/Disc 2/second.wav", wav(880.0).as_slice()),
        ("Album/cover.bmp", cover.as_slice()),
        ("Album/Disc 1/cover.bmp", cover.as_slice()),
    ] {
        archive
            .start_file(name, SimpleFileOptions::default())
            .unwrap();
        archive.write_all(data).unwrap();
    }
    drop(archive.finish().unwrap());

    let mut catalogue = Catalogue::open(temp.path().join("catalogue.sqlite")).unwrap();
    let candidates = catalogue.scan([&zipped]).unwrap();
    assert_eq!(candidates.len(), 2);
    for (name, entry, index) in [
        ("first.wav", "Album/Disc 1/cover.bmp", 3),
        ("second.wav", "Album/cover.bmp", 2),
    ] {
        let candidate = candidate_named(&candidates, name, true);
        let [Registration::Registered { file_id, .. }] =
            catalogue.register([candidate]).unwrap()[..]
        else {
            panic!("expected {name} to register");
        };
        assert_eq!(
            catalogue.registered_artwork(file_id).unwrap(),
            vec![(
                0,
                Some(Source::ZipEntry {
                    archive: zipped.clone(),
                    index,
                    entry: entry.into(),
                }),
            )]
        );
    }
}

fn wave_with_id3(title: &[u8], cover: &[u8]) -> Vec<u8> {
    let mut frames = Vec::new();
    let mut append = |id: &[u8; 4], data: &[u8]| {
        frames.extend(id);
        frames.extend((data.len() as u32).to_be_bytes());
        frames.extend([0, 0]);
        frames.extend(data);
    };
    append(b"TIT2", &[&[0], title].concat());
    append(b"TPE1", b"\0Artist");
    append(b"TPE2", b"\0Album Artist");
    append(b"TALB", b"\0Album");
    append(b"TRCK", b"\x003/12");
    append(b"TPOS", b"\x001/2");
    append(b"TYER", b"\x002025");
    append(b"TCON", b"\0Ambient");
    let mut composer = vec![1, 0xff, 0xfe];
    composer.extend("作曲家名".encode_utf16().flat_map(u16::to_le_bytes));
    append(b"TCOM", &composer);
    append(b"APIC", &[b"\0image/bmp\0\x03\0", cover].concat());
    let mut tag = b"ID3\x03\0\0".to_vec();
    tag.extend([21, 14, 7, 0].map(|shift| ((frames.len() >> shift) & 127) as u8));
    tag.extend(frames);
    let mut bytes = wav(0.0);
    bytes.extend(b"id3 ");
    bytes.extend((tag.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&tag);
    if !tag.len().is_multiple_of(2) {
        bytes.push(0);
    }
    let size = (bytes.len() - 8) as u32;
    bytes[4..8].copy_from_slice(&size.to_le_bytes());
    bytes
}

#[test]
fn imports_observed_tags_shift_jis_and_artwork_from_files_and_zip() {
    let temp = tempdir().unwrap();
    let db = temp.path().join("tags.sqlite");
    let wav_path = temp.path().join("song.wav");
    let zipped = temp.path().join("music.zip");
    let cover = checkerboard_bmp();
    let shift_jis = [0x93, 0xfa, 0x96, 0x7b, 0x8c, 0xea]; // 日本語
    let bytes = wave_with_id3(&shift_jis, &cover);
    fs::write(&wav_path, &bytes).unwrap();
    fs::write(temp.path().join("cover.bmp"), &cover).unwrap();
    let mut archive = ZipWriter::new(File::create(&zipped).unwrap());
    for (name, data) in [("disc/song.wav", &bytes), ("disc/cover.bmp", &cover)] {
        archive
            .start_file(
                name,
                SimpleFileOptions::default().compression_method(CompressionMethod::Deflated),
            )
            .unwrap();
        archive.write_all(data).unwrap();
    }
    archive.finish().unwrap();

    let mut catalogue = Catalogue::open(&db).unwrap();
    let candidates = catalogue.scan([&zipped, &wav_path]).unwrap();
    assert_eq!(candidates.len(), 2);
    assert!(
        candidates
            .iter()
            .all(|candidate| candidate.title() == "日本語")
    );
    catalogue.register(&candidates).unwrap();

    let conn = Connection::open(&db).unwrap();
    for (field, value) in [
        ("title", "日本語"),
        ("artist", "Artist"),
        ("album_artist", "Album Artist"),
        ("album", "Album"),
        ("track_number", "3"),
        ("track_total", "12"),
        ("disc_number", "1"),
        ("disc_total", "2"),
        ("genre", "Ambient"),
        ("composer", "作曲家名"),
    ] {
        let stored: String = conn
            .query_row(
                "SELECT value FROM observed_tag WHERE field = ?1",
                [field],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(stored, value, "{field}");
    }
    let date: String = conn
        .query_row(
            "SELECT value FROM observed_tag WHERE field IN ('year', 'recording_date')",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(date, "2025");
    let original: Vec<u8> = conn
        .query_row(
            "SELECT original_bytes FROM observed_tag WHERE field = 'title'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(original, shift_jis);

    let picture_counts: (i64, i64, i64, i64) = conn.query_row(
        "SELECT count(*), count(embedded_tag), count(sidecar_path), count(sidecar_archive_index)
         FROM artwork WHERE width = 32 AND height = 32 AND effective_width > 0 AND effective_height > 0",
        [], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))).unwrap();
    assert_eq!(picture_counts, (4, 2, 2, 1));
    for query in [
        "日",
        "日本",
        "日本語",
        "作",
        "作曲",
        "作曲家",
        "album artist",
    ] {
        assert_eq!(catalogue.search(query, 10, 0).unwrap().len(), 1, "{query}");
    }
}
