use an_tags::{
    audio_data_equal, estimate_resolution, export, inspect, preview, selection_value,
    ArtworkSource, Edit, Fields, FileType, ItemKey, ItemValue, Picture, PictureType,
    SelectionValue, TagType,
};
use image::{imageops::FilterType, DynamicImage, GrayImage, ImageFormat, Luma};
use std::fs;
use std::io::{Cursor, Write};
use std::path::Path;
use std::process::Command;

fn ffmpeg(args: &[&str], path: &Path) {
    let mut command = Command::new("ffmpeg");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    let result = command
        .args([
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=mono",
            "-t",
            "0.15",
        ])
        .args(args)
        .arg(path)
        .output()
        .expect("ffmpeg is required to generate silence");
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}

fn text(s: &str) -> Vec<ItemValue> {
    vec![ItemValue::Text(s.into())]
}

#[test]
fn reads_native_tags() {
    let dir = tempfile::tempdir().unwrap();
    for (extension, codec, expected) in [
        ("flac", "flac", FileType::Flac),
        ("mp3", "libmp3lame", FileType::Mpeg),
        ("m4a", "aac", FileType::Mp4),
        ("ogg", "libvorbis", FileType::Vorbis),
        ("opus", "libopus", FileType::Opus),
        ("wav", "pcm_s16le", FileType::Wav),
        ("aiff", "pcm_s16be", FileType::Aiff),
        ("wv", "wavpack", FileType::WavPack),
    ] {
        let path = dir.path().join(format!("source.{extension}"));
        ffmpeg(&["-c:a", codec, "-metadata", "title=Silence"], &path);
        let tags = inspect(&path).unwrap_or_else(|error| panic!("{extension}: {error}"));
        let destination = dir.path().join(format!("export.{extension}"));
        let fields = Fields::from([(ItemKey::TrackTitle, text("New title"))]);
        export(&path, &destination, &fields, &[])
            .unwrap_or_else(|error| panic!("{extension} export: {error}"));
        assert_eq!(
            inspect(&destination).unwrap().fields[&ItemKey::TrackTitle],
            text("New title")
        );
        assert_eq!(tags.format, expected);
        assert_eq!(
            tags.fields.get(&ItemKey::TrackTitle),
            Some(&text("Silence")),
            "{extension}"
        );
    }
}

#[test]
fn ape_reads_native_tag() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("source.ape");
    // APE 3.99 descriptor and header, one silent mono frame.
    let mut bytes = b"MAC ".to_vec();
    for value in [3990u16, 0] {
        bytes.extend(value.to_le_bytes());
    }
    for value in [52u32, 24, 4, 0, 12, 0, 0] {
        bytes.extend(value.to_le_bytes());
    }
    bytes.extend([0; 16]);
    for value in [2000u16, 32] {
        bytes.extend(value.to_le_bytes());
    }
    for value in [73728u32, 4096, 1] {
        bytes.extend(value.to_le_bytes());
    }
    for value in [16u16, 1] {
        bytes.extend(value.to_le_bytes());
    }
    for value in [44100u32, 80, 0x8000_0000, 1, 0] {
        bytes.extend(value.to_le_bytes());
    }
    let tag_start = bytes.len();
    bytes.extend(7u32.to_le_bytes());
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(b"Title\0Silence");
    let tag_size = (bytes.len() - tag_start) as u32 + 32;
    bytes.extend(b"APETAGEX");
    for value in [2000u32, tag_size, 1, 0, 0, 0] {
        bytes.extend(value.to_le_bytes());
    }
    fs::write(&path, bytes).unwrap();
    let result = inspect(&path).unwrap();
    assert_eq!(result.format, FileType::Ape);
    assert_eq!(result.fields[&ItemKey::TrackTitle], text("Silence"));
    let output = dir.path().join("new.ape");
    let fields = Fields::from([
        (ItemKey::TrackTitle, text("New")),
        (ItemKey::TrackArtist, [text("One"), text("Two")].concat()),
    ]);
    export(&path, &output, &fields, &[picture(PictureType::CoverFront)]).unwrap();
    let result = inspect(&output).unwrap();
    assert_eq!(result.fields, fields);
    assert_eq!(
        result.artwork[0].picture.pic_type(),
        PictureType::CoverFront
    );
}

fn id3v2(version: u8, payload: &[u8]) -> Vec<u8> {
    assert!(payload.len() < 100);
    let mut tag = vec![
        b'I',
        b'D',
        b'3',
        version,
        0,
        0,
        0,
        0,
        0,
        payload.len() as u8 + 11,
    ];
    tag.extend(b"TIT2");
    tag.extend([0, 0, 0, payload.len() as u8 + 1, 0, 0, 0]);
    tag.extend(payload);
    tag
}

#[test]
fn id3_versions_and_shift_jis_are_reported_without_changing_the_text() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base.mp3");
    ffmpeg(
        &[
            "-c:a",
            "libmp3lame",
            "-id3v2_version",
            "0",
            "-write_id3v1",
            "0",
        ],
        &base,
    );
    let audio = fs::read(base).unwrap();
    let (japanese, _, _) = encoding_rs::SHIFT_JIS.encode("日本語の曲");
    let mut v1 = [0u8; 128];
    v1[..3].copy_from_slice(b"TAG");
    v1[3..3 + japanese.len()].copy_from_slice(&japanese);
    v1[33..39].copy_from_slice(b"Artist");
    v1[127] = 255;
    for version in [0, 3, 4] {
        let path = dir.path().join(format!("{version}.mp3"));
        let mut bytes = if version == 0 {
            Vec::new()
        } else {
            id3v2(version, &japanese)
        };
        bytes.extend(&audio);
        bytes.extend(v1);
        fs::write(&path, bytes).unwrap();
        let result = inspect(&path).unwrap();
        assert_eq!(result.fields[&ItemKey::TrackArtist], text("Artist"));
        let kind = if version == 0 {
            TagType::Id3v1
        } else {
            TagType::Id3v2
        };
        let candidate = result
            .encoding_candidates
            .iter()
            .find(|candidate| candidate.tag_type == kind && candidate.key == ItemKey::TrackTitle)
            .unwrap();
        assert_eq!(candidate.shift_jis, "日本語の曲");
        assert_eq!(candidate.original_bytes, japanese.as_ref());
        assert_ne!(result.fields[&ItemKey::TrackTitle], text("日本語の曲"));
        let output = dir.path().join(format!("{version}-new.mp3"));
        let fields = Fields::from([(ItemKey::TrackTitle, text("New"))]);
        export(&path, &output, &fields, &[picture(PictureType::CoverFront)]).unwrap();
        let result = inspect(&output).unwrap();
        assert_eq!(result.fields, fields);
        assert_eq!(
            result.artwork[0].picture.pic_type(),
            PictureType::CoverFront
        );
        assert!(result.encoding_candidates.is_empty());
    }
}

fn texture(size: u32) -> DynamicImage {
    let mut seed = 1949u32;
    let gray = GrayImage::from_fn(size, size, |_, _| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        Luma([(seed >> 24) as u8])
    });
    DynamicImage::ImageLuma8(gray)
}

fn picture(kind: PictureType) -> Picture {
    let mut encoded = Cursor::new(Vec::new());
    texture(50)
        .write_to(&mut encoded, ImageFormat::Png)
        .unwrap();
    encoded.set_position(0);
    let mut picture = Picture::from_reader(&mut encoded).unwrap();
    picture.set_pic_type(kind);
    picture
}

#[test]
fn estimates_upscaled_artwork() {
    let original = texture(96);
    let upscaled = original.resize_exact(576, 576, FilterType::CatmullRom);
    let effective = estimate_resolution(&upscaled).unwrap();
    assert!((75..=165).contains(&effective.width), "{effective:?}");
    assert_eq!(effective.width, effective.height);
    assert!((90..=96).contains(&estimate_resolution(&original).unwrap().width));
    assert!(estimate_resolution(&DynamicImage::new_luma8(30, 20)).is_none());
    let large = texture(500).resize_exact(3000, 3000, FilterType::CatmullRom);
    let effective = estimate_resolution(&large).unwrap();
    assert!((400..=675).contains(&effective.width), "{effective:?}");
}

#[test]
fn bulk_edit_preview_handles_missing_mixed_same_and_overrides() {
    let title = ItemKey::TrackTitle;
    let artist = ItemKey::TrackArtist;
    let left = Fields::from([(title.clone(), text("A")), (artist.clone(), text("B"))]);
    let right = Fields::from([(artist.clone(), text("B"))]);
    let selection = [&left, &right];
    assert_eq!(selection_value(&selection, &title), SelectionValue::Mixed);
    assert_eq!(
        selection_value(&selection, &artist),
        SelectionValue::Same(&text("B"))
    );
    assert_eq!(
        selection_value(&selection, &ItemKey::AlbumTitle),
        SelectionValue::Empty
    );
    let diffs = preview(
        &selection,
        &[
            (title.clone(), Edit::Delete),
            (artist.clone(), Edit::Keep),
            (title.clone(), Edit::Replace(text("New"))),
        ],
    );
    assert_eq!(diffs.len(), 2);
    assert_eq!(diffs[0].index, 0);
    assert_eq!(diffs[0].before, text("A"));
    assert_eq!(diffs[1].index, 1);
    assert!(diffs[1].before.is_empty());
    assert_eq!(diffs[1].after, text("New"));
    assert_eq!(
        preview(&selection, &[(title.clone(), Edit::Delete)]).len(),
        1
    );
    assert_eq!(left[&title], text("A"));
}

#[test]
fn export_publishes_verified_copy_and_preserves_original_and_existing_paths() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("source.flac");
    let output = dir.path().join("output.flac");
    ffmpeg(&["-c:a", "flac", "-metadata", "title=Original"], &source);
    let baseline = fs::read(&source).unwrap();
    let key = ItemKey::Unknown("X-Custom".into());
    let fields = Fields::from([
        (ItemKey::TrackTitle, text("New")),
        (
            ItemKey::TrackArtist,
            vec![
                ItemValue::Text("Artist 1".into()),
                ItemValue::Text("Artist 2".into()),
            ],
        ),
        (ItemKey::TrackNumber, text("2")),
        (ItemKey::TrackTotal, text("10")),
        (key, text("extra")),
    ]);
    let front = picture(PictureType::CoverFront);
    let back = picture(PictureType::CoverBack);
    let pictures = [front, back];
    fs::write(dir.path().join("folder.png"), pictures[0].data()).unwrap();
    export(&source, &output, &fields, &pictures).unwrap();
    assert_eq!(fs::read(&source).unwrap(), baseline);
    assert!(audio_data_equal(&source, &output).unwrap());
    let result = inspect(&output).unwrap();
    assert_eq!(result.fields, fields);
    assert_eq!(result.artwork.len(), 3);
    assert_eq!(result.artwork[1].picture.pic_type(), PictureType::CoverBack);
    assert!(matches!(
        result.artwork[2].source,
        ArtworkSource::Sidecar(_)
    ));
    assert_eq!(result.artwork[2].dimensions.unwrap().width, 50);
    let output_bytes = fs::read(&output).unwrap();
    assert!(export(&source, &output, &Fields::new(), &[]).is_err());
    assert_eq!(fs::read(&output).unwrap(), output_bytes);
    assert!(export(&source, &source, &Fields::new(), &[]).is_err());
    assert_eq!(fs::read(&source).unwrap(), baseline);
}

#[test]
fn detects_different_audio_packets() {
    let dir = tempfile::tempdir().unwrap();
    let left = dir.path().join("left.wav");
    let right = dir.path().join("right.wav");
    ffmpeg(&["-c:a", "pcm_s16le"], &left);
    let mut bytes = fs::read(&left).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::File::create(&right).unwrap().write_all(&bytes).unwrap();
    assert!(!audio_data_equal(&left, &right).unwrap());
}

#[test]
fn wav_reads_info_and_id3_and_removes_both_on_export() {
    use lofty::tag::{Tag, TagExt};
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("source.wav");
    let output = dir.path().join("output.wav");
    ffmpeg(
        &["-c:a", "pcm_s16le", "-metadata", "title=From RIFF"],
        &source,
    );
    let mut id3 = Tag::new(TagType::Id3v2);
    id3.insert_text(ItemKey::TrackArtist, "From ID3".into());
    id3.save_to_path(&source, Default::default()).unwrap();
    let first = inspect(&source).unwrap();
    assert_eq!(first.fields[&ItemKey::TrackTitle], text("From RIFF"));
    assert_eq!(first.fields[&ItemKey::TrackArtist], text("From ID3"));
    export(&source, &output, &Fields::new(), &[]).unwrap();
    assert!(inspect(&output).unwrap().fields.is_empty());
}

#[test]
fn reads_and_writes_mp4_freeform_fields_and_cover_atom() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("source.m4a");
    let output = dir.path().join("output.m4a");
    ffmpeg(&["-c:a", "aac"], &source);
    let fields = Fields::from([
        (ItemKey::Arranger, text("Arranger")),
        (ItemKey::ComposerSortOrder, text("Composer, The")),
        (ItemKey::ReplayGainTrackGain, text("-4.12 dB")),
        (
            ItemKey::MusicBrainzRecordingId,
            text("00000000-0000-0000-0000-000000000000"),
        ),
    ]);
    export(&source, &output, &fields, &[picture(PictureType::Other)]).unwrap();
    let result = inspect(&output).unwrap();
    assert_eq!(result.fields, fields);
    assert_eq!(result.artwork[0].picture.pic_type(), PictureType::Other);
}

#[test]
fn reads_id3_on_raw_aac() {
    let dir = tempfile::tempdir().unwrap();
    let audio = dir.path().join("silence.aac");
    ffmpeg(&["-c:a", "aac"], &audio);
    let tagged = dir.path().join("tagged.aac");
    let mut bytes = id3v2(4, b"Silence AAC");
    bytes.extend(fs::read(audio).unwrap());
    fs::write(&tagged, bytes).unwrap();
    let result = inspect(&tagged).unwrap();
    assert_eq!(result.format, FileType::Aac);
    assert_eq!(result.fields[&ItemKey::TrackTitle], text("Silence AAC"));
}
