use crate::{read_tags, Error, Fields, ItemKey, ItemValue, Picture, Result, TagType};
use lofty::config::WriteOptions;
use lofty::file::TaggedFileExt;
use lofty::tag::{Tag, TagExt, TagItem};
use serde_json::Value;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::process::{Command, Stdio};

/// Exports the supplied catalogue snapshot. The destination must be new.
/// Requires ffprobe on PATH. Publishes the copy only after verification.
/// MP4 cover atoms accept PictureType::Other and no description because the
/// format cannot preserve those attributes.
pub fn export(
    source: &Path,
    destination: &Path,
    fields: &Fields,
    pictures: &[Picture],
) -> Result<()> {
    let parent = destination
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut source_file = File::open(source)?;
    let mut staging = tempfile::NamedTempFile::new_in(parent)?;
    io::copy(&mut source_file, staging.as_file_mut())?;
    let (tagged, _) = read_tags(staging.path())?;
    let primary = tagged.primary_tag_type();
    for secondary in tagged
        .tags()
        .iter()
        .map(Tag::tag_type)
        .filter(|kind| *kind != primary)
    {
        staging.as_file_mut().rewind()?;
        secondary.remove_from(staging.as_file_mut())?;
    }
    let mut tag = Tag::new(primary);
    for (key, values) in fields {
        let key = writable_key(key, primary);
        if primary == TagType::Ape && values.len() > 1 {
            let parts: Option<Vec<_>> = values.iter().map(ItemValue::text).collect();
            let parts = parts.ok_or_else(|| Error::UnwritableField(key.clone()))?;
            tag.push_unchecked(TagItem::new(key, ItemValue::Text(parts.join("\0"))));
            continue;
        }
        for value in values {
            // Lofty also supports format-specific keys such as Vorbis custom fields.
            tag.push_unchecked(TagItem::new(key.clone(), value.clone()));
        }
    }
    for picture in pictures {
        if primary == TagType::Ape {
            let kind = picture.pic_type();
            let key = kind.as_ape_key().ok_or(Error::MetadataMismatch)?;
            tag.push_unchecked(TagItem::new(
                ItemKey::Unknown(key.to_owned()),
                ItemValue::Binary(picture.as_ape_bytes()),
            ));
        } else {
            tag.push_picture(picture.clone());
        }
    }
    if primary == TagType::Ape {
        prepare_ape_footer(staging.as_file_mut())?;
    }
    staging.as_file_mut().rewind()?;
    tag.save_to(staging.as_file_mut(), WriteOptions::default())?;
    let (written, actual) = read_tags(staging.path())?;
    for (key, values) in fields {
        if actual.get(key).map(Vec::as_slice).unwrap_or_default() != values.as_slice() {
            return Err(Error::UnwritableField(key.clone()));
        }
    }
    let written_pictures = crate::ordered_tags(&written).flat_map(Tag::pictures);
    if actual.keys().any(|key| !fields.contains_key(key))
        || !written_pictures
            .map(picture_identity)
            .eq(pictures.iter().map(picture_identity))
    {
        return Err(Error::MetadataMismatch);
    }
    if !audio_data_equal(source, staging.path())? {
        return Err(Error::AudioMismatch);
    }
    staging.as_file().sync_all()?;
    staging
        .persist_noclobber(destination)
        .map_err(|error| error.error)?;
    Ok(())
}

// Lofty 0.22 assumes every APEv2 footer has a corresponding header when
// replacing the tag. Supply the header on the staging copy for footer-only tags.
fn prepare_ape_footer(file: &mut File) -> Result<()> {
    const HAS_HEADER: u32 = 1 << 31;
    const IS_HEADER: u32 = 1 << 29;

    let len = file.metadata()?.len();
    if len < 32 {
        return Ok(());
    }
    file.seek(SeekFrom::End(-32))?;
    let mut footer = [0; 32];
    file.read_exact(&mut footer)?;
    if &footer[..8] != b"APETAGEX" || footer[8..12] != 2000u32.to_le_bytes() {
        return Ok(());
    }
    let flags = u32::from_le_bytes(footer[20..24].try_into().unwrap());
    if flags & HAS_HEADER != 0 {
        return Ok(());
    }
    let size = u32::from_le_bytes(footer[12..16].try_into().unwrap());
    let position = len
        .checked_sub(u64::from(size))
        .filter(|_| size >= 32)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid APEv2 footer size"))?;
    file.seek(SeekFrom::Start(position))?;
    let mut items = Vec::new();
    file.take(u64::from(size - 32)).read_to_end(&mut items)?;

    file.seek(SeekFrom::Start(position))?;
    let mut header = footer;
    header[20..24].copy_from_slice(&(flags | HAS_HEADER | IS_HEADER).to_le_bytes());
    footer[20..24].copy_from_slice(&(flags | HAS_HEADER).to_le_bytes());
    file.write_all(&header)?;
    file.write_all(&items)?;
    file.write_all(&footer)?;
    Ok(())
}

fn writable_key(key: &ItemKey, kind: TagType) -> ItemKey {
    match (kind, key) {
        (TagType::Mp4Ilst, ItemKey::Arranger) => {
            ItemKey::Unknown("----:com.apple.iTunes:ARRANGER".into())
        }
        (TagType::Id3v2, ItemKey::Arranger) => ItemKey::Unknown("ARRANGER".into()),
        (TagType::VorbisComments | TagType::Ape, ItemKey::ComposerSortOrder) => {
            ItemKey::Unknown("COMPOSERSORT".into())
        }
        (TagType::Ape, ItemKey::RecordingDate) => ItemKey::Unknown("DATE".into()),
        (_, ItemKey::Unknown(native)) if kind != TagType::VorbisComments => {
            ItemKey::from_key(kind, native)
        }
        _ => key.clone(),
    }
}

fn picture_identity(picture: &Picture) -> (crate::PictureType, Option<&str>, &[u8]) {
    (picture.pic_type(), picture.description(), picture.data())
}

/// Compares SHA-256 of every encoded audio packet, in stream order, plus codec
/// initialization bytes. Container padding, metadata and embedded art are ignored.
/// Modern APE files are compared directly over their declared audio bytes and
/// headers. Other formats return an error if ffprobe cannot read audio packets.
pub fn audio_data_equal(left: &Path, right: &Path) -> Result<bool> {
    let mut left_file = File::open(left)?;
    let mut right_file = File::open(right)?;
    if let (Some(left_len), Some(right_len)) = (
        ape_audio_length(&mut left_file)?,
        ape_audio_length(&mut right_file)?,
    ) {
        return Ok(
            left_len == right_len && equal_prefix(&mut left_file, &mut right_file, left_len)?
        );
    }
    Ok(audio_signature(left)? == audio_signature(right)?)
}

// APE 3.98+ declares the exact compressed data length in its descriptor.
// Some demuxers extend the last packet into appended metadata.
fn ape_audio_length(file: &mut File) -> Result<Option<u64>> {
    let mut descriptor = [0; 52];
    match file.read_exact(&mut descriptor) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(error) => return Err(error.into()),
    }
    if &descriptor[..4] != b"MAC "
        || u16::from_le_bytes(descriptor[4..6].try_into().unwrap()) < 3980
    {
        return Ok(None);
    }
    let part = |offset| {
        u64::from(u32::from_le_bytes(
            descriptor[offset..offset + 4].try_into().unwrap(),
        ))
    };
    let data_len = part(24) + (part(28) << 32);
    let offset = part(8) + part(12) + part(16) + part(20);
    let length = offset
        .checked_add(data_len)
        .filter(|&end| part(8) >= 52 && part(12) >= 24 && data_len > 0 && end > offset)
        .ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "invalid APE audio descriptor")
        })?;
    if length > file.metadata()?.len() {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated APE audio").into());
    }
    file.rewind()?;
    Ok(Some(length))
}

fn equal_prefix(left: &mut File, right: &mut File, mut length: u64) -> io::Result<bool> {
    let (mut a, mut b) = ([0; 8192], [0; 8192]);
    while length > 0 {
        let count = length.min(a.len() as u64) as usize;
        left.read_exact(&mut a[..count])?;
        right.read_exact(&mut b[..count])?;
        if a[..count] != b[..count] {
            return Ok(false);
        }
        length -= count as u64;
    }
    Ok(true)
}

fn audio_signature(path: &Path) -> Result<Vec<(Value, Vec<Value>)>> {
    let mut command = ffprobe_command();
    let output = command
        .args([
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-select_streams",
            "a",
            "-show_packets",
            "-show_streams",
            "-show_data_hash",
            "sha256",
            "-show_entries",
            "stream=index,codec_name,extradata_hash:packet=stream_index,data_hash",
            "-of",
            "json",
            "-i",
        ])
        .arg(path.canonicalize()?)
        .stdin(Stdio::null())
        .output()
        .map_err(|error| Error::AudioProbe(error.to_string()))?;
    if !output.status.success() || !output.stderr.is_empty() {
        return Err(Error::AudioProbe(
            String::from_utf8_lossy(&output.stderr).trim().to_owned(),
        ));
    }
    let data: Value = serde_json::from_slice(&output.stdout)
        .map_err(|error| Error::AudioProbe(error.to_string()))?;
    let streams = data["streams"]
        .as_array()
        .filter(|streams| !streams.is_empty())
        .ok_or_else(|| Error::AudioProbe("no audio streams".into()))?;
    let packets = data["packets"]
        .as_array()
        .filter(|packets| !packets.is_empty())
        .ok_or_else(|| Error::AudioProbe("no audio packets".into()))?;
    streams
        .iter()
        .map(|stream| {
            let hashes: Vec<_> = packets
                .iter()
                .filter(|packet| packet["stream_index"] == stream["index"])
                .map(|packet| packet["data_hash"].clone())
                .collect();
            if hashes.is_empty() || hashes.iter().any(|hash| !hash.is_string()) {
                return Err(Error::AudioProbe("missing audio packet hashes".into()));
            }
            Ok((
                serde_json::json!([stream["codec_name"], stream["extradata_hash"]]),
                hashes,
            ))
        })
        .collect()
}

fn ffprobe_command() -> Command {
    let mut command = Command::new("ffprobe");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    command
}

/// Checks that packet verification will be available before export starts.
pub fn check_ffprobe() -> Result<()> {
    let status = ffprobe_command()
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map_err(|error| Error::AudioProbe(error.to_string()))?;
    if !status.success() {
        return Err(Error::AudioProbe(format!("-version failed: {status}")));
    }
    Ok(())
}
