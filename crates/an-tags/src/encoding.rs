use crate::{EncodingCandidate, ItemKey, Result, TagType};
use encoding_rs::SHIFT_JIS;
use lofty::file::{FileType, TaggedFile, TaggedFileExt};
use std::io::{self, Read, Seek, SeekFrom};

pub(crate) fn candidates(
    mut file: impl Read + Seek,
    tagged: &TaggedFile,
) -> Result<Vec<EncodingCandidate>> {
    let mut found = Vec::new();
    if tagged.tag(TagType::Id3v2).is_none() && tagged.tag(TagType::Id3v1).is_none() {
        return Ok(found);
    }
    file.rewind()?;
    if tagged.tag(TagType::Id3v2).is_some() {
        match tagged.file_type() {
            FileType::Wav | FileType::Aiff => {
                file.seek(SeekFrom::Start(12))?;
                while let Some(chunk) = header::<8>(&mut file)? {
                    let size = chunk[4..8].try_into().unwrap();
                    let size = if tagged.file_type() == FileType::Wav {
                        u32::from_le_bytes(size)
                    } else {
                        u32::from_be_bytes(size)
                    };
                    if chunk[..4].eq_ignore_ascii_case(b"id3 ") {
                        id3v2(&mut (&mut file).take(u64::from(size)), &mut found)?;
                        break;
                    }
                    file.seek(SeekFrom::Current(i64::from(size) + i64::from(size % 2)))?;
                }
            }
            _ => id3v2(&mut file, &mut found)?,
        }
    }
    if tagged.tag(TagType::Id3v1).is_some() && file.seek(SeekFrom::End(-128)).is_ok() {
        if let Some(tag) = header::<128>(&mut file)?.filter(|tag| &tag[..3] == b"TAG") {
            let comment_end = if tag[125] == 0 && tag[126] != 0 {
                125
            } else {
                127
            };
            for (key, bytes) in [
                (ItemKey::TrackTitle, &tag[3..33]),
                (ItemKey::TrackArtist, &tag[33..63]),
                (ItemKey::AlbumTitle, &tag[63..93]),
                (ItemKey::Comment, &tag[97..comment_end]),
            ] {
                candidate(TagType::Id3v1, key, bytes, &mut found);
            }
        }
    }
    Ok(found)
}

fn header<const N: usize>(reader: &mut impl Read) -> io::Result<Option<[u8; N]>> {
    let mut bytes = [0; N];
    match reader.read_exact(&mut bytes) {
        Ok(()) => Ok(Some(bytes)),
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => Ok(None),
        Err(error) => Err(error),
    }
}

fn synchsafe(bytes: [u8; 4]) -> u32 {
    bytes
        .into_iter()
        .fold(0, |value, byte| (value << 7) | u32::from(byte & 127))
}

fn deunsync(bytes: &[u8]) -> Vec<u8> {
    let mut iter = bytes.iter().copied().peekable();
    let mut data = Vec::with_capacity(bytes.len());
    while let Some(byte) = iter.next() {
        data.push(byte);
        if byte == 0xff && iter.peek() == Some(&0) {
            iter.next();
        }
    }
    data
}

fn id3v2(reader: &mut impl Read, found: &mut Vec<EncodingCandidate>) -> io::Result<()> {
    let Some(tag) = header::<10>(reader)? else {
        return Ok(());
    };
    if &tag[..3] != b"ID3" || !matches!(tag[3], 3 | 4) {
        return Ok(());
    }
    let v4 = tag[3] == 4;
    let size = synchsafe(tag[6..10].try_into().unwrap());
    let mut body = Vec::new();
    reader.take(u64::from(size)).read_to_end(&mut body)?;
    if !v4 && tag[5] & 0x80 != 0 {
        body = deunsync(&body);
    }
    let mut frames = body.as_slice();
    if tag[5] & 0x40 != 0 {
        let Some(bytes) = frames.get(..4) else {
            return Ok(());
        };
        let bytes = bytes.try_into().unwrap();
        let size = if v4 {
            synchsafe(bytes) as usize
        } else {
            u32::from_be_bytes(bytes) as usize + 4
        };
        frames = frames.get(size..).unwrap_or_default();
    }
    while let Some(header) = frames.get(..10) {
        let bytes = header[4..8].try_into().unwrap();
        let size = if v4 {
            synchsafe(bytes)
        } else {
            u32::from_be_bytes(bytes)
        } as usize;
        let Ok(id) = std::str::from_utf8(&header[..4]) else {
            break;
        };
        if size == 0 {
            break;
        }
        let Some((payload, rest)) = frames[10..].split_at_checked(size) else {
            break;
        };
        frames = rest;
        let flags = header[9];
        if (!v4 && flags & 0xc0 != 0) || (v4 && flags & 0x0c != 0) {
            continue;
        }
        let decoded;
        let payload = if v4 && (flags & 2 != 0 || tag[5] & 0x80 != 0) {
            decoded = deunsync(payload);
            decoded.as_slice()
        } else {
            payload
        };
        let prefix = usize::from((!v4 && flags & 0x20 != 0) || (v4 && flags & 0x40 != 0))
            + 4 * usize::from(v4 && flags & 1 != 0);
        let Some((&0, text)) = payload.get(prefix..).and_then(<[u8]>::split_first) else {
            continue;
        };
        let (key, text) = match id {
            "TXXX" => {
                let Some(end) = text.iter().position(|&b| b == 0) else {
                    continue;
                };
                (latin1(&text[..end]), &text[end + 1..])
            }
            "COMM" | "USLT" => {
                let Some(description_and_text) = text.get(3..) else {
                    continue;
                };
                let Some(end) = description_and_text.iter().position(|&b| b == 0) else {
                    continue;
                };
                (id.to_owned(), &description_and_text[end + 1..])
            }
            id if id.starts_with('T') => (id.to_owned(), text),
            _ => continue,
        };
        let tag_type = TagType::Id3v2;
        for value in text.split(|&byte| byte == 0) {
            candidate(tag_type, ItemKey::from_key(tag_type, &key), value, found);
        }
    }
    Ok(())
}

fn latin1(bytes: &[u8]) -> String {
    bytes.iter().copied().map(char::from).collect()
}

fn candidate(tag_type: TagType, key: ItemKey, original: &[u8], found: &mut Vec<EncodingCandidate>) {
    let end = original.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
    let original = &original[..end];
    if original.is_ascii() {
        return;
    }
    let Some(text) = SHIFT_JIS.decode_without_bom_handling_and_without_replacement(original) else {
        return;
    };
    let kana = text.chars().any(|ch| matches!(ch, '\u{3041}'..='\u{30fa}'));
    let kanji = text
        .chars()
        .filter(|ch| matches!(ch, '\u{3400}'..='\u{9fff}'))
        .count();
    if kana || kanji >= 2 {
        found.push(EncodingCandidate {
            key,
            tag_type,
            original_text: latin1(original),
            original_bytes: original.to_vec(),
            shift_jis: text.trim_end().to_owned(),
        });
    }
}
