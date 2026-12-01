use std::fs::File;
use std::io::{self, Cursor, Read, Seek, SeekFrom, Take};

use flate2::read::DeflateDecoder;
use symphonia::core::io::MediaSource;
use zip::read::ZipFile;
use zip::{CompressionMethod, ZipArchive};

enum EntryReader {
    Stored(File),
    Deflated(DeflateDecoder<Take<File>>),
}

/// Gives the audio demuxer bounded reads and seeks inside one archive entry.
/// The caller verifies the entry size and CRC through the normal ZIP reader first.
pub(crate) struct ZipSource {
    reader: EntryReader,
    start: u64,
    compressed_size: u64,
    size: u64,
    position: u64,
}

impl ZipSource {
    pub(crate) fn new(mut file: File, entry: &ZipFile<'_, File>) -> io::Result<Self> {
        let start = entry.data_start();
        let compressed_size = entry.compressed_size();
        let size = entry.size();
        file.seek(SeekFrom::Start(start))?;
        let reader = match entry.compression() {
            CompressionMethod::Stored if compressed_size == size => EntryReader::Stored(file),
            CompressionMethod::Deflated => {
                EntryReader::Deflated(DeflateDecoder::new(file.take(compressed_size)))
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "unsupported ZIP encoding",
                ));
            }
        };
        Ok(Self {
            reader,
            start,
            compressed_size,
            size,
            position: 0,
        })
    }
}

impl Read for ZipSource {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let limit = buf
            .len()
            .min((self.size - self.position).try_into().unwrap_or(usize::MAX));
        let buf = &mut buf[..limit];
        let count = match &mut self.reader {
            EntryReader::Stored(file) => file.read(buf)?,
            EntryReader::Deflated(decoder) => decoder.read(buf)?,
        };
        self.position += count as u64;
        Ok(count)
    }
}

impl Seek for ZipSource {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        let target = match from {
            SeekFrom::Start(offset) => Some(offset),
            SeekFrom::End(offset) => self.size.checked_add_signed(offset),
            SeekFrom::Current(offset) => self.position.checked_add_signed(offset),
        }
        .filter(|offset| *offset <= self.size)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "seek outside ZIP entry"))?;
        match &mut self.reader {
            EntryReader::Stored(file) => {
                file.seek(SeekFrom::Start(self.start + target))?;
                self.position = target;
            }
            EntryReader::Deflated(decoder) if target < self.position => {
                let mut file = decoder.get_ref().get_ref().try_clone()?;
                file.seek(SeekFrom::Start(self.start))?;
                decoder.reset(file.take(self.compressed_size));
                self.position = 0;
            }
            EntryReader::Deflated(_) => {}
        }
        io::copy(&mut self.take(target - self.position), &mut io::sink())?;
        if self.position != target {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated ZIP entry",
            ));
        }
        Ok(target)
    }
}

impl MediaSource for ZipSource {
    fn is_seekable(&self) -> bool {
        true
    }

    fn byte_len(&self) -> Option<u64> {
        Some(self.size)
    }
}

pub(crate) const MAX_DEFLATED_BYTES: u64 = 256 * 1024 * 1024;

/// Opens one ZIP member without writing an extracted file. Only deflated members
/// are buffered, with a limit on their uncompressed size.
pub fn open_zip_audio(
    path: &std::path::Path,
    index: usize,
    name: &str,
) -> io::Result<Box<dyn MediaSource>> {
    let mut archive = ZipArchive::new(File::open(path)?).map_err(io::Error::other)?;
    let mut entry = archive.by_index(index).map_err(io::Error::other)?;
    if entry.name() != name || !entry.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("ZIP entry {index} no longer matches {name}"),
        ));
    }
    match entry.compression() {
        CompressionMethod::Stored => Ok(Box::new(ZipSource::new(File::open(path)?, &entry)?)),
        CompressionMethod::Deflated => {
            let size = entry.size();
            let too_large = || {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "deflated ZIP audio exceeds the 256 MiB uncompressed limit",
                )
            };
            if size > MAX_DEFLATED_BYTES {
                return Err(too_large());
            }
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(size as usize)
                .map_err(io::Error::other)?;
            bytes.resize(size as usize, 0);
            entry.read_exact(&mut bytes)?;
            // Check EOF and let the ZIP reader verify the CRC.
            if entry.read(&mut [0])? != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "ZIP entry size mismatch",
                ));
            }
            Ok(Box::new(Cursor::new(bytes)))
        }
        _ => Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "unsupported ZIP encoding",
        )),
    }
}
