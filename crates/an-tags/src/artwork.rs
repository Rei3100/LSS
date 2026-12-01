use crate::{MimeType, Picture, PictureType, Result, TagType};
use image::{imageops::FilterType, DynamicImage, GrayImage, ImageReader};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArtworkSource {
    Embedded(TagType),
    Sidecar(PathBuf),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resolution {
    pub width: u32,
    pub height: u32,
}

#[derive(Debug)]
pub struct Artwork {
    pub source: ArtworkSource,
    pub picture: Picture,
    pub dimensions: Option<Resolution>,
    /// Unknown for undecodable images or images with too little detail.
    pub effective_resolution: Option<Resolution>,
}

impl Artwork {
    pub(crate) fn new(source: ArtworkSource, picture: Picture) -> Self {
        let dimensions = reader(picture.data())
            .and_then(|reader| reader.into_dimensions().ok())
            .map(|(width, height)| Resolution { width, height });
        let effective_resolution = reader(picture.data())
            .and_then(|reader| reader.decode().ok())
            .and_then(|image| estimate_resolution(&image));
        Self {
            source,
            picture,
            dimensions,
            effective_resolution,
        }
    }
}

fn reader(data: &[u8]) -> Option<ImageReader<Cursor<&[u8]>>> {
    ImageReader::new(Cursor::new(data))
        .with_guessed_format()
        .ok()
}

fn sidecar_format(path: &Path, include_other_images: bool) -> Option<(PictureType, MimeType)> {
    let stem = path.file_stem()?.to_str()?;
    let kind = match stem.to_ascii_lowercase().as_str() {
        "cover" | "folder" | "front" | "album" | "albumart" => PictureType::CoverFront,
        "back" | "backcover" => PictureType::CoverBack,
        "disc" | "cd" => PictureType::Media,
        _ if include_other_images => PictureType::CoverFront,
        _ => return None,
    };
    let mime = match path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("jpg" | "jpeg") => MimeType::Jpeg,
        Some("png") => MimeType::Png,
        Some("gif") => MimeType::Gif,
        Some("webp") => MimeType::from_str("image/webp"),
        Some("bmp") => MimeType::Bmp,
        _ => return None,
    };
    Some((kind, mime))
}

/// Inspects a conventional cover filename from a file or an archive member.
pub fn inspect_sidecar(
    path: &Path,
    read: impl FnOnce() -> std::io::Result<Vec<u8>>,
) -> Result<Option<Artwork>> {
    read_sidecar(path, false, read)
}

/// Inspects any supported image in a folder chosen for artwork comparison.
pub fn inspect_image_sidecar(
    path: &Path,
    read: impl FnOnce() -> std::io::Result<Vec<u8>>,
) -> Result<Option<Artwork>> {
    read_sidecar(path, true, read)
}

fn read_sidecar(
    path: &Path,
    include_other_images: bool,
    read: impl FnOnce() -> std::io::Result<Vec<u8>>,
) -> Result<Option<Artwork>> {
    let Some((kind, mime)) = sidecar_format(path, include_other_images) else {
        return Ok(None);
    };
    let picture = Picture::new_unchecked(kind, Some(mime), None, read()?);
    Ok(Some(Artwork::new(
        ArtworkSource::Sidecar(path.into()),
        picture,
    )))
}

pub fn inspect_sidecars(path: &Path) -> Result<Vec<Artwork>> {
    let directory = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut result = Vec::new();
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        if entry.file_type()?.is_file() {
            let path = entry.path();
            if let Some(artwork) = inspect_sidecar(&path, || fs::read(&path))? {
                result.push(artwork);
            }
        }
    }
    result.sort_by(|a, b| match (&a.source, &b.source) {
        (ArtworkSource::Sidecar(a), ArtworkSource::Sidecar(b)) => a.cmp(b),
        _ => std::cmp::Ordering::Equal,
    });
    Ok(result)
}

/// Estimates linear resolution by measuring luminance error after reduction and
/// reconstruction. This is a detail estimate and depends on the image content.
pub fn estimate_resolution(image: &DynamicImage) -> Option<Resolution> {
    let (width, height) = (image.width(), image.height());
    if width == 0 || height == 0 {
        return None;
    }
    let gray = image.to_luma8();
    let sample_width = width.min(192);
    let sample_height = height.min(192);
    let extra_x = width - sample_width;
    let extra_y = height - sample_height;
    let positions = [
        (extra_x / 4, extra_y / 4),
        (extra_x / 2, extra_y / 2),
        (extra_x - extra_x / 4, extra_y - extra_y / 4),
    ];
    let sample_long = sample_width.max(sample_height);
    let detail = if extra_x == 0 && extra_y == 0 {
        estimate_sample(&gray)?
    } else {
        positions
            .into_iter()
            .filter_map(|(x, y)| {
                let sample = image::imageops::crop_imm(&gray, x, y, sample_width, sample_height);
                estimate_sample(&sample.to_image())
            })
            .max()?
    };
    let long = u64::from(width.max(height)) * u64::from(detail) / u64::from(sample_long);
    Some(scaled(width, height, long as u32))
}

fn estimate_sample(gray: &GrayImage) -> Option<u32> {
    let (min, max) = (gray.as_raw().iter().min()?, gray.as_raw().iter().max()?);
    if max - min < 8 {
        return None;
    }

    let long = gray.width().max(gray.height());
    let acceptable_error = f64::from(max - min) * 0.075;
    let mut lower = 0;
    let mut upper = (long / 32).max(1);
    while upper < long && reconstruction_error(gray, upper) > acceptable_error {
        lower = upper;
        upper = (upper + (upper / 6).max(1)).min(long);
    }
    while upper - lower > 1 {
        let middle = lower + (upper - lower) / 2;
        if reconstruction_error(gray, middle) <= acceptable_error {
            upper = middle;
        } else {
            lower = middle;
        }
    }
    Some(upper)
}

fn scaled(width: u32, height: u32, long: u32) -> Resolution {
    let maximum = u64::from(width.max(height));
    let scale = |size| ((u64::from(size) * u64::from(long)).div_ceil(maximum) as u32).max(1);
    Resolution {
        width: scale(width),
        height: scale(height),
    }
}

fn reconstruction_error(gray: &GrayImage, long: u32) -> f64 {
    let (w, h) = gray.dimensions();
    let Resolution { width, height } = scaled(w, h, long);
    let small = image::imageops::resize(gray, width, height, FilterType::Lanczos3);
    let reconstructed = image::imageops::resize(&small, w, h, FilterType::CatmullRom);
    let squared: f64 = gray
        .as_raw()
        .iter()
        .zip(reconstructed.as_raw())
        .map(|(&actual, &expected)| (f64::from(actual) - f64::from(expected)).powi(2))
        .sum();
    (squared / f64::from(w) / f64::from(h)).sqrt()
}
