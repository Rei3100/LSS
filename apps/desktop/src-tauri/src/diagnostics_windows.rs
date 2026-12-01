use std::{
    fs, io, mem::size_of,
    os::windows::{ffi::OsStrExt, fs::{MetadataExt, OpenOptionsExt}},
    path::{Component, Path, Prefix},
    ptr::null_mut, slice,
};
use image::ImageEncoder;
use windows_sys::Win32::Storage::FileSystem::{
    FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT,
    FILE_SHARE_READ, FILE_SHARE_WRITE, GetDriveTypeW,
};

pub fn pin_local_directory(path: &Path) -> io::Result<Vec<fs::File>> {
    let invalid = || io::Error::new(io::ErrorKind::InvalidInput, "Expected a local report directory");
    if !path.is_absolute()
        || !matches!(path.components().next(), Some(Component::Prefix(prefix)) if matches!(prefix.kind(), Prefix::Disk(_)))
        || path.components().any(|part| part == Component::ParentDir)
    {
        return Err(invalid());
    }
    let volume = path.ancestors().find(|part| part.parent().is_none()).ok_or_else(invalid)?;
    let volume: Vec<_> = volume.as_os_str().encode_wide().chain([0]).collect();
    // DRIVE_FIXED and DRIVE_REMOVABLE are local. Reject network shares and mapped drives.
    if !matches!(unsafe { GetDriveTypeW(volume.as_ptr()) }, 2 | 3) {
        return Err(invalid());
    }
    let mut handles = Vec::new();
    for directory in path.ancestors().collect::<Vec<_>>().into_iter().rev() {
        if directory.parent().is_some() {
            match fs::create_dir(directory) {
                Ok(()) => {}
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error),
            }
        }
        let handle = fs::OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
            .open(directory)?;
        let metadata = handle.metadata()?;
        if !metadata.is_dir() || metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return Err(invalid());
        }
        handles.push(handle);
    }
    Ok(handles)
}

use windows_sys::Win32::{
    Foundation::{HWND, RECT, SYSTEMTIME},
    Graphics::Gdi::{
        BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CreateCompatibleDC, CreateDIBSection, DIB_RGB_COLORS,
        DeleteDC, DeleteObject, GdiFlush, SelectObject,
    },
    Storage::Xps::PrintWindow,
    System::SystemInformation::{GetLocalTime, OSVERSIONINFOW},
    UI::WindowsAndMessaging::{GetWindowRect, GetWindowThreadProcessId, IsIconic},
};

#[link(name = "ntdll")]
unsafe extern "system" {
    fn RtlGetVersion(version: *mut OSVERSIONINFOW) -> i32;
}

pub fn metadata() -> (String, String) {
    let mut time = SYSTEMTIME::default();
    let mut version = OSVERSIONINFOW {
        dwOSVersionInfoSize: size_of::<OSVERSIONINFOW>() as u32,
        ..Default::default()
    };
    // Both pointers reference initialized structures with the required sizes.
    let status = unsafe {
        GetLocalTime(&mut time);
        RtlGetVersion(&mut version)
    };
    let timestamp = format!(
        "{:04}{:02}{:02}-{:02}{:02}{:02}",
        time.wYear, time.wMonth, time.wDay, time.wHour, time.wMinute, time.wSecond
    );
    let os = if status == 0 {
        format!(
            "Windows {}.{}.{}",
            version.dwMajorVersion, version.dwMinorVersion, version.dwBuildNumber
        )
    } else {
        format!("Windows (RtlGetVersion failed: {status:#x})")
    };
    (timestamp, os)
}

pub fn capture(handle: usize) -> Result<Vec<u8>, String> {
    let hwnd = handle as HWND;
    // PrintWindow renders this HWND into a private bitmap, without sampling the desktop.
    let (width, height, rgb) = unsafe {
        let mut bounds = RECT::default();
        let mut owner = 0;
        GetWindowThreadProcessId(hwnd, &mut owner);
        if owner != std::process::id()
            || IsIconic(hwnd) != 0
            || GetWindowRect(hwnd, &mut bounds) == 0
        {
            return Err("Window is minimized or unavailable".into());
        }
        let (width, height) = (bounds.right - bounds.left, bounds.bottom - bounds.top);
        if !(1..=8192).contains(&width) || !(1..=8192).contains(&height) {
            return Err("Unsupported window dimensions".into());
        }
        let info = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: width,
                biHeight: -height,
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB,
                ..Default::default()
            },
            ..Default::default()
        };
        let dc = CreateCompatibleDC(null_mut());
        if dc.is_null() {
            return Err("CreateCompatibleDC failed".into());
        }
        let mut pixels = null_mut();
        let bitmap = CreateDIBSection(dc, &info, DIB_RGB_COLORS, &mut pixels, null_mut(), 0);
        if bitmap.is_null() || pixels.is_null() {
            if !bitmap.is_null() {
                DeleteObject(bitmap);
            }
            DeleteDC(dc);
            return Err("CreateDIBSection failed".into());
        }
        let bytes = width as usize * height as usize * 4;
        pixels.cast::<u8>().write_bytes(0, bytes);
        let previous = SelectObject(dc, bitmap);
        let drawn = !previous.is_null() && PrintWindow(hwnd, dc, 2) != 0 && GdiFlush() != 0;
        let rgb = drawn.then(|| {
            slice::from_raw_parts(pixels.cast::<u8>(), bytes)
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|pixel| [pixel[2], pixel[1], pixel[0]])
                .collect::<Vec<_>>()
        });
        if !previous.is_null() {
            SelectObject(dc, previous);
        }
        DeleteDC(dc);
        DeleteObject(bitmap);
        let rgb = rgb
            .filter(|image| image.iter().any(|value| *value != 0))
            .ok_or("PrintWindow failed or returned a black window")?;
        (width as u32, height as u32, rgb)
    };
    let mut png = Vec::new();
    image::codecs::png::PngEncoder::new(&mut png)
        .write_image(&rgb, width, height, image::ExtendedColorType::Rgb8)
        .map_err(|_| "Window image could not be encoded")?;
    Ok(png)
}
