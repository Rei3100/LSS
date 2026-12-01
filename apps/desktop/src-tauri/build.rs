use serde_json::{Value, json};

fn git(args: &[&str]) -> Option<String> {
    let output = std::process::Command::new("git").args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8(output.stdout).ok()?.trim().to_owned())
}

fn revision() -> String {
    let reference = git(&["symbolic-ref", "-q", "HEAD"]);
    for name in ["HEAD", "packed-refs"]
        .into_iter()
        .chain(reference.as_deref())
    {
        if let Some(path) = git(&["rev-parse", "--git-path", name]) {
            let path = std::path::Path::new(&path);
            if path.exists() {
                println!("cargo:rerun-if-changed={}", path.display());
            } else if let Some(parent) = path.parent().filter(|parent| parent.exists()) {
                println!("cargo:rerun-if-changed={}", parent.display());
            }
        }
    }
    git(&["rev-parse", "--short=7", "HEAD"])
        .filter(|value| {
            (7..=40).contains(&value.len()) && value.bytes().all(|b| b.is_ascii_hexdigit())
        })
        .unwrap_or_else(|| "dev".to_owned())
}

fn main() {
    println!("cargo:rerun-if-changed=../../../product.json");
    println!("cargo:rerun-if-env-changed=TAURI_CONFIG");
    let product: Value = serde_json::from_str(include_str!("../../../product.json"))
        .expect("product.json must be valid JSON");
    let name = product["displayName"]
        .as_str()
        .filter(|name| !name.trim().is_empty())
        .expect("product.json requires a displayName");
    println!("cargo:rustc-env=AN_BUILD_REVISION={}", revision());
    println!("cargo:rustc-env=AN_DISPLAY_NAME={name}");
    let base: Value = serde_json::from_str(include_str!("tauri.conf.json"))
        .expect("tauri.conf.json must be valid JSON");
    let mut overlay: Value = std::env::var("TAURI_CONFIG")
        .map(|value| serde_json::from_str(&value).expect("TAURI_CONFIG must be valid JSON"))
        .unwrap_or_else(|_| json!({}));
    overlay["productName"] = json!(name);
    if overlay["app"]["windows"].is_null() {
        overlay["app"]["windows"] = base["app"]["windows"].clone();
    }
    for window in overlay["app"]["windows"]
        .as_array_mut()
        .expect("windows must be an array")
    {
        if window["label"] == "main" {
            window["title"] = json!(name);
            window["create"] = json!(false);
        }
    }
    let overlay = overlay.to_string();
    // The build helper and generate_context! run in separate processes.
    unsafe { std::env::set_var("TAURI_CONFIG", &overlay) };
    println!("cargo:rustc-env=TAURI_CONFIG={overlay}");
    tauri_build::build();
}
