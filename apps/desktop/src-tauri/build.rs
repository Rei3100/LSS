use serde_json::{Value, json};

fn main() {
    println!("cargo:rerun-if-changed=../../../product.json");
    println!("cargo:rerun-if-env-changed=TAURI_CONFIG");
    let product: Value = serde_json::from_str(include_str!("../../../product.json"))
        .expect("product.json must be valid JSON");
    let name = product["displayName"]
        .as_str()
        .filter(|name| !name.trim().is_empty())
        .expect("product.json requires a displayName");
    let base: Value = serde_json::from_str(include_str!("tauri.conf.json"))
        .expect("tauri.conf.json must be valid JSON");
    let mut overlay: Value = std::env::var("TAURI_CONFIG")
        .map(|value| serde_json::from_str(&value).expect("TAURI_CONFIG must be valid JSON"))
        .unwrap_or_else(|_| json!({}));
    overlay["productName"] = json!(name);
    if overlay["app"]["windows"].is_null() {
        overlay["app"]["windows"] = base["app"]["windows"].clone();
    }
    for window in overlay["app"]["windows"].as_array_mut().expect("windows must be an array") {
        if window["label"] == "main" {
            window["title"] = json!(name);
        }
    }
    let overlay = overlay.to_string();
    // The build helper and generate_context! run in separate processes.
    unsafe { std::env::set_var("TAURI_CONFIG", &overlay) };
    println!("cargo:rustc-env=TAURI_CONFIG={overlay}");
    tauri_build::build();
}
