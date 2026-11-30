use serde::Serialize;
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Serialize)]
struct InstalledMotionPlugin {
    manifest: Value,
    enabled: bool,
}

fn root() -> PathBuf {
    crate::runtime_setup::runtimes_root().with_file_name("motion-plugins")
}

fn identifier(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 80
        && value.as_bytes()[0].is_ascii_alphanumeric()
        && value
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_.-".contains(&c))
        && !value.ends_with('.')
}

fn plugin_path(id: &str, version: &str) -> Result<PathBuf, String> {
    if !identifier(id) || !identifier(version) || id.to_ascii_lowercase().starts_with("sublayer.") {
        return Err("Invalid plugin ID or version. The sublayer namespace is reserved.".into());
    }
    Ok(root().join(id).join(version))
}

fn validate_manifest(value: &Value) -> Result<(&str, &str, &str), String> {
    let id = value["id"].as_str().ok_or("Missing motion plugin ID")?;
    let version = value["version"]
        .as_str()
        .ok_or("Missing motion plugin version")?;
    plugin_path(id, version)?;
    if value["apiVersion"].as_u64() != Some(1) {
        return Err("This app supports motion plugin API version 1".into());
    }
    if !value["label"]
        .as_str()
        .is_some_and(|s| !s.trim().is_empty())
    {
        return Err("Missing motion plugin label".into());
    }
    let script = value["entryPoint"]
        .as_str()
        .ok_or("Missing motion plugin entry point")?;
    if script.contains(['/', '\\', ':']) || !script.ends_with(".py") || !identifier(script) {
        return Err("The entry point must be a Python file in the plugin folder".into());
    }
    let kinds = value["targetKinds"]
        .as_array()
        .ok_or("Missing target kinds")?;
    if kinds.is_empty()
        || kinds
            .iter()
            .any(|k| !matches!(k.as_str(), Some("prim" | "point")))
    {
        return Err("Target kinds must contain prim or point".into());
    }
    let fields = value["parameters"]
        .as_array()
        .ok_or("Missing parameter list")?;
    let mut keys = std::collections::HashSet::new();
    for field in fields {
        let key = field["id"].as_str().ok_or("Missing parameter ID")?;
        if !identifier(key) || !keys.insert(key) || !field["label"].is_string() {
            return Err("Parameter IDs must be unique and each field needs a label".into());
        }
        let vector = |v: &Value| {
            v.as_array()
                .is_some_and(|values| values.len() == 3 && values.iter().all(Value::is_number))
        };
        let default = &field["default"];
        let valid = match field["type"].as_str() {
            Some("number") => default.as_f64().is_some_and(|n| {
                field["min"].as_f64().is_none_or(|min| min <= n)
                    && field["max"].as_f64().is_none_or(|max| n <= max)
            }),
            Some("vector") => vector(default),
            Some("points") => default
                .as_array()
                .is_some_and(|list| list.iter().all(vector)),
            Some("boolean") => default.is_boolean(),
            Some("prim") => default.is_string(),
            Some("choice") => field["choices"].as_array().is_some_and(|choices| {
                choices.iter().all(Value::is_string) && choices.contains(default)
            }),
            _ => false,
        };
        if !valid {
            return Err(format!("Invalid parameter type or default for {key}"));
        }
    }
    Ok((id, version, script))
}

#[tauri::command]
pub fn install_motion_plugin(folder: &str) -> Result<(), String> {
    let source = Path::new(folder);
    let manifest = fs::read(source.join("motion.json")).map_err(|e| e.to_string())?;
    let value: Value = serde_json::from_slice(&manifest).map_err(|e| e.to_string())?;
    let (id, version, entry) = validate_manifest(&value)?;
    let destination = plugin_path(id, version)?;
    let parent = destination
        .parent()
        .ok_or("Invalid motion plugin directory")?;
    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    if destination.exists() {
        return Err(format!(
            "{id} {version} is already installed. Use a new version to install a change."
        ));
    }
    let staging = tempfile::tempdir_in(parent).map_err(|e| e.to_string())?;
    fs::copy(source.join(entry), staging.path().join("algorithm.py")).map_err(|e| e.to_string())?;
    fs::write(staging.path().join("motion.json"), manifest).map_err(|e| e.to_string())?;
    fs::rename(staging.path(), destination).map_err(|e| e.to_string())?;
    Ok(())
}

#[tauri::command]
pub fn set_motion_plugin_enabled(id: &str, version: &str, enabled: bool) -> Result<(), String> {
    let directory = plugin_path(id, version)?;
    if !directory.join("motion.json").is_file() || !directory.join("algorithm.py").is_file() {
        return Err(format!("{id} {version} is missing"));
    }
    let marker = directory.join("enabled");
    if enabled {
        fs::write(marker, b"").map_err(|e| e.to_string())
    } else if marker.is_file() {
        fs::remove_file(marker).map_err(|e| e.to_string())
    } else {
        Ok(())
    }
}

#[tauri::command]
pub fn list_motion_plugins() -> Result<Value, String> {
    let mut entries = Vec::new();
    let directory = root();
    if directory.is_dir() {
        for plugin in fs::read_dir(directory)
            .map_err(|e| e.to_string())?
            .flatten()
        {
            if !plugin.path().is_dir() {
                continue;
            }
            for version in fs::read_dir(plugin.path())
                .map_err(|e| e.to_string())?
                .flatten()
            {
                let folder = version.path();
                if let Ok(bytes) = fs::read(folder.join("motion.json")) {
                    if let Ok(manifest) = serde_json::from_slice::<Value>(&bytes) {
                        if validate_manifest(&manifest).is_ok_and(|(id, ver, _)| {
                            plugin_path(id, ver).is_ok_and(|expected| expected == folder)
                                && folder.join("algorithm.py").is_file()
                        }) {
                            entries.push(InstalledMotionPlugin {
                                manifest,
                                enabled: folder.join("enabled").is_file(),
                            });
                        }
                    }
                }
            }
        }
    }
    entries.sort_by_key(|entry| format!("{}:{}", entry.manifest["id"], entry.manifest["version"]));
    serde_json::to_value(entries).map_err(|e| e.to_string())
}
