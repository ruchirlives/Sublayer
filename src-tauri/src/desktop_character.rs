use crate::{application, desktop_bridge, project, usd};
use serde::Deserialize;
use serde_json::{Value, json};
use uuid::Uuid;

#[derive(Deserialize)]
#[serde(
    tag = "op",
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    deny_unknown_fields
)]
enum RuleEdit {
    Upsert {
        collection: String,
        id: String,
        values: Value,
        asset_path: Option<String>,
    },
    Remove {
        collection: String,
        id: String,
    },
}

fn merge(target: &mut Value, patch: &Value) -> Result<(), String> {
    let target = target
        .as_object_mut()
        .ok_or("Expected a Character settings object")?;
    target.extend(
        patch
            .as_object()
            .ok_or("Expected an object of fields to update")?
            .clone(),
    );
    Ok(())
}

fn apply_rules(
    settings: &mut Value,
    deps: &mut Vec<Value>,
    edits: Vec<RuleEdit>,
) -> Result<(), String> {
    let defaults = json!(project::CharacterSettings::default());
    for edit in edits {
        let (collection, id) = match &edit {
            RuleEdit::Upsert { collection, id, .. } | RuleEdit::Remove { collection, id } => {
                (collection, id)
            }
        };
        if id.trim().is_empty() || !defaults[collection].is_array() {
            return Err("Use a Character rule collection and a nonempty rule ID".into());
        }
        let rows = settings[collection]
            .as_array_mut()
            .ok_or("Character rules must be an array")?;
        let index = rows.iter().position(|row| row["id"] == *id);
        match edit {
            RuleEdit::Remove { .. } => {
                if let Some(index) = index {
                    rows.remove(index);
                }
            }
            RuleEdit::Upsert {
                collection,
                id,
                values,
                asset_path,
            } => {
                let mut row = index.map(|index| rows[index].clone()).unwrap_or_else(|| {
                    if collection == "skinnedClothing" {
                        json!({"primPath": ""})
                    } else {
                        json!({})
                    }
                });
                if values.get("id").is_some() {
                    return Err("Set the rule ID on the edit, outside values".into());
                }
                merge(&mut row, &values)?;
                row["id"] = json!(id);
                if let Some(path) = asset_path {
                    if collection != "clothCaches" && collection != "headGrooms" {
                        return Err("Only cloth cache and head groom rules accept assetPath".into());
                    }
                    let file = std::path::Path::new(&path);
                    if !file.is_absolute() || !file.is_file() {
                        return Err("assetPath must be an absolute path to an existing file".into());
                    }
                    let key = project::file_key(&path);
                    let dep = deps.iter().find(|dep| {
                        dep["path"]
                            .as_str()
                            .is_some_and(|path| project::file_key(path) == key)
                    });
                    row["dependencyId"] = if let Some(dep) = dep {
                        dep["id"].clone()
                    } else {
                        let dep_id = Uuid::new_v4().to_string();
                        deps.push(json!({"id": dep_id, "path": path, "kind": "usd"}));
                        json!(dep_id)
                    };
                    if collection == "headGrooms" {
                        row["sourceMode"] = json!("file");
                    }
                }
                if let Some(index) = index {
                    rows[index] = row;
                } else {
                    rows.push(row);
                }
            }
        }
    }
    Ok(())
}

fn update_inputs(project: &mut Value, id: &str, inputs: Vec<String>) -> Result<(), String> {
    let nodes = project["nodes"].as_array().ok_or("Invalid project nodes")?;
    let mut seen = std::collections::HashSet::new();
    for input in &inputs {
        if input == id
            || !seen.insert(input)
            || !nodes.iter().any(|node| {
                node["id"] == *input
                    && node["data"]["operation"]
                        .as_str()
                        .is_some_and(|op| !project::is_media_node(op))
            })
        {
            return Err(format!(
                "Invalid or duplicate Character input node: {input}"
            ));
        }
    }
    let edges = project["edges"]
        .as_array_mut()
        .ok_or("Invalid project edges")?;
    let mut incoming = std::collections::HashMap::new();
    edges.retain(|edge| {
        if edge["target"] != id {
            return true;
        }
        if let Some(source) = edge["source"].as_str() {
            incoming.insert(source.to_owned(), edge.clone());
        }
        false
    });
    for input in inputs {
        edges.push(incoming.remove(&input).unwrap_or_else(
            || json!({"id": Uuid::new_v4().to_string(), "source": input, "target": id}),
        ));
    }
    Ok(())
}

pub fn call(tool: &str, args: &Value, service: &usd::UsdService) -> Result<Value, String> {
    const CONFLICT: &str =
        "The live project changed during the edit. Read its current state and retry.";
    for _ in 0..2 {
        match call_once(tool, args, service) {
            Err(error) if error == CONFLICT => continue,
            result => return result,
        }
    }
    call_once(tool, args, service)
}

fn call_once(tool: &str, args: &Value, service: &usd::UsdService) -> Result<Value, String> {
    let session = super::string(args, "projectSessionId")?;
    let response =
        desktop_bridge::send_command("get_project_snapshot", json!({"projectSessionId": session}))?;
    let snapshot = super::string(&response, "snapshot")?;
    let mut raw: Value = serde_json::from_str(snapshot).map_err(|e| e.to_string())?;
    let creating = tool == "desktop_add_character";
    let id = if creating {
        Uuid::new_v4().to_string()
    } else {
        super::string(args, "nodeId")?.into()
    };
    let mut settings = json!(project::CharacterSettings::default());
    let nodes = raw["nodes"].as_array_mut().ok_or("Invalid project nodes")?;
    let node = if creating {
        let y = nodes
            .iter()
            .filter_map(|node| node["position"]["y"].as_f64())
            .fold(0.0, f64::max)
            + 250.0;
        nodes.push(json!({
            "id": id, "type": "stage", "position": {"x": 510, "y": y},
            "data": {"operation": "character", "label": "Character", "app": "", "axis": "preserve", "scale": 1.0}
        }));
        nodes.last_mut().unwrap()
    } else {
        nodes
            .iter_mut()
            .find(|node| node["id"] == id && node["data"]["operation"] == "character")
            .ok_or("Character node not found in the live project")?
    };
    if let Some(config) = node["data"]
        .get("character")
        .filter(|value| !value.is_null())
    {
        merge(&mut settings, config)?;
    }
    if tool == "desktop_character_state" {
        let inputs: Vec<&Value> = raw["edges"]
            .as_array()
            .ok_or("Invalid project edges")?
            .iter()
            .filter(|edge| edge["target"] == id)
            .map(|edge| &edge["source"])
            .collect();
        return Ok(
            json!({"nodeId": id, "settings": settings, "inputNodeIds": inputs, "dependencies": raw["dependencies"]}),
        );
    }
    if tool == "desktop_character_inputs" || tool == "desktop_export_character_body" {
        let mut graph =
            application::evaluation_graph(&project::Project::from_value(raw)?, &id, false)?;
        if tool == "desktop_export_character_body" {
            let destination = super::string(args, "destination")?;
            let path = std::path::Path::new(destination);
            if !path.is_absolute() || path.try_exists().map_err(|e| e.to_string())? {
                return Err("Choose a new absolute destination for the body USD".into());
            }
            return service.request(json!({"operation":"export_character_body","graph":graph,
                "outputPath": destination}));
        }
        if args.get("scope").and_then(Value::as_str) == Some("output") {
            graph["_includeAllCharacterInputs"] = json!(false);
        } else {
            let nodes = graph["nodes"]
                .as_array_mut()
                .ok_or("Invalid Character evaluation graph")?;
            let target = nodes
                .iter_mut()
                .find(|node| node["id"] == id)
                .ok_or("Missing Character target")?;
            target["_inspectCharacterInputs"] = json!(true);
        }
        return service.request(json!({"operation":"inspect_stage_skeletons","graph":graph}));
    }
    if let Some(name) = args.get("name") {
        let name = name
            .as_str()
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .ok_or("Enter a Character name")?;
        node["data"]["label"] = json!(name);
    }
    if let Some(patch) = args.get("settings") {
        merge(&mut settings, patch)?;
    }
    let edits = serde_json::from_value(args.get("rules").cloned().unwrap_or(json!([])))
        .map_err(|e| e.to_string())?;
    let deps = raw["dependencies"]
        .as_array_mut()
        .ok_or("Invalid project dependencies")?;
    apply_rules(&mut settings, deps, edits)?;
    let normalized: project::CharacterSettings =
        serde_json::from_value(settings).map_err(|e| e.to_string())?;
    let settings = json!(normalized);
    let updated = raw["nodes"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|node| node["id"] == id)
        .unwrap();
    updated["data"]["character"] = settings.clone();
    if let Some(inputs) = args.get("inputNodeIds") {
        update_inputs(
            &mut raw,
            &id,
            serde_json::from_value(inputs.clone()).map_err(|e| e.to_string())?,
        )?;
    }
    project::Project::from_value(raw.clone())?;
    desktop_bridge::send_command(
        "apply_project",
        json!({
            "project": raw, "projectSessionId": session, "expectedSnapshot": snapshot,
            "selectNodeId": id, "label": if creating { "Add Character" } else { "Edit Character" },
        }),
    )?;
    Ok(json!({"nodeId": id, "settings": settings}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attachment_edits_preserve_other_rows_and_fields() {
        let mut settings = json!(project::CharacterSettings::default());
        settings["jointAttachments"] = json!([
            {"id":"left","targetQuery":"/Scene/Sword","jointName":"hand_l"},
            {"id":"right","targetQuery":"/Scene/Shield","jointName":"hand_r"}
        ]);
        let edits = serde_json::from_value(json!([
            {"op":"upsert","collection":"jointAttachments","id":"left","values":{"mirror":true}},
            {"op":"remove","collection":"jointAttachments","id":"right"},
            {"op":"upsert","collection":"jointAttachments","id":"hat","values":{"targetQuery":"/Scene/Hat","jointName":"head"}}
        ])).unwrap();
        apply_rules(&mut settings, &mut vec![], edits).unwrap();
        let config: project::CharacterSettings = serde_json::from_value(settings).unwrap();
        assert_eq!(config.joint_attachments.len(), 2);
        assert_eq!(config.joint_attachments[0].target_query, "/Scene/Sword");
        assert!(config.joint_attachments[0].mirror);
        assert_eq!(config.joint_attachments[1].id, "hat");
    }
}
