use crate::project::{ComfyInputTarget, Project};
use reqwest::{Client, RequestBuilder, Url, multipart};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::Read;
use std::path::Path;
use std::time::Duration;

const MAX_WORKFLOW_BYTES: u64 = 16 * 1024 * 1024;

struct Endpoint {
    url: Url,
    v2: bool,
    hosted: bool,
    loopback: bool,
}

impl Endpoint {
    fn parse(input: &str) -> Result<Self, String> {
        let mut url = Url::parse(input.trim()).map_err(|_| "Enter a valid ComfyUI API URL")?;
        if !matches!(url.scheme(), "http" | "https")
            || url.host().is_none()
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return Err(
                "Use an HTTP(S) ComfyUI API base URL without credentials, query or fragment".into(),
            );
        }
        let hosted = url.scheme() == "https"
            && url.port().is_none()
            && url
                .domain()
                .is_some_and(|host| host == "cloud.comfy.org" || host.ends_with(".run.comfy.app"));
        let loopback = url.host_str().is_some_and(|host| {
            host == "localhost"
                || host
                    .trim_matches(['[', ']'])
                    .parse::<std::net::IpAddr>()
                    .is_ok_and(|ip| ip.is_loopback())
        });
        let path = url.path().trim_end_matches('/');
        let v2 = hosted || path.ends_with("/api/v2");
        let path = if v2 && !path.ends_with("/api/v2") {
            format!("{}/api/v2/", path.strip_suffix("/api").unwrap_or(path))
        } else {
            format!("{path}/")
        };
        url.set_path(&path);
        Ok(Self {
            url,
            v2,
            hosted,
            loopback,
        })
    }

    fn key(&self) -> Result<Option<String>, String> {
        let key = (self.hosted || self.loopback)
            .then(|| {
                std::env::var("COMFY_API_KEY")
                    .unwrap_or_default()
                    .trim()
                    .to_owned()
            })
            .filter(|key| !key.is_empty());
        if self.hosted && key.is_none() {
            return Err(
                "Set COMFY_API_KEY in Sublayer's environment before using Comfy Cloud".into(),
            );
        }
        Ok(key)
    }
}

fn client() -> Result<Client, String> {
    Client::builder()
        .timeout(Duration::from_secs(45))
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .build()
        .map_err(|e| format!("Could not initialize ComfyUI connection: {e}"))
}

pub fn read_workflow(path: &Path) -> Result<Value, String> {
    if !path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
    {
        return Err("Select a ComfyUI workflow JSON file".into());
    }
    let file =
        std::fs::File::open(path).map_err(|e| format!("Could not open workflow JSON: {e}"))?;
    let mut bytes = Vec::new();
    file.take(MAX_WORKFLOW_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("Could not read workflow JSON: {e}"))?;
    if bytes.len() as u64 > MAX_WORKFLOW_BYTES {
        return Err("ComfyUI workflow JSON exceeds 16 MB".into());
    }
    let document: Value =
        serde_json::from_slice(bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&bytes))
            .map_err(|e| format!("Invalid workflow JSON: {e}"))?;
    let workflow = document
        .get("prompt")
        .or_else(|| document.get("workflow"))
        .unwrap_or(&document);
    if !workflow.as_object().is_some_and(|nodes| {
        !nodes.is_empty()
            && nodes.values().all(|node| {
                node["class_type"]
                    .as_str()
                    .is_some_and(|kind| !kind.trim().is_empty())
                    && node["inputs"].is_object()
            })
    }) {
        return Err("Use ComfyUI's Export (API) JSON. A canvas workflow must be exported in API format before queueing.".into());
    }
    Ok(workflow.clone())
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Job {
    id: String,
    name: String,
    api_url: String,
    status_url: String,
    status: String,
    outputs: Vec<Output>,
    error: Option<String>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct Output {
    name: String,
    mime: Option<String>,
    url: Option<String>,
    temporary: bool,
}

async fn response(
    request: RequestBuilder,
    key: Option<&str>,
    submit: bool,
) -> Result<Value, String> {
    let response = request.send().await.map_err(|_| {
        if submit {
            "Could not confirm submission. Check the ComfyUI queue before submitting again."
        } else {
            "Could not reach the ComfyUI API."
        }
    })?;
    let status = response.status();
    let data = response.json::<Value>().await;
    if !status.is_success() {
        let message = data.as_ref().ok().and_then(|data| {
            data["error"]["message"]
                .as_str()
                .or_else(|| data["error"].as_str())
        });
        let suffix = message
            .map(|message| format!(": {}", safe_message(message, key)))
            .unwrap_or_default();
        let check_queue = if submit && status.is_server_error() {
            " Check the ComfyUI queue before submitting again."
        } else {
            ""
        };
        return Err(format!(
            "ComfyUI returned HTTP {status}{suffix}.{check_queue}"
        ));
    }
    data.map_err(|_| {
        if submit {
            "ComfyUI returned an unreadable job response. Check its queue before submitting again."
                .into()
        } else {
            "ComfyUI returned an unreadable status response.".into()
        }
    })
}

fn safe_message(message: &str, key: Option<&str>) -> String {
    let message = key.map_or_else(
        || message.to_owned(),
        |key| message.replace(key, "[redacted]"),
    );
    message.chars().take(500).collect()
}

pub struct PreparedWorkflow {
    api_url: String,
    endpoint: Endpoint,
    name: String,
    workflow: Value,
    frames: Vec<ReferenceFrame>,
}

fn run_name(label: &str) -> String {
    let label = label
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .collect::<Vec<_>>()
        .join("-")
        .to_ascii_lowercase();
    let label = label[..label.len().min(48)].trim_end_matches('-');
    let id = uuid::Uuid::new_v4().simple().to_string();
    format!(
        "sublayer-{}-{}",
        if label.is_empty() { "comfyui" } else { label },
        &id[..12]
    )
}

fn name_outputs(workflow: &mut Value, name: &str) {
    let Some(nodes) = workflow.as_object_mut() else {
        return;
    };
    for node in nodes.values_mut() {
        let class = node["class_type"].as_str().unwrap_or_default();
        let native_save = matches!(
            class,
            "SaveVideo"
                | "SaveImage"
                | "SaveAnimatedWEBP"
                | "SaveAnimatedPNG"
                | "SaveAudio"
                | "SaveAudioMP3"
                | "SaveAudioOpus"
                | "SaveAudioAdvanced"
                | "VHS_VideoCombine"
        );
        let original = node["inputs"].get("filename_prefix");
        if !(native_save || class.starts_with("Save") && original.is_some())
            || original.is_some_and(|prefix| !prefix.is_string())
        {
            continue;
        }
        let directory = original
            .and_then(Value::as_str)
            .and_then(|prefix| prefix.rsplit_once(['/', '\\']))
            .map(|(dir, _)| format!("{dir}/"))
            .unwrap_or_default();
        node["inputs"]["filename_prefix"] = json!(format!("{directory}{name}"));
    }
}

struct ReferenceFrame {
    target: ComfyInputTarget,
    mime: &'static str,
    bytes: Vec<u8>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WorkflowInputOption {
    #[serde(flatten)]
    target: ComfyInputTarget,
    label: String,
}

#[derive(Serialize)]
pub struct WorkflowInputs {
    first: Vec<WorkflowInputOption>,
    last: Vec<WorkflowInputOption>,
    prompts: Vec<WorkflowInputOption>,
}

pub fn inspect_workflow(path: &Path) -> Result<WorkflowInputs, String> {
    let workflow = read_workflow(path)?;
    Ok(WorkflowInputs {
        first: frame_options(&workflow, true),
        last: frame_options(&workflow, false),
        prompts: prompt_options(&workflow),
    })
}

fn node_title(node: &Value) -> &str {
    let class = node["class_type"].as_str().unwrap_or_default();
    node["_meta"]["title"]
        .as_str()
        .filter(|title| !title.trim().is_empty())
        .unwrap_or(if class == "LoadImage" {
            "Load Image"
        } else {
            class
        })
}

fn prompt_options(workflow: &Value) -> Vec<WorkflowInputOption> {
    let mut targets = std::collections::BTreeSet::new();
    for (id, node) in workflow.as_object().into_iter().flatten() {
        let class = node["class_type"]
            .as_str()
            .unwrap_or_default()
            .to_ascii_lowercase();
        let is_prompt_node = class.contains("textencode")
            || class.contains("prompt")
            || node_title(node)
                .to_ascii_lowercase()
                .split(|c: char| !c.is_ascii_alphanumeric())
                .any(|word| word == "prompt");
        for (input, value) in node["inputs"].as_object().into_iter().flatten() {
            let is_prompt = matches!(
                input.as_str(),
                "prompt"
                    | "positive_prompt"
                    | "negative_prompt"
                    | "positive_text"
                    | "negative_text"
            ) || is_prompt_node
                && matches!(
                    input.as_str(),
                    "text"
                        | "text_g"
                        | "text_l"
                        | "clip_g"
                        | "clip_l"
                        | "t5xxl"
                        | "llama"
                        | "positive"
                        | "negative"
                        | "string"
                        | "value"
                );
            if !is_prompt {
                continue;
            }
            if value.is_string() {
                targets.insert((id.as_str(), input.as_str()));
            } else if let Some([upstream, output]) = value.as_array().map(Vec::as_slice) {
                if let Some(upstream) = upstream.as_str().filter(|_| output.as_u64() == Some(0)) {
                    let source = &workflow[upstream];
                    if matches!(
                        source["class_type"].as_str(),
                        Some("PrimitiveString" | "PrimitiveStringMultiline")
                    ) && source["inputs"]["value"].is_string()
                    {
                        targets.insert((upstream, "value"));
                    }
                }
            }
        }
    }
    targets
        .into_iter()
        .map(|(id, input)| WorkflowInputOption {
            target: ComfyInputTarget {
                node_id: id.into(),
                input: input.into(),
            },
            label: format!("{} (#{id}) · {input}", node_title(&workflow[id])),
        })
        .collect()
}

fn apply_prompt(
    workflow: &mut Value,
    prompt: &str,
    chosen: Option<&ComfyInputTarget>,
) -> Result<(), String> {
    if prompt.trim().is_empty() {
        return Ok(());
    }
    let options = prompt_options(workflow);
    let target = if let Some(chosen) = chosen {
        options
            .iter()
            .find(|option| &option.target == chosen)
            .ok_or(
                "The selected prompt input is missing from this workflow. Choose its input again.",
            )?
    } else {
        match options.as_slice() {
            [target] => target,
            [] => return Err("No editable prompt input was found. Clear the Sublayer prompt to use this workflow as exported.".into()),
            _ => return Err("This workflow has several prompt inputs. Choose a Prompt workflow input in the inspector.".into()),
        }
    };
    workflow[&target.target.node_id]["inputs"][&target.target.input] = json!(prompt);
    Ok(())
}

fn frame_options(workflow: &Value, first: bool) -> Vec<WorkflowInputOption> {
    let names = if first {
        ["first_frame", "start_image", "first_image"]
    } else {
        ["last_frame", "end_image", "last_image"]
    };
    workflow
        .as_object()
        .into_iter()
        .flatten()
        .flat_map(|(id, node)| {
            let class = node["class_type"].as_str().unwrap_or_default();
            let title = node_title(node);
            names.into_iter().chain(["image"]).filter_map(move |input| {
                let supported = if input == "image" {
                    class == "LoadImage"
                } else {
                    (input == names[0] && class == "Magi2ImageToVideoApi")
                        || node["inputs"].get(input).is_some()
                };
                supported.then(|| WorkflowInputOption {
                    target: ComfyInputTarget {
                        node_id: id.clone(),
                        input: input.into(),
                    },
                    label: if input == "image" {
                        format!("{title} (#{id})")
                    } else {
                        format!("{title} (#{id}) · {input}")
                    },
                })
            })
        })
        .collect()
}

fn frame_target(
    workflow: &Value,
    first: bool,
    chosen: Option<&ComfyInputTarget>,
) -> Result<ComfyInputTarget, String> {
    let role = if first { "first" } else { "last" };
    let options = frame_options(workflow, first);
    if let Some(chosen) = chosen {
        return options.into_iter().find(|option| &option.target == chosen).map(|option| option.target)
            .ok_or_else(|| format!("The selected {role}-frame input is missing from this workflow. Choose its input again."));
    }
    let named: Vec<_> = options
        .iter()
        .filter(|option| option.target.input != "image")
        .collect();
    match named.as_slice() {
        [option] => Ok(option.target.clone()),
        [] if first && options.len() == 1 => Ok(options[0].target.clone()),
        _ if options.is_empty() => Err(format!(
            "The workflow does not expose a {role}-frame input. Unlink that frame or use a workflow with Load Image."
        )),
        _ => Err(format!(
            "Choose the {role}-frame workflow input in the ComfyUI inspector."
        )),
    }
}

fn bind_frame(workflow: &mut Value, frame: &ReferenceFrame, image: Value) {
    let target = &frame.target;
    if target.input == "image" {
        workflow[&target.node_id]["inputs"]["image"] = image;
        return;
    }
    let id = (1..)
        .map(|id| id.to_string())
        .find(|id| workflow.get(id).is_none())
        .expect("unused ComfyUI node ID");
    workflow[&id] = json!({"class_type": "LoadImage", "inputs": {"image": image}});
    workflow[&target.node_id]["inputs"][&target.input] = json!([id, 0]);
}

async fn upload_frame(
    client: &Client,
    endpoint: &Endpoint,
    key: Option<&str>,
    frame: &mut ReferenceFrame,
) -> Result<Value, String> {
    let extension = if frame.mime == "image/png" {
        "png"
    } else {
        "jpg"
    };
    let filename = format!("sublayer-{}.{}", uuid::Uuid::new_v4(), extension);
    let part = multipart::Part::bytes(std::mem::take(&mut frame.bytes))
        .file_name(filename.clone())
        .mime_str(frame.mime)
        .map_err(|e| e.to_string())?;
    let (route, form) = if endpoint.v2 {
        (
            "assets",
            multipart::Form::new()
                .text("content_type", frame.mime)
                .text("file_path", filename.clone())
                .part("file", part),
        )
    } else {
        (
            "upload/image",
            multipart::Form::new()
                .text("type", "input")
                .part("image", part),
        )
    };
    let mut request = client
        .post(endpoint.url.join(route).map_err(|e| e.to_string())?)
        .multipart(form);
    if endpoint.v2 {
        if let Some(key) = key {
            request = request.bearer_auth(key);
        }
    }
    let result = response(request, key, false).await.map_err(|e| {
        format!(
            "Could not upload the image for node #{}: {e}",
            frame.target.node_id
        )
    })?;
    if endpoint.v2 {
        let id = result["id"]
            .as_str()
            .filter(|id| !id.is_empty())
            .ok_or("ComfyUI did not return an asset ID")?;
        let path = result["file_path"].as_str().unwrap_or(&filename);
        Ok(json!({"__type": "core/ASSET", "info": {"id": id, "file_path": path}}))
    } else {
        let name = result["name"]
            .as_str()
            .filter(|name| !name.is_empty())
            .ok_or("ComfyUI did not return the uploaded image name")?;
        let subfolder = result["subfolder"].as_str().unwrap_or_default();
        Ok(json!(if subfolder.is_empty() {
            name.to_owned()
        } else {
            format!("{subfolder}/{name}")
        }))
    }
}

pub fn prepare(project: Project, node_id: &str) -> Result<PreparedWorkflow, String> {
    project.validate()?;
    let node = project
        .nodes
        .iter()
        .find(|node| node.id == node_id && node.data.operation == "comfyui")
        .ok_or("Select a ComfyUI node")?;
    let api_url = node
        .data
        .comfy_api_url
        .as_deref()
        .unwrap_or("http://127.0.0.1:8188");
    let endpoint = Endpoint::parse(api_url)?;
    let dependency = project
        .dependencies
        .iter()
        .find(|dep| Some(&dep.id) == node.data.comfy_workflow_dependency_id.as_ref())
        .ok_or("Browse for a ComfyUI workflow JSON first")?;
    let mut workflow = read_workflow(Path::new(&dependency.path))?;
    apply_prompt(
        &mut workflow,
        node.data.comfy_prompt.as_deref().unwrap_or_default(),
        node.data.comfy_prompt_target.as_ref(),
    )?;
    let mut frames = Vec::new();
    for (id, first, chosen) in [
        (
            &node.data.comfy_first_frame_dependency_id,
            true,
            node.data.comfy_first_frame_target.as_ref(),
        ),
        (
            &node.data.comfy_last_frame_dependency_id,
            false,
            node.data.comfy_last_frame_target.as_ref(),
        ),
    ] {
        if let Some(id) = id {
            let target = frame_target(&workflow, first, chosen)?;
            if frames
                .iter()
                .any(|frame: &ReferenceFrame| frame.target == target)
            {
                return Err(
                    "Choose different workflow inputs for the first and last frames".into(),
                );
            }
            let path = &project
                .dependencies
                .iter()
                .find(|entry| &entry.id == id)
                .ok_or("A ComfyUI reference frame is missing from the project registry")?
                .path;
            let (mime, bytes) = crate::magi::read_frame(Path::new(path))?;
            frames.push(ReferenceFrame {
                target,
                mime,
                bytes,
            });
        }
    }
    Ok(PreparedWorkflow {
        api_url: api_url.to_owned(),
        endpoint,
        name: run_name(&node.data.label),
        workflow,
        frames,
    })
}

pub async fn queue(prepared: PreparedWorkflow) -> Result<Job, String> {
    let PreparedWorkflow {
        api_url,
        endpoint,
        name,
        mut workflow,
        mut frames,
    } = prepared;
    let key = endpoint.key()?;
    let client = client()?;
    name_outputs(&mut workflow, &name);
    for frame in &mut frames {
        let image = upload_frame(&client, &endpoint, key.as_deref(), frame).await?;
        bind_frame(&mut workflow, frame, image);
    }
    let (route, graph_field, id_field) = if endpoint.v2 {
        ("jobs", "workflow", "id")
    } else {
        ("prompt", "prompt", "prompt_id")
    };
    let url = endpoint.url.join(route).map_err(|e| e.to_string())?;
    let mut body = json!({ (graph_field): workflow });
    if let Some(key) = &key {
        body["extra_data"] = json!({ "api_key_comfy_org": key });
    }
    let mut request = client.post(url).json(&body);
    if endpoint.v2 {
        request = request.header("Idempotency-Key", uuid::Uuid::new_v4().to_string());
        if let Some(key) = &key {
            request = request.bearer_auth(key);
        }
    }
    let data = response(request, key.as_deref(), true).await?;
    let id = data[id_field]
        .as_str()
        .filter(|id| !id.is_empty())
        .ok_or("ComfyUI did not return a job ID. Check its queue before submitting again.")?;
    let status_url = if endpoint.v2 {
        data["urls"]["self"]
            .as_str()
            .ok_or("ComfyUI queued the job but did not return its status URL.")?
            .to_owned()
    } else {
        let mut url = endpoint.url.clone();
        url.path_segments_mut()
            .map_err(|_| "Invalid ComfyUI URL")?
            .pop_if_empty()
            .extend(["history", id]);
        url.to_string()
    };
    Ok(Job {
        id: id.to_owned(),
        name,
        api_url,
        status_url,
        status: "Queued".into(),
        outputs: vec![],
        error: None,
    })
}

fn preview_mime(name: &str, content_type: Option<&str>) -> Option<String> {
    const SUPPORTED: &[&str] = &[
        "image/png",
        "image/jpeg",
        "image/webp",
        "image/gif",
        "image/avif",
        "video/mp4",
        "video/webm",
        "video/quicktime",
        "audio/mpeg",
        "audio/wav",
        "audio/ogg",
        "audio/flac",
        "audio/mp4",
    ];
    if let Some(mime) = content_type.filter(|mime| SUPPORTED.contains(mime)) {
        return Some(mime.to_owned());
    }
    let extension = name.rsplit_once('.')?.1.to_ascii_lowercase();
    Some(
        match extension.as_str() {
            "png" => "image/png",
            "jpg" | "jpeg" => "image/jpeg",
            "webp" => "image/webp",
            "gif" => "image/gif",
            "avif" => "image/avif",
            "mp4" | "m4v" => "video/mp4",
            "webm" => "video/webm",
            "mov" => "video/quicktime",
            "mp3" => "audio/mpeg",
            "wav" => "audio/wav",
            "ogg" | "opus" => "audio/ogg",
            "flac" => "audio/flac",
            "m4a" => "audio/mp4",
            _ => return None,
        }
        .to_owned(),
    )
}

fn same_origin_url(base: &Url, value: &str) -> Option<Url> {
    let url = base.join(value).ok()?;
    (url.origin() == base.origin() && url.username().is_empty() && url.password().is_none())
        .then_some(url)
}

fn v2_output(endpoint: &Endpoint, file: &Value) -> Option<Output> {
    let name = file["name"].as_str()?.to_owned();
    let mime = preview_mime(&name, file["content_type"].as_str());
    let url = mime
        .as_ref()
        .and_then(|_| {
            if let Some(url) = file["url"].as_str() {
                same_origin_url(&endpoint.url, url)
            } else {
                let id = file["id"].as_str()?;
                let mut url = endpoint.url.clone();
                url.path_segments_mut()
                    .ok()?
                    .pop_if_empty()
                    .extend(["assets", id, "content"]);
                Some(url)
            }
        })
        .map(|url| url.to_string());
    Some(Output {
        name,
        mime,
        url,
        temporary: file["type"].as_str() == Some("temp"),
    })
}

fn native_output(endpoint: &Endpoint, file: &Value) -> Option<Output> {
    let name = file["filename"].as_str()?.to_owned();
    let mime = preview_mime(&name, None);
    let storage = file["type"].as_str().unwrap_or("output");
    let url = mime
        .as_ref()
        .filter(|_| matches!(storage, "output" | "temp"))
        .and_then(|_| {
            let mut url = endpoint.url.join("view").ok()?;
            url.query_pairs_mut()
                .append_pair("filename", &name)
                .append_pair("subfolder", file["subfolder"].as_str().unwrap_or_default())
                .append_pair("type", storage);
            Some(url.to_string())
        });
    Some(Output {
        name,
        mime,
        url,
        temporary: storage == "temp",
    })
}

pub enum MediaPreview {
    Url(String),
    Bytes(Vec<u8>),
}

pub async fn resolve_preview(api_url: &str, url: &str) -> Result<MediaPreview, String> {
    let endpoint = Endpoint::parse(api_url)?;
    let url = same_origin_url(&endpoint.url, url).ok_or("Invalid ComfyUI preview URL")?;
    if !endpoint.v2 {
        return Ok(MediaPreview::Url(url.to_string()));
    }
    let Some(key) = endpoint.key()? else {
        return Ok(MediaPreview::Url(url.to_string()));
    };
    authenticated_preview(&client()?, url, &key).await
}

async fn authenticated_preview(
    client: &Client,
    url: Url,
    key: &str,
) -> Result<MediaPreview, String> {
    // The endpoint can serve content itself or redirect to a signed storage URL.
    // Return that signed URL to the WebView without forwarding the API key.
    let mut response = client
        .get(url.clone())
        .bearer_auth(key)
        .send()
        .await
        .map_err(|_| "Could not open the ComfyUI preview")?;
    if response.status().is_redirection() {
        let signed = response
            .headers()
            .get(reqwest::header::LOCATION)
            .and_then(|value| value.to_str().ok())
            .and_then(|location| url.join(location).ok())
            .filter(|target| {
                target.scheme() == "https"
                    && target.username().is_empty()
                    && target.password().is_none()
            })
            .ok_or("ComfyUI returned an invalid media URL")?;
        return Ok(MediaPreview::Url(signed.to_string()));
    }
    if !response.status().is_success() {
        return Err(format!(
            "ComfyUI preview returned HTTP {}",
            response.status()
        ));
    }
    const MAX_INLINE_BYTES: usize = 128 * 1024 * 1024;
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|_| "The ComfyUI preview was interrupted")?
    {
        if bytes.len() + chunk.len() > MAX_INLINE_BYTES {
            return Err("This authenticated ComfyUI preview exceeds 128 MB".into());
        }
        bytes.extend_from_slice(&chunk);
    }
    if bytes.is_empty() {
        return Err("ComfyUI returned an empty preview".into());
    }
    Ok(MediaPreview::Bytes(bytes))
}

pub async fn status(mut job: Job) -> Result<Job, String> {
    let endpoint = Endpoint::parse(&job.api_url)?;
    let key = endpoint.key()?;
    let status_url = endpoint
        .url
        .join(&job.status_url)
        .map_err(|_| "Invalid ComfyUI job URL")?;
    if status_url.origin() != endpoint.url.origin()
        || !status_url.username().is_empty()
        || status_url.password().is_some()
    {
        return Err("ComfyUI returned a status URL on a different origin".into());
    }
    let mut request = client()?.get(status_url);
    if endpoint.v2 {
        if let Some(key) = &key {
            request = request.bearer_auth(key);
        }
    }
    let data = response(request, key.as_deref(), false).await?;
    if endpoint.v2 {
        job.status = match data["status"].as_str() {
            Some("queued") => "Queued",
            Some("running") => "Running",
            Some("succeeded") => "Completed",
            Some("failed") => "Failed",
            Some("canceling") => "Canceling",
            Some("canceled") => "Canceled",
            _ => return Err("ComfyUI returned an unknown job status".into()),
        }
        .into();
        job.error = data["error"]["message"]
            .as_str()
            .map(|message| safe_message(message, key.as_deref()));
        job.outputs = data["outputs"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|file| v2_output(&endpoint, file))
            .collect();
    } else if let Some(entry) = data.get(&job.id) {
        job.status = match entry["status"]["status_str"].as_str() {
            Some("success") => "Completed",
            Some("error") => "Failed",
            _ => "Queued or running",
        }
        .into();
        job.error = entry["status"]["messages"]
            .as_array()
            .into_iter()
            .flatten()
            .find_map(|message| message[1]["exception_message"].as_str())
            .map(|message| safe_message(message, key.as_deref()));
        job.outputs = entry["outputs"]
            .as_object()
            .into_iter()
            .flat_map(|outputs| outputs.values())
            .filter_map(Value::as_object)
            .flat_map(|output| output.values())
            .filter_map(Value::as_array)
            .flatten()
            .filter_map(|file| native_output(&endpoint, file))
            .collect();
    } else {
        job.status = "Queued or running".into();
    }
    Ok(job)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;

    #[test]
    fn workflow_export_rejects_canvas_json_and_ignores_request_credentials() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("workflow.json");
        std::fs::write(&path, br#"{"nodes":[{"id":1}],"links":[]}"#).unwrap();
        assert!(read_workflow(&path).unwrap_err().contains("Export (API)"));
        let graph =
            json!({"1": {"class_type": "Magi2TextToVideoApi", "inputs": {"prompt": "A test"}}});
        std::fs::write(
            &path,
            json!({"prompt": graph, "extra_data": {"api_key_comfy_org": "ignored"}}).to_string(),
        )
        .unwrap();
        assert_eq!(read_workflow(&path).unwrap(), graph);
    }

    #[test]
    fn prompt_override_detects_literals_and_preserves_workflow_defaults() {
        let mut graph = json!({
            "70:45": {"class_type":"CLIPTextEncode","inputs":{"text":"workflow default","clip":["7",0]}},
            "44": {"class_type":"SaveText","inputs":{"text":"unrelated"}}
        });
        let original = graph.clone();
        let options = prompt_options(&graph);
        assert_eq!(options.len(), 1);
        assert_eq!(options[0].target.node_id, "70:45");
        apply_prompt(&mut graph, " \n", None).unwrap();
        assert_eq!(graph, original);
        apply_prompt(&mut graph, "Wide shot\nOvercast light", None).unwrap();
        assert_eq!(
            graph["70:45"]["inputs"]["text"],
            "Wide shot\nOvercast light"
        );
        assert_eq!(graph["44"], original["44"]);
    }

    #[test]
    fn prompt_override_requires_a_choice_and_keeps_linked_text_wiring() {
        let mut graph = json!({
            "1":{"class_type":"PrimitiveStringMultiline","inputs":{"value":"shared default"}},
            "2":{"class_type":"CLIPTextEncode","inputs":{"text":["1",0]}},
            "3":{"class_type":"CLIPTextEncode","inputs":{"text":"negative default"},"_meta":{"title":"Negative prompt"}},
            "4":{"class_type":"CLIPTextEncode","inputs":{"text":["1",0]}}
        });
        let original = graph.clone();
        let options = prompt_options(&graph);
        assert_eq!(options.len(), 2);
        assert!(options[1].label.contains("Negative prompt"));
        assert!(apply_prompt(&mut graph, "replacement", None).is_err());
        assert_eq!(graph, original);
        apply_prompt(&mut graph, "replacement", Some(&options[0].target)).unwrap();
        assert_eq!(graph["1"]["inputs"]["value"], "replacement");
        assert_eq!(graph["2"], original["2"]);
        assert_eq!(graph["3"], original["3"]);
        graph["1"]["inputs"]["value"] = json!(5);
        assert!(apply_prompt(&mut graph, "bad selection", Some(&options[0].target)).is_err());
    }

    #[test]
    fn native_and_v2_upload_frames_and_report_saved_video() {
        for v2 in [false, true] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let address = listener.local_addr().unwrap();
            let api_url = format!(
                "http://{address}{}",
                if v2 { "/api/v2" } else { "/comfy/api/" }
            );
            let server = std::thread::spawn(move || {
                let replies = if v2 {
                    [
                        (
                            "POST /api/v2/assets ",
                            r#"{"id":"asset-first","file_path":"start.png"}"#,
                        ),
                        (
                            "POST /api/v2/assets ",
                            r#"{"id":"asset-last","file_path":"end.png"}"#,
                        ),
                        (
                            "POST /api/v2/jobs ",
                            r#"{"id":"job-1","urls":{"self":"/api/v2/jobs/job-1"}}"#,
                        ),
                        (
                            "GET /api/v2/jobs/job-1 ",
                            r#"{"status":"succeeded","outputs":[{"name":"clip.mp4","content_type":"video/mp4","url":"/api/v2/assets/video-id/content"}]}"#,
                        ),
                    ]
                } else {
                    [
                        (
                            "POST /comfy/api/upload/image ",
                            r#"{"name":"start.png","subfolder":"inputs"}"#,
                        ),
                        (
                            "POST /comfy/api/upload/image ",
                            r#"{"name":"end.png","subfolder":""}"#,
                        ),
                        ("POST /comfy/api/prompt ", r#"{"prompt_id":"job-1"}"#),
                        (
                            "GET /comfy/api/history/job-1 ",
                            r#"{"job-1":{"status":{"status_str":"success"},"outputs":{"9":{"images":[{"filename":"clip.mp4","subfolder":"shots & tests","type":"output"}]}}}}"#,
                        ),
                    ]
                };
                for (expected, reply) in replies {
                    let (mut stream, _) = listener.accept().unwrap();
                    stream
                        .set_read_timeout(Some(Duration::from_secs(5)))
                        .unwrap();
                    let mut reader = BufReader::new(&stream);
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    assert!(line.starts_with(expected), "{line}");
                    let mut body_length = 0;
                    loop {
                        line.clear();
                        reader.read_line(&mut line).unwrap();
                        if line.trim().is_empty() {
                            break;
                        }
                        if let Some(value) =
                            line.to_ascii_lowercase().strip_prefix("content-length:")
                        {
                            body_length = value.trim().parse().unwrap();
                        }
                    }
                    if expected.starts_with("POST") {
                        let mut body = vec![0; body_length];
                        reader.read_exact(&mut body).unwrap();
                        if expected.contains("assets") || expected.contains("upload/image") {
                            assert!(body.windows(8).any(|bytes| bytes == b"\x89PNG\r\n\x1a\n"));
                            let parts = String::from_utf8_lossy(&body);
                            if v2 {
                                assert!(
                                    parts.find("name=\"content_type\"").unwrap()
                                        < parts.find("name=\"file\"").unwrap()
                                );
                            } else {
                                assert!(parts.contains("name=\"image\""));
                            }
                        } else {
                            let body: Value = serde_json::from_slice(&body).unwrap();
                            let field = if v2 { "workflow" } else { "prompt" };
                            let graph = &body[field];
                            assert_eq!(graph["1"]["inputs"]["first_frame"], json!(["2", 0]));
                            assert_eq!(graph["1"]["inputs"]["prompt"], "A dusk shot");
                            assert_eq!(graph["1"]["inputs"]["last_frame"], json!(["3", 0]));
                            assert_eq!(graph["2"]["class_type"], "LoadImage");
                            let prefix = graph["9"]["inputs"]["filename_prefix"].as_str().unwrap();
                            assert!(prefix.starts_with("shots/sublayer-comfyui-"));
                            if v2 {
                                assert_eq!(
                                    graph["2"]["inputs"]["image"]["info"]["id"],
                                    "asset-first"
                                );
                                assert_eq!(
                                    graph["3"]["inputs"]["image"]["info"]["id"],
                                    "asset-last"
                                );
                            } else {
                                assert_eq!(graph["2"]["inputs"]["image"], "inputs/start.png");
                                assert_eq!(graph["3"]["inputs"]["image"], "end.png");
                            }
                        }
                    }
                    write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                        reply.len()
                    )
                    .unwrap();
                }
            });
            let files = tempfile::tempdir().unwrap();
            let path = files.path().join("magi.json");
            let original = br#"{"1":{"class_type":"Magi2ImageToVideoApi","inputs":{"prompt":"exported prompt"}},"9":{"class_type":"SaveVideo","inputs":{"filename_prefix":"shots/example","video":["1",0]}}}"#;
            std::fs::write(&path, original).unwrap();
            let frame = files.path().join("frame.png");
            std::fs::write(&frame, b"\x89PNG\r\n\x1a\n").unwrap();
            let project = Project::from_value(json!({
                "version": 2,
                "nodes": [{
                    "id": "comfy", "type": "stage", "position": {"x": 0, "y": 0},
                    "data": {"label": "ComfyUI", "operation": "comfyui", "app": "", "axis": "preserve",
                        "scale": 1, "comfyApiUrl": api_url, "comfyWorkflowDependencyId": "workflow",
                        "comfyPrompt": "A dusk shot",
                        "comfyFirstFrameDependencyId": "frame", "comfyLastFrameDependencyId": "frame"}
                }],
                "edges": [],
                "dependencies": [{"id": "workflow", "kind": "asset", "path": path},
                    {"id": "frame", "kind": "asset", "path": frame}]
            }))
            .unwrap();
            let prepared = prepare(project, "comfy").unwrap();
            let job = tauri::async_runtime::block_on(async {
                let job = queue(prepared).await.unwrap();
                assert_eq!(job.id, "job-1");
                status(job).await.unwrap()
            });
            server.join().unwrap();
            assert_eq!(job.status, "Completed");
            assert!(job.name.starts_with("sublayer-comfyui-"));
            assert_eq!(job.outputs.len(), 1);
            let output = &job.outputs[0];
            assert_eq!(output.name, "clip.mp4");
            assert_eq!(output.mime.as_deref(), Some("video/mp4"));
            let preview = Url::parse(output.url.as_ref().unwrap()).unwrap();
            if v2 {
                assert_eq!(preview.path(), "/api/v2/assets/video-id/content");
            } else {
                assert_eq!(preview.path(), "/comfy/api/view");
                assert!(
                    preview
                        .query_pairs()
                        .any(|(name, value)| name == "subfolder" && value == "shots & tests")
                );
            }
            assert_eq!(std::fs::read(path).unwrap(), original);
        }
    }

    #[test]
    fn authenticated_preview_handles_signed_urls_and_proxied_media() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = Url::parse(&format!(
            "http://{}/api/v2/",
            listener.local_addr().unwrap()
        ))
        .unwrap();
        let server = std::thread::spawn(move || {
            for response in [
                "HTTP/1.1 302 Found\r\nLocation: https://storage.example.com/clip.mp4?signature=abc\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                "HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nvideo",
            ] {
                let (mut stream, _) = listener.accept().unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut auth = false;
                for line in BufReader::new(&stream).lines() {
                    let line = line.unwrap();
                    if line.is_empty() {
                        break;
                    }
                    auth |= line.eq_ignore_ascii_case("authorization: bearer test-only");
                }
                assert!(auth);
                stream.write_all(response.as_bytes()).unwrap();
            }
        });
        tauri::async_runtime::block_on(async {
            let client = client().unwrap();
            let url = base.join("assets/a/content").unwrap();
            let first = authenticated_preview(&client, url.clone(), "test-only")
                .await
                .unwrap();
            assert!(
                matches!(first, MediaPreview::Url(url) if url == "https://storage.example.com/clip.mp4?signature=abc")
            );
            let second = authenticated_preview(&client, url, "test-only")
                .await
                .unwrap();
            assert!(matches!(second, MediaPreview::Bytes(bytes) if bytes == b"video"));
        });
        server.join().unwrap();
    }

    #[test]
    fn comfy_capture_rejects_missing_and_ambiguous_bindings() {
        let absent = json!({"1":{"class_type":"EmptyLatentImage","inputs":{}}});
        assert!(
            frame_target(&absent, true, None)
                .unwrap_err()
                .contains("does not expose")
        );
        let ambiguous = json!({
            "1":{"class_type":"ImageToVideo","inputs":{"first_frame":["3",0]}},
            "2":{"class_type":"ImageToVideo","inputs":{"start_image":["4",0]}}
        });
        assert!(
            frame_target(&ambiguous, true, None)
                .unwrap_err()
                .contains("Choose the first-frame workflow input")
        );
    }

    #[test]
    fn image_workflows_bind_the_selected_load_image_and_keep_existing_wiring() {
        let mut graph = json!({
            "1":{"class_type":"LoadImage","inputs":{"image":"pose.png"},"_meta":{"title":"Pose reference"}},
            "2":{"class_type":"LoadImage","inputs":{"image":"old.png"}},
            "3":{"class_type":"VAEEncode","inputs":{"pixels":["2",0]}},
            "4":{"class_type":"SaveImage","inputs":{"images":["9",0]}}
        });
        assert!(frame_target(&graph, true, None).is_err());
        assert_eq!(frame_options(&graph, true)[0].label, "Pose reference (#1)");
        let target = ComfyInputTarget {
            node_id: "2".into(),
            input: "image".into(),
        };
        let selected = frame_target(&graph, true, Some(&target)).unwrap();
        let frame = ReferenceFrame {
            target: selected,
            mime: "image/png",
            bytes: vec![],
        };
        bind_frame(&mut graph, &frame, json!("capture.png"));
        name_outputs(&mut graph, "sublayer-image");
        assert_eq!(graph["1"]["inputs"]["image"], "pose.png");
        assert_eq!(graph["2"]["inputs"]["image"], "capture.png");
        assert_eq!(graph["3"]["inputs"]["pixels"], json!(["2", 0]));
        assert_eq!(graph["4"]["inputs"]["filename_prefix"], "sublayer-image");
        graph.as_object_mut().unwrap().remove("2");
        assert!(
            frame_target(&graph, true, Some(&target))
                .unwrap_err()
                .contains("missing")
        );
        assert_eq!(frame_target(&graph, true, None).unwrap().node_id, "1");
    }
}
