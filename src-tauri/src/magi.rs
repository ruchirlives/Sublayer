use crate::project::Project;
use base64::{Engine, engine::general_purpose::STANDARD};
use reqwest::{Client, Url};
use serde::Serialize;
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::path::Path;
use std::time::Duration;

const TASKS_URL: &str = "https://api.sand.ai/compatible/ark/api/v3/contents/generations/tasks";
const MAX_IMAGE_BYTES: u64 = 30_000_000 - 1;
const MAX_VIDEO_BYTES: u64 = 512 * 1024 * 1024;

pub fn save_frame_capture(destination: &Path, capture: &str) -> Result<(), String> {
    if !destination
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
    {
        return Err("Choose a PNG destination for the camera frame".into());
    }
    let encoded = capture
        .strip_prefix("data:image/png;base64,")
        .ok_or("Expected a PNG camera frame")?;
    if encoded.len() as u64 > MAX_IMAGE_BYTES.div_ceil(3) * 4 {
        return Err("The captured frame exceeds the 30 MB reference image limit".into());
    }
    let bytes = STANDARD
        .decode(encoded)
        .map_err(|_| "The captured PNG could not be decoded")?;
    if bytes.len() as u64 > MAX_IMAGE_BYTES || !bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Err("Expected a PNG camera frame smaller than 30 MB".into());
    }
    let folder = destination
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .ok_or("Choose a folder for the camera frame")?;
    let mut temporary = tempfile::NamedTempFile::new_in(folder)
        .map_err(|e| format!("Could not open capture destination: {e}"))?;
    temporary
        .write_all(&bytes)
        .map_err(|e| format!("Could not write camera frame: {e}"))?;
    temporary
        .as_file()
        .sync_all()
        .map_err(|e| format!("Could not flush camera frame: {e}"))?;
    temporary
        .persist(destination)
        .map_err(|e| format!("Could not save camera frame: {e}"))?;
    Ok(())
}

pub fn read_frame(path: &Path) -> Result<(&'static str, Vec<u8>), String> {
    let file =
        std::fs::File::open(path).map_err(|e| format!("Could not open reference frame: {e}"))?;
    let mut bytes = Vec::new();
    file.take(MAX_IMAGE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("Could not read reference frame: {e}"))?;
    if bytes.len() as u64 > MAX_IMAGE_BYTES {
        return Err("Each reference frame must be smaller than 30 MB".into());
    }
    let mime = match bytes.as_slice() {
        [0x89, b'P', b'N', b'G', 13, 10, 26, 10, ..] => "image/png",
        [0xff, 0xd8, 0xff, ..] => "image/jpeg",
        _ => return Err("Choose a PNG or JPEG reference frame".into()),
    };
    Ok((mime, bytes))
}

pub fn prepare(project: Project, node_id: &str) -> Result<Value, String> {
    project.validate()?;
    let node = project
        .nodes
        .iter()
        .find(|node| node.id == node_id && node.data.operation == "magi2")
        .ok_or("Select a MAGI-2 node")?;
    let settings = node.data.magi_settings.clone().unwrap_or_default();
    let first = node.data.magi_first_frame_dependency_id.as_deref();
    let last = node.data.magi_last_frame_dependency_id.as_deref();
    if first.is_none() && last.is_some() {
        return Err("Choose a first frame before adding a last frame".into());
    }
    let prompt = settings.prompt.trim();
    if prompt.is_empty() && first.is_none() {
        return Err("Enter a prompt or choose a first frame".into());
    }
    let mut content = Vec::new();
    if !prompt.is_empty() {
        content.push(json!({"type": "text", "text": prompt}));
    }
    for (id, role) in [(first, "first_frame"), (last, "last_frame")] {
        if let Some(id) = id {
            let dependency = project
                .dependencies
                .iter()
                .find(|entry| entry.id == id)
                .ok_or("A reference frame is missing from the project registry")?;
            let (mime, bytes) = read_frame(Path::new(&dependency.path))?;
            let image_url = format!("data:{mime};base64,{}", STANDARD.encode(bytes));
            content
                .push(json!({"type": "image_url", "role": role, "image_url": {"url": image_url}}));
        }
    }
    Ok(json!({
        "model": "magi-2", "content": content, "duration": settings.duration,
        "ratio": settings.ratio, "resolution": "1080p", "generate_audio": settings.generate_audio
    }))
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Job {
    id: String,
    status: String,
    video_url: Option<String>,
    error: Option<String>,
}

pub struct SandApi {
    client: Client,
    tasks: Url,
    key: String,
}

impl SandApi {
    pub fn from_environment() -> Result<Self, String> {
        let key = std::env::var("SAND_API_KEY").unwrap_or_default();
        let key = key.trim();
        if key.is_empty() {
            return Err("Set SAND_API_KEY in Sublayer's launch environment".into());
        }
        Self::new(
            Url::parse(TASKS_URL).expect("valid Sand AI API URL"),
            key.to_owned(),
        )
    }

    fn new(tasks: Url, key: String) -> Result<Self, String> {
        let client = Client::builder()
            .timeout(Duration::from_secs(90))
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .build()
            .map_err(|_| "Could not initialize Sand.ai API connection")?;
        Ok(Self { client, tasks, key })
    }

    fn safe_message(&self, message: &str) -> String {
        message
            .replace(&self.key, "[redacted]")
            .chars()
            .take(500)
            .collect()
    }

    async fn request(
        &self,
        request: reqwest::RequestBuilder,
        submit: bool,
    ) -> Result<Value, String> {
        let uncertain = "Submission could not be confirmed. Check Sand.ai before generating again to avoid a duplicate charge.";
        let response = request.bearer_auth(&self.key).send().await.map_err(|_| {
            if submit {
                uncertain
            } else {
                "Could not reach the Sand.ai API"
            }
        })?;
        let status = response.status();
        let json = response.json::<Value>().await;
        if !status.is_success() {
            let detail = json
                .as_ref()
                .ok()
                .and_then(|value| value["error"]["message"].as_str())
                .map(|message| format!(" — {}", self.safe_message(message)))
                .unwrap_or_default();
            let follow_up = if submit && status.is_server_error() {
                format!(" {uncertain}")
            } else {
                String::new()
            };
            return Err(format!(
                "Sand.ai returned HTTP {status}{detail}.{follow_up}"
            ));
        }
        json.map_err(|_| {
            if submit {
                uncertain.into()
            } else {
                "Sand.ai returned an unreadable task response".into()
            }
        })
    }

    pub async fn generate(&self, request: Value) -> Result<Job, String> {
        let body = serde_json::to_vec(&request).map_err(|_| "Could not encode MAGI-2 inputs")?;
        if body.len() > 64_000_000 {
            return Err("The combined reference frames exceed Sand.ai's request limit. Choose smaller images.".into());
        }
        let request = self
            .client
            .post(self.tasks.clone())
            .header("Content-Type", "application/json")
            .body(body);
        let value = self.request(request, true).await?;
        let id = value["id"]
            .as_str()
            .filter(|id| !id.trim().is_empty())
            .ok_or("Sand.ai did not return a task ID. Check Sand.ai before generating again.")?;
        Ok(Job {
            id: id.into(),
            status: "queued".into(),
            video_url: None,
            error: None,
        })
    }

    pub async fn status(&self, id: &str) -> Result<Job, String> {
        let id = id.trim();
        if id.is_empty()
            || id.len() > 128
            || !id
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
        {
            return Err("Enter a valid Sand.ai task ID".into());
        }
        let mut url = self.tasks.clone();
        url.path_segments_mut()
            .map_err(|_| "Invalid Sand.ai task URL")?
            .push(id);
        let value = self.request(self.client.get(url), false).await?;
        let status = value["status"]
            .as_str()
            .ok_or("Sand.ai did not report a task status")?;
        let video_url = if status == "succeeded" {
            let raw = value["content"]["video_url"]
                .as_str()
                .ok_or("Sand.ai completed the task without a video URL")?;
            let url = Url::parse(raw).map_err(|_| "Sand.ai returned an invalid video URL")?;
            if url.scheme() != "https"
                || url.host().is_none()
                || !url.username().is_empty()
                || url.password().is_some()
            {
                return Err("Sand.ai returned an unsupported video URL".into());
            }
            Some(url.to_string())
        } else {
            None
        };
        Ok(Job {
            id: id.into(),
            status: status.into(),
            video_url,
            error: value["error"]["message"]
                .as_str()
                .map(|message| self.safe_message(message)),
        })
    }

    pub async fn download(&self, id: &str, destination: &Path) -> Result<(), String> {
        if !destination
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("mp4"))
        {
            return Err("Choose an MP4 destination".into());
        }
        let folder = destination
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .ok_or("Choose a folder for the video")?;
        if destination.exists() {
            return Err("Choose a new filename for the video".into());
        }
        let url = self
            .status(id)
            .await?
            .video_url
            .ok_or("The video is not ready to download")?;
        let client = Client::builder()
            .timeout(Duration::from_secs(180))
            .https_only(true)
            .build()
            .map_err(|_| "Could not initialize the video download")?;
        // The result URL already authorizes the download.
        let mut response = client
            .get(url)
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(|_| "Could not download the video from Sand.ai")?;
        let mut file = tempfile::NamedTempFile::new_in(folder)
            .map_err(|e| format!("Could not open video destination: {e}"))?;
        let mut written = 0;
        while let Some(bytes) = response
            .chunk()
            .await
            .map_err(|_| "The video download was interrupted")?
        {
            written += bytes.len() as u64;
            if written > MAX_VIDEO_BYTES {
                return Err("The video exceeds the 512 MB download limit".into());
            }
            file.write_all(&bytes)
                .map_err(|e| format!("Could not write video: {e}"))?;
        }
        if written == 0 {
            return Err("Sand.ai returned an empty video".into());
        }
        file.as_file()
            .sync_all()
            .map_err(|e| format!("Could not flush video: {e}"))?;
        file.persist_noclobber(destination)
            .map_err(|e| format!("Could not save video: {e}"))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;

    #[test]
    fn camera_capture_replaces_existing_png_after_validating_the_capture() {
        let directory = tempfile::tempdir().unwrap();
        let destination = directory.path().join("frame.png");
        let png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/x9sAAAAASUVORK5CYII=";
        std::fs::write(&destination, b"previous contents").unwrap();
        save_frame_capture(&destination, png).unwrap();
        let (mime, bytes) = read_frame(&destination).unwrap();
        assert_eq!(mime, "image/png");
        assert_ne!(bytes, b"previous contents");
        assert!(save_frame_capture(&destination, "data:image/png;base64,SGVsbG8=").is_err());
        assert_eq!(std::fs::read(&destination).unwrap(), bytes);
        let invalid = directory.path().join("invalid.png");
        assert!(save_frame_capture(&invalid, "data:image/png;base64,SGVsbG8=").is_err());
        assert!(!invalid.exists());
    }

    fn project(frame: Option<&Path>, prompt: &str) -> Project {
        Project::from_value(json!({
            "version": 2, "edges": [],
            "nodes": [{
                "id":"magi", "type":"stage", "position":{"x":0,"y":0},
                "data":{"operation":"magi2","label":"MAGI-2","app":"","axis":"preserve","scale":1,
                    "magiSettings":{"prompt":prompt,"ratio":"9:16","duration":6,"generateAudio":false},
                    "magiFirstFrameDependencyId":frame.map(|_| "image"),
                    "magiLastFrameDependencyId":frame.map(|_| "image")}
            }],
            "dependencies": frame.map(|path| vec![json!({"id":"image","kind":"asset","path":path})]).unwrap_or_default()
        })).unwrap()
    }

    #[test]
    fn magi_builds_text_and_frame_requests_from_saved_settings() {
        let directory = tempfile::tempdir().unwrap();
        let frame = directory.path().join("frame.png");
        let png = STANDARD.decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/x9sAAAAASUVORK5CYII=").unwrap();
        std::fs::write(&frame, &png).unwrap();
        let (mime, preview) = read_frame(&frame).unwrap();
        assert_eq!(mime, "image/png");
        assert_eq!(preview, png);
        let frames = prepare(project(Some(&frame), ""), "magi").unwrap();
        assert_eq!(frames["content"][0]["role"], "first_frame");
        assert_eq!(frames["content"][1]["role"], "last_frame");
        assert_eq!(
            frames["content"][0]["image_url"]["url"],
            format!("data:image/png;base64,{}", STANDARD.encode(&png))
        );
        assert_eq!(frames["model"], "magi-2");
        assert_eq!(frames["duration"], 6);
        assert_eq!(frames["ratio"], "9:16");
        assert_eq!(frames["generate_audio"], false);
        assert_eq!(
            prepare(project(None, "Ocean waves"), "magi").unwrap()["content"],
            json!([{"type":"text","text":"Ocean waves"}])
        );
        assert!(prepare(project(None, " "), "magi").is_err());
        let mut last_only = project(Some(&frame), "Ocean waves");
        last_only.nodes[0].data.magi_first_frame_dependency_id = None;
        assert!(
            prepare(last_only, "magi")
                .unwrap_err()
                .contains("first frame")
        );
        assert_eq!(std::fs::read(&frame).unwrap(), png);
    }

    #[test]
    fn magi_submits_once_and_retrieves_inline_video_url() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let tasks =
            Url::parse(&format!("http://{}/tasks", listener.local_addr().unwrap())).unwrap();
        let server = std::thread::spawn(move || {
            let replies = [
                ("POST /tasks ", r#"{"id":"12345"}"#),
                (
                    "GET /tasks/12345 ",
                    r#"{"status":"succeeded","content":{"video_url":"https://media.example.com/clip.mp4?sig=1"}}"#,
                ),
            ];
            for (expected, reply) in replies {
                let (mut stream, _) = listener.accept().unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut reader = BufReader::new(&stream);
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                assert!(line.starts_with(expected), "{line}");
                let mut length = 0;
                let mut authorized = false;
                loop {
                    line.clear();
                    reader.read_line(&mut line).unwrap();
                    if line.trim().is_empty() {
                        break;
                    }
                    let header = line.to_ascii_lowercase();
                    authorized |= header.trim() == "authorization: bearer test-only";
                    if let Some(value) = header.strip_prefix("content-length:") {
                        length = value.trim().parse().unwrap();
                    }
                }
                assert!(authorized);
                if expected.starts_with("POST") {
                    let mut body = vec![0; length];
                    reader.read_exact(&mut body).unwrap();
                    let body: Value = serde_json::from_slice(&body).unwrap();
                    assert_eq!(body["content"][0]["text"], "Ocean waves");
                }
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                    reply.len()
                )
                .unwrap();
            }
        });
        tauri::async_runtime::block_on(async {
            let api = SandApi::new(tasks, "test-only".into()).unwrap();
            let job = api
                .generate(prepare(project(None, "Ocean waves"), "magi").unwrap())
                .await
                .unwrap();
            assert_eq!(job.id, "12345");
            assert_eq!(job.status, "queued");
            let result = api.status(&job.id).await.unwrap();
            assert_eq!(
                result.video_url.as_deref(),
                Some("https://media.example.com/clip.mp4?sig=1")
            );
            let folder = tempfile::tempdir().unwrap();
            let existing = folder.path().join("existing.mp4");
            std::fs::write(&existing, b"previous").unwrap();
            assert!(
                api.download(&job.id, &existing)
                    .await
                    .unwrap_err()
                    .contains("new filename")
            );
            assert_eq!(std::fs::read(existing).unwrap(), b"previous");
        });
        server.join().unwrap();
    }
}
