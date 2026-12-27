use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::io::{BufReader, BufWriter, Write};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Project {
    pub version: u32,
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
    pub dependencies: Vec<Dependency>,
    #[serde(default)]
    pub viewport: ViewportSettings,
    #[serde(
        rename = "proceduralGraph",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub procedural_graph: Option<ProceduralGraph>,
    #[serde(
        rename = "globalVariables",
        default,
        skip_serializing_if = "Vec::is_empty"
    )]
    pub global_variables: Vec<ProjectVariable>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct ProjectVariable {
    pub id: String,
    pub name: String,
    pub value: f64,
}

pub fn validate_project_variables(variables: &[ProjectVariable]) -> Result<(), String> {
    let mut ids = HashSet::new();
    let mut names = HashSet::new();
    for variable in variables {
        if variable.id.is_empty()
            || !ids.insert(&variable.id)
            || variable.name.trim().is_empty()
            || !names.insert(variable.name.trim().to_lowercase())
            || !variable.value.is_finite()
        {
            return Err(
                "Project variables require distinct IDs and names and finite values".into(),
            );
        }
    }
    Ok(())
}

const PROCEDURAL_NODE_KINDS: &[&str] = &[
    "uv",
    "place2d",
    "position",
    "place3d",
    "triplanar",
    "image2d",
    "noise2d",
    "noise3d",
    "fractal3d",
    "worley2d",
    "worley3d",
    "cell2d",
    "cell3d",
    "unified2d",
    "unified3d",
    "checkerboard",
    "grid",
    "tiledcircles",
    "tiledhexagons",
    "ramplr",
    "ramptb",
    "mix",
    "multiply",
    "add",
    "combine3",
    "split3",
    "remap",
    "clamp",
    "contrast",
    "saturate",
    "hsvadjust",
    "bump",
    "colorramp",
    "constant",
    "global_input",
    "frame_input",
    "parameter_output",
    "output",
];

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ProceduralGraph {
    pub nodes: Vec<ProceduralNode>,
    pub edges: Vec<ProceduralEdge>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ProceduralNode {
    pub id: String,
    #[serde(rename = "type")]
    pub kind_type: String,
    pub position: Position,
    pub data: ProceduralNodeData,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ProceduralNodeData {
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material_x_node_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_node_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variable_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rule_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameter: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mapping_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strength: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ProceduralEdge {
    pub id: String,
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_handle: Option<String>,
    pub target: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_handle: Option<String>,
}
#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ViewportCamera {
    pub yaw: f64,
    pub pitch: f64,
    pub zoom: f64,
    pub pan_x: f64,
    pub pan_y: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projection: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fov: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dof_enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focus_distance: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub f_stop: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_center: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_radius: Option<f64>,
}

fn validate_viewport_camera(cam: &ViewportCamera) -> Result<(), String> {
    if !cam.yaw.is_finite()
        || !cam.pitch.is_finite()
        || !cam.zoom.is_finite()
        || cam.zoom <= 0.0
        || !cam.pan_x.is_finite()
        || !cam.pan_y.is_finite()
    {
        return Err("Camera yaw, pitch, pan, and positive zoom must be finite".into());
    }
    if let Some(proj) = &cam.projection {
        if !matches!(proj.as_str(), "perspective" | "orthographic") {
            return Err("Camera projection must be perspective or orthographic".into());
        }
    }
    if cam
        .fov
        .is_some_and(|v| !v.is_finite() || !(5.0..=170.0).contains(&v))
    {
        return Err("Camera fov must be between 5 and 170 degrees".into());
    }
    if cam
        .focus_distance
        .is_some_and(|v| !v.is_finite() || v <= 0.0)
    {
        return Err("Camera focusDistance must be positive and finite".into());
    }
    if cam.f_stop.is_some_and(|v| !v.is_finite() || v <= 0.0) {
        return Err("Camera fStop must be positive and finite".into());
    }
    if cam
        .anchor_center
        .is_some_and(|c| c.iter().any(|v| !v.is_finite()))
    {
        return Err("Camera anchorCenter coordinates must be finite".into());
    }
    if cam
        .anchor_radius
        .is_some_and(|v| !v.is_finite() || v <= 0.0)
    {
        return Err("Camera anchorRadius must be positive and finite".into());
    }
    Ok(())
}

#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CameraView {
    pub id: String,
    pub name: String,
    pub camera: ViewportCamera,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SceneCameraOverride {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub projection: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub focal_length: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub horizontal_aperture: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vertical_aperture: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub horizontal_aperture_offset: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vertical_aperture_offset: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub focus_distance: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub f_stop: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clipping_range: Option<[f64; 2]>,
}

impl SceneCameraOverride {
    fn is_valid(&self) -> bool {
        self.projection
            .as_deref()
            .is_none_or(|value| matches!(value, "perspective" | "orthographic"))
            && [
                self.focal_length,
                self.horizontal_aperture,
                self.vertical_aperture,
            ]
            .into_iter()
            .flatten()
            .all(|value| value.is_finite() && value > 0.0 && value <= f32::MAX as f64)
            && [self.focus_distance, self.f_stop]
                .into_iter()
                .flatten()
                .all(|value| value.is_finite() && value >= 0.0 && value <= f32::MAX as f64)
            && [
                self.horizontal_aperture_offset,
                self.vertical_aperture_offset,
            ]
            .into_iter()
            .flatten()
            .all(|value| value.is_finite() && value.abs() <= f32::MAX as f64)
            && self
                .clipping_range
                .is_none_or(|[near, far]| near >= 0.0 && near < far && far <= f32::MAX as f64)
    }
}
#[derive(Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ViewportSettings {
    pub pinned_node_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub renderer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ovrtx_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub up_axis: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub materials: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_camera_view_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<ViewportCamera>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid: Option<serde_json::Value>,
}
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, Hash, Debug)]
#[serde(rename_all = "camelCase")]
pub enum DependencyKind {
    Usd,
    NativeProject,
    Executable,
    Asset,
}
#[derive(Serialize, Deserialize)]
pub struct Dependency {
    pub id: String,
    pub kind: DependencyKind,
    pub path: String,
    #[serde(
        default,
        rename = "usdReferences",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub usd_references: Vec<UsdReference>,
}
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UsdReference {
    pub source_dependency_id: String,
    pub path: String,
}
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RestructureRule {
    pub id: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub source_query: String,
    #[serde(default)]
    pub target_parent: String,
    #[serde(default = "default_restructure_container")]
    pub container_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub new_name: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SourceReplacementSelector {
    pub mode: String,
    pub value: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SourceReplacementRule {
    pub id: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    pub source: SourceReplacementSelector,
    pub target: SourceReplacementSelector,
}
fn default_restructure_container() -> String {
    "Scope".into()
}

#[derive(Serialize, Deserialize)]
pub struct Node {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub position: Position,
    pub data: NodeData,
    #[serde(flatten)]
    pub ui: HashMap<String, serde_json::Value>,
}
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Position {
    pub x: f64,
    pub y: f64,
}
#[derive(Clone, Serialize, Deserialize, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ScatterPrototypeRule {
    pub id: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    pub prim_path: String,
    #[serde(default = "default_one")]
    pub weight: f64,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ScatterSettings {
    #[serde(default = "default_scatter_count")]
    pub count: u32,
    #[serde(default = "default_scatter_seed")]
    pub seed: u64,
    #[serde(default = "default_scatter_distribution")]
    pub distribution: String,
    #[serde(default = "default_scatter_area")]
    pub area_size: [f64; 3],
    #[serde(default)]
    pub area_offset: [f64; 3],
    #[serde(default)]
    pub grid_jitter: f64,
    #[serde(default)]
    pub inner_radius_ratio: f64,
    #[serde(default = "default_scatter_circle_align")]
    pub circle_align: String,
    #[serde(default)]
    pub circle_even_spacing: bool,
    #[serde(default = "default_true")]
    pub scale_uniform: bool,
    #[serde(default = "default_scatter_scale_min")]
    pub scale_min: f64,
    #[serde(default = "default_scatter_scale_max")]
    pub scale_max: f64,
    #[serde(default = "default_scatter_scale_min_vec")]
    pub scale_min_vec: [f64; 3],
    #[serde(default = "default_scatter_scale_max_vec")]
    pub scale_max_vec: [f64; 3],
    #[serde(default = "default_scatter_random_yaw")]
    pub random_yaw: bool,
    #[serde(default)]
    pub rotation_offset: [f64; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation_min: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation_max: Option<[f64; 3]>,
    #[serde(default)]
    pub pass_through: bool,
    #[serde(default)]
    pub surface_prim_path: String,
    #[serde(default)]
    pub surface_offset: f64,
    #[serde(default)]
    pub align_to_normal: bool,
    #[serde(default = "default_one")]
    pub align_strength: f64,
    #[serde(default)]
    pub min_slope_deg: f64,
    #[serde(default = "default_scatter_max_slope_deg")]
    pub max_slope_deg: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height_min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height_max: Option<f64>,
    #[serde(default)]
    pub min_spacing: f64,
    #[serde(default)]
    pub color_variation_enabled: bool,
    #[serde(default = "default_scatter_color_mode")]
    pub color_variation_mode: String,
    #[serde(default = "default_one_color")]
    pub color_tint_base: [f64; 3],
    #[serde(default = "default_scatter_hue_jitter")]
    pub color_hue_jitter: f64,
    #[serde(default = "default_scatter_sv_jitter")]
    pub color_sat_jitter: f64,
    #[serde(default = "default_scatter_sv_jitter")]
    pub color_val_jitter: f64,
    #[serde(default = "default_scatter_ramp_a")]
    pub color_ramp_a: [f64; 3],
    #[serde(default = "default_scatter_ramp_b")]
    pub color_ramp_b: [f64; 3],
    #[serde(default = "default_true")]
    pub color_apply_to_materials: bool,
    #[serde(default)]
    pub prototypes: Vec<ScatterPrototypeRule>,
}
fn default_scatter_count() -> u32 {
    100
}
fn default_scatter_seed() -> u64 {
    42
}
fn default_scatter_distribution() -> String {
    "random".to_string()
}
fn default_scatter_circle_align() -> String {
    "none".to_string()
}
fn default_scatter_area() -> [f64; 3] {
    [20.0, 0.0, 20.0]
}
fn default_scatter_scale_min() -> f64 {
    0.8
}
fn default_scatter_scale_max() -> f64 {
    1.2
}
fn default_scatter_scale_min_vec() -> [f64; 3] {
    [0.8, 0.8, 0.8]
}
fn default_scatter_scale_max_vec() -> [f64; 3] {
    [1.2, 1.2, 1.2]
}
fn default_scatter_random_yaw() -> bool {
    true
}
fn default_scatter_max_slope_deg() -> f64 {
    90.0
}
fn default_scatter_color_mode() -> String {
    "hsv".to_string()
}
fn default_scatter_hue_jitter() -> f64 {
    15.0
}
fn default_scatter_sv_jitter() -> f64 {
    0.15
}
fn default_scatter_ramp_a() -> [f64; 3] {
    [0.85, 0.95, 0.75]
}
fn default_scatter_ramp_b() -> [f64; 3] {
    [0.95, 0.75, 0.55]
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct InstancerInstance {
    pub id: String,
    pub source_path: String,
    #[serde(default = "default_true")]
    pub visible: bool,
    #[serde(default)]
    pub transform: Transform,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct OutputSettings {
    #[serde(default = "default_output_name")]
    pub name: String,
    #[serde(default)]
    pub directory: String,
    #[serde(default = "default_output_format")]
    pub format: String,
    #[serde(default = "default_output_mode")]
    pub mode: String,
    #[serde(default = "default_frame_start")]
    pub frame_start: i32,
    #[serde(default = "default_frame_end")]
    pub frame_end: i32,
    #[serde(default = "default_frame_step")]
    pub frame_step: i32,
    #[serde(default = "default_frame_padding")]
    pub frame_padding: i32,
    #[serde(default = "default_output_width")]
    pub width: i32,
    #[serde(default = "default_output_height")]
    pub height: i32,
    #[serde(default = "default_jpg_quality")]
    pub jpg_quality: i32,
    #[serde(default = "default_exr_passes")]
    pub exr_passes: Vec<String>,
    #[serde(default = "default_true")]
    pub upsert_sequence: bool,
    #[serde(default = "default_output_renderer")]
    pub renderer: String,
    #[serde(default = "default_output_rtx_mode")]
    pub rtx_mode: String,
    #[serde(default = "default_output_samples")]
    pub samples: i32,
    #[serde(default)]
    pub camera_node_id: String,
    #[serde(default)]
    pub hybrid_enabled: bool,
}

fn default_output_name() -> String {
    "render".into()
}
fn default_output_format() -> String {
    "png".into()
}
fn default_output_mode() -> String {
    "single".into()
}
fn default_frame_start() -> i32 {
    1
}
fn default_frame_end() -> i32 {
    100
}
fn default_frame_step() -> i32 {
    1
}
fn default_frame_padding() -> i32 {
    4
}
fn default_output_width() -> i32 {
    1920
}
fn default_output_height() -> i32 {
    1080
}
fn default_jpg_quality() -> i32 {
    92
}
fn default_exr_passes() -> Vec<String> {
    vec!["color".into()]
}
fn default_output_renderer() -> String {
    "active".into()
}
fn default_output_rtx_mode() -> String {
    "pathTracing".into()
}
fn default_output_samples() -> i32 {
    64
}

impl Default for OutputSettings {
    fn default() -> Self {
        Self {
            name: default_output_name(),
            directory: String::new(),
            format: default_output_format(),
            mode: default_output_mode(),
            frame_start: default_frame_start(),
            frame_end: default_frame_end(),
            frame_step: default_frame_step(),
            frame_padding: default_frame_padding(),
            width: default_output_width(),
            height: default_output_height(),
            jpg_quality: default_jpg_quality(),
            exr_passes: default_exr_passes(),
            upsert_sequence: true,
            renderer: default_output_renderer(),
            rtx_mode: default_output_rtx_mode(),
            samples: default_output_samples(),
            camera_node_id: String::new(),
            hybrid_enabled: false,
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct InstancerSettings {
    #[serde(default = "default_instancer_movement")]
    pub movement: String,
    #[serde(default)]
    pub locked_axes: [bool; 3],
    #[serde(default)]
    pub instances: Vec<InstancerInstance>,
}
fn default_instancer_movement() -> String {
    "ground".into()
}

pub fn is_media_node(operation: &str) -> bool {
    matches!(operation, "comfyui" | "magi2")
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub struct MagiSettings {
    pub prompt: String,
    pub duration: u8,
    pub ratio: String,
    pub generate_audio: bool,
}

impl Default for MagiSettings {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            duration: 5,
            ratio: "16:9".into(),
            generate_audio: true,
        }
    }
}

impl MagiSettings {
    pub fn validate(&self) -> Result<(), String> {
        if !(4..=30).contains(&self.duration) {
            return Err("MAGI-2 duration must be between 4 and 30 seconds".into());
        }
        if !matches!(
            self.ratio.as_str(),
            "21:9" | "16:9" | "4:3" | "1:1" | "3:4" | "9:16"
        ) {
            return Err("Unsupported MAGI-2 aspect ratio".into());
        }
        if self.prompt.chars().count() > 15_000 {
            return Err("MAGI-2 prompts can have up to 15,000 characters".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ComfyInputTarget {
    pub node_id: String,
    pub input: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SourceConversion {
    pub original_dependency_id: String,
    pub cache_id: String,
    pub revision: u64,
    pub follow_pin: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NodeData {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background_parallax: Option<BackgroundParallax>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub magi_settings: Option<MagiSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub magi_first_frame_dependency_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub magi_last_frame_dependency_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub magi_video_dependency_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comfy_api_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comfy_workflow_dependency_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comfy_first_frame_dependency_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comfy_last_frame_dependency_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comfy_first_frame_target: Option<ComfyInputTarget>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comfy_last_frame_target: Option<ComfyInputTarget>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comfy_prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comfy_prompt_target: Option<ComfyInputTarget>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_settings: Option<OutputSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instancer: Option<InstancerSettings>,
    #[serde(default = "default_true")]
    pub load_payloads: bool,
    #[serde(default)]
    pub use_as_payload: bool,
    #[serde(default)]
    pub material_x: MaterialXSettings,
    #[serde(default)]
    pub material_x_rules: Option<Vec<MaterialXRule>>,
    #[serde(default)]
    pub material_bindings: Option<Vec<MaterialBindingRule>>,
    #[serde(default)]
    pub light_overrides: Option<Vec<LightOverride>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light_intensity_scale: Option<f64>,
    #[serde(default)]
    pub delete_paths: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scatter: Option<ScatterSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restructure_rules: Option<Vec<RestructureRule>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_replacements: Option<Vec<SourceReplacementRule>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_pass_through: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disk_cache_path: Option<String>,
    #[serde(default)]
    pub publication_policy: Option<crate::application_profiles::PolicySnapshot>,
    #[serde(default)]
    pub publication: Option<Publication>,
    #[serde(default)]
    pub live_adjustment: Option<LiveAdjustment>,
    #[serde(default)]
    pub application_profile_id: Option<String>,
    #[serde(default)]
    pub edit_scope: Vec<String>,
    #[serde(default)]
    pub native_import: Option<NativeImport>,
    #[serde(default)]
    pub manual_baseline: Option<NativeImport>,
    #[serde(default)]
    pub native_preparation: Option<NativePreparation>,
    #[serde(default)]
    pub handoff: Option<Handoff>,
    #[serde(default)]
    pub handoff_selection: Option<Vec<String>>,
    #[serde(default)]
    pub application_meters_per_unit: Option<f64>,
    #[serde(default)]
    pub coordinate_draft: Option<CoordinateDraft>,
    #[serde(default)]
    pub asset_overrides: Vec<AssetOverride>,
    #[serde(default)]
    pub app_executable_dependency_id: Option<String>,
    pub label: String,
    pub operation: String,
    pub app: String,
    pub axis: String,
    #[serde(default = "default_preserve_axis")]
    pub front_axis: String,
    pub scale: f64,
    #[serde(default)]
    pub input_dependency_id: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub source_variable_overrides: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub source_project_follow_pin: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_conversion: Option<SourceConversion>,
    #[serde(default)]
    pub native_project_dependency_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub md_bridge_dependency_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub md_handoff_abc_dependency_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub md_handoff_obj_dependency_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub md_garment_cache_dependency_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub md_garment_cache: Option<GarmentCacheSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub md_unify_material: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub md_solidify: Option<GarmentSolidifySettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zbrush_goz_dependency_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zbrush_prim_map: Option<BTreeMap<String, String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zbrush_import_uvs: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zbrush_import_mask: Option<bool>,
    #[serde(default)]
    pub published_dependency_id: Option<String>,
    #[serde(default)]
    pub asset_dependency_ids: Vec<String>,
    #[serde(default)]
    pub transform: Transform,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transform_targets: Option<Vec<TransformTargetRule>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene_transform: Option<Transform>,
    #[serde(default)]
    pub instanced: Option<bool>,
    #[serde(default)]
    pub blender_selections: Option<Vec<String>>,
    #[serde(default)]
    pub blender_scene: Option<String>,
    #[serde(default)]
    pub blender_objects: Option<Vec<BlenderObjectInfo>>,
    #[serde(default)]
    pub blender_material_mode: Option<String>,
    #[serde(default)]
    pub blender_convert_procedurals: Option<bool>,
    #[serde(default)]
    pub blender_export_skeletons: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blender_geometry_node_object: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blender_geometry_node_params: Option<
        std::collections::HashMap<String, std::collections::HashMap<String, serde_json::Value>>,
    >,
    #[serde(default)]
    pub last_extraction_seconds: Option<f64>,
    #[serde(default)]
    pub hdri: Option<HdriSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_fx: Option<PostFxSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fog: Option<FogSettings>,
    #[serde(default)]
    pub hair: Option<HairSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fur: Option<FurSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_edit: Option<CacheEditSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub character: Option<CharacterSettings>,
    #[serde(default)]
    pub metahuman_lod: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metahuman_body_dependency_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metahuman_head_basecolor_dependency_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metahuman_warp_portrait_dependency_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metahuman_warp: Option<serde_json::Value>,
    #[serde(default = "default_true")]
    pub metahuman_materials: bool,
    #[serde(default = "default_true")]
    pub metahuman_eyelashes: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub global_skin: Option<GlobalSkinSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub megascans_lod: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub megascans_resolution: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub megascans_normal_convention: Option<String>,
    #[serde(default)]
    pub pose: Option<PoseSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub animation: Option<serde_json::Value>,
    #[serde(default)]
    pub camera: Option<ViewportCamera>,
    #[serde(default)]
    pub camera_views: Option<Vec<CameraView>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera_overrides: Option<BTreeMap<String, SceneCameraOverride>>,
}
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct BlenderGeometryNodeInput {
    pub identifier: String,
    pub name: String,
    pub socket_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtype: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_value: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct BlenderGeometryNodeModifier {
    pub name: String,
    pub node_group: String,
    #[serde(default)]
    pub has_geometry_input: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<BlenderGeometryNodeInput>,
}
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct BlenderObjectInfo {
    pub name: String,
    #[serde(default)]
    pub r#type: String,
    #[serde(default)]
    pub vertices: Option<usize>,
    #[serde(default)]
    pub polygons: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub collections: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene_visible: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_scene: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub geometry_nodes: Vec<BlenderGeometryNodeModifier>,
}
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MaterialBindingRule {
    pub id: String,
    pub enabled: bool,
    pub target_query: String,
    pub material_path: String,
    #[serde(default = "default_binding_strength")]
    pub strength: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub shader_inputs: BTreeMap<String, MaterialShaderInputValue>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(untagged)]
pub enum MaterialShaderInputValue {
    Bool(bool),
    Float(f64),
}
fn default_preserve_axis() -> String {
    "preserve".into()
}

fn default_binding_strength() -> String {
    "strongerThanDescendants".into()
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TransformTargetRule {
    pub id: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    pub pattern: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub independent: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paths: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transform: Option<Transform>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LightOverride {
    pub id: String,
    pub light_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
    pub intensity: Option<f64>,
    pub exposure: Option<f64>,
    pub color: Option<[f64; 3]>,
    pub enable_color_temperature: Option<bool>,
    pub color_temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub translate: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotate: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub angle: Option<f64>,
}
fn default_true() -> bool {
    true
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct HairGroomDelta {
    pub point_count: usize,
    pub curve_count: usize,
    pub deltas_z_b64: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counts_z_b64: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub points_z_b64: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub widths_z_b64: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CharacterJointAttachment {
    pub id: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub target_query: String,
    #[serde(default)]
    pub skeleton_path: String,
    #[serde(default)]
    pub joint_name: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub mirror: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forward_axis: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub up_axis: Option<String>,
    #[serde(default)]
    pub offset_translation: [f64; 3],
    #[serde(default)]
    pub offset_rotation: [f64; 3],
    #[serde(default = "default_unit_scale")]
    pub offset_scale: [f64; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset_pivot: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub center_origin: Option<bool>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CharacterSkeletonBinding {
    pub id: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub target_query: String,
    #[serde(default)]
    pub skeleton_path: String,
    #[serde(default = "default_true")]
    pub deactivate_source_skeletons: bool,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CharacterAnimationOverride {
    pub id: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub skeleton_path: String,
    #[serde(default)]
    pub animation_path: String,
    #[serde(default = "default_char_anim_mode")]
    pub mode: String,
    #[serde(default)]
    pub pose_time: f64,
}

fn default_char_anim_mode() -> String {
    "pose".into()
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CharacterClothCache {
    pub id: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub dependency_id: Option<String>,
    #[serde(default = "default_true")]
    pub attach_to_root: bool,
    #[serde(default = "default_preserve_axis")]
    pub axis: String,
    #[serde(default = "default_preserve_axis")]
    pub front_axis: String,
    #[serde(default = "default_one")]
    pub scale: f64,
    #[serde(default)]
    pub time_offset: f64,
}

fn default_groom_source_mode() -> String {
    "file".into()
}

fn default_groom_attach_mode() -> String {
    "joint".into()
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CharacterHeadGroom {
    pub id: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_groom_source_mode")]
    pub source_mode: String,
    #[serde(default)]
    pub dependency_id: Option<String>,
    #[serde(default)]
    pub target_query: String,
    #[serde(default = "default_groom_attach_mode")]
    pub attach_mode: String,
    #[serde(default)]
    pub skeleton_path: String,
    #[serde(default)]
    pub head_joint_name: String,
    // Legacy placement settings are retained when opening and saving old rules.
    #[serde(default = "default_true")]
    pub preserve_rest_position: bool,
    #[serde(default)]
    pub head_mesh_path: String,
    #[serde(default = "default_preserve_axis")]
    pub axis: String,
    #[serde(default = "default_preserve_axis")]
    pub front_axis: String,
    #[serde(default = "default_one")]
    pub scale: f64,
    #[serde(default)]
    pub offset_translation: [f64; 3],
    #[serde(default)]
    pub offset_rotation: [f64; 3],
    #[serde(default = "default_unit_scale")]
    pub offset_scale: [f64; 3],
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CharacterClothing {
    pub id: String,
    pub prim_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh_pattern: Option<String>,
    #[serde(default)]
    pub transfer_weights: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transfer_frame: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transfer_mode: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CharacterSkeletonMerge {
    pub id: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub base_skeleton_path: String,
    #[serde(default)]
    pub attached_skeleton_path: String,
    #[serde(default = "default_true")]
    pub align_to_anchor: bool,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CharacterSettings {
    #[serde(default)]
    pub clothing_body_path: String,
    #[serde(default)]
    pub skinned_clothing: Vec<CharacterClothing>,
    #[serde(default)]
    pub base_skeleton_path: String,
    #[serde(default)]
    pub skeleton_merges: Vec<CharacterSkeletonMerge>,
    #[serde(default)]
    pub animation_overrides: Vec<CharacterAnimationOverride>,
    #[serde(default)]
    pub joint_attachments: Vec<CharacterJointAttachment>,
    #[serde(default)]
    pub skeleton_bindings: Vec<CharacterSkeletonBinding>,
    #[serde(default)]
    pub cloth_caches: Vec<CharacterClothCache>,
    #[serde(default)]
    pub head_grooms: Vec<CharacterHeadGroom>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GlobalSkinSettings {
    #[serde(default)]
    pub plugin_folder: String,
    #[serde(default = "default_globalskin_slot")]
    pub slot: String,
    #[serde(default)]
    pub target_query: String,
    #[serde(default)]
    pub head_target_query: String,
    #[serde(default)]
    pub body_target_query: String,
    #[serde(default)]
    pub use_upstream_base_color: bool,
    #[serde(default = "default_one_u32")]
    pub skin_tone: u32,
    #[serde(default = "default_unit_scale")]
    pub skin_tint: [f64; 3],
    #[serde(default = "default_globalskin_ao")]
    pub ao_strength: f64,
    #[serde(default = "default_one_u32")]
    pub pore_preset: u32,
    #[serde(default = "default_globalskin_pore")]
    pub pore_strength: f64,
    #[serde(default = "default_globalskin_micropore")]
    pub micro_pore_strength: f64,
    #[serde(default = "default_globalskin_micropore_scale")]
    pub micro_pore_scale: f64,
    #[serde(default)]
    pub freckles_strength: f64,
    #[serde(default)]
    pub acne_strength: f64,
    #[serde(default)]
    pub blemish_strength: f64,
    #[serde(default)]
    pub veins_strength: f64,
    #[serde(default)]
    pub vitiligo_strength: f64,
    #[serde(default)]
    pub makeup_strength: f64,
    #[serde(default = "default_globalskin_makeup_color")]
    pub makeup_color: [f64; 3],
    #[serde(default)]
    pub lip_strength: f64,
    #[serde(default = "default_globalskin_lip_color")]
    pub lip_color: [f64; 3],
    #[serde(default)]
    pub eyeliner_style: u32,
    #[serde(default = "default_globalskin_eyeliner")]
    pub eyeliner_strength: f64,
    #[serde(default = "default_globalskin_roughness")]
    pub roughness: f64,
    #[serde(default = "default_globalskin_specular")]
    pub specular: f64,
    #[serde(default = "default_globalskin_ior")]
    pub specular_ior: f64,
    #[serde(default = "default_globalskin_coat")]
    pub coat: f64,
    #[serde(default = "default_globalskin_coat_roughness")]
    pub coat_roughness: f64,
    #[serde(default = "default_globalskin_sss")]
    pub subsurface: f64,
    #[serde(default = "default_globalskin_sss_scale")]
    pub subsurface_scale: f64,
    #[serde(default = "default_globalskin_sss_radius")]
    pub subsurface_radius: [f64; 3],
}

fn default_globalskin_slot() -> String {
    "auto".into()
}
fn default_one_u32() -> u32 {
    1
}
fn default_globalskin_ao() -> f64 {
    0.35
}
fn default_globalskin_pore() -> f64 {
    0.65
}
fn default_globalskin_micropore() -> f64 {
    0.25
}
fn default_globalskin_micropore_scale() -> f64 {
    12.0
}
fn default_globalskin_makeup_color() -> [f64; 3] {
    [0.55, 0.22, 0.28]
}
fn default_globalskin_lip_color() -> [f64; 3] {
    [0.52, 0.16, 0.18]
}
fn default_globalskin_eyeliner() -> f64 {
    0.85
}
fn default_globalskin_roughness() -> f64 {
    0.45
}
fn default_globalskin_specular() -> f64 {
    0.55
}
fn default_globalskin_ior() -> f64 {
    1.44
}
fn default_globalskin_coat() -> f64 {
    0.15
}
fn default_globalskin_coat_roughness() -> f64 {
    0.22
}
fn default_globalskin_sss() -> f64 {
    0.45
}
fn default_globalskin_sss_scale() -> f64 {
    0.01
}
fn default_globalskin_sss_radius() -> [f64; 3] {
    [1.0, 0.25, 0.2]
}

impl Default for GlobalSkinSettings {
    fn default() -> Self {
        Self {
            plugin_folder: String::new(),
            slot: default_globalskin_slot(),
            target_query: String::new(),
            head_target_query: String::new(),
            body_target_query: String::new(),
            use_upstream_base_color: false,
            skin_tone: 1,
            skin_tint: default_unit_scale(),
            ao_strength: default_globalskin_ao(),
            pore_preset: 1,
            pore_strength: default_globalskin_pore(),
            micro_pore_strength: default_globalskin_micropore(),
            micro_pore_scale: default_globalskin_micropore_scale(),
            freckles_strength: 0.0,
            acne_strength: 0.0,
            blemish_strength: 0.0,
            veins_strength: 0.0,
            vitiligo_strength: 0.0,
            makeup_strength: 0.0,
            makeup_color: default_globalskin_makeup_color(),
            lip_strength: 0.0,
            lip_color: default_globalskin_lip_color(),
            eyeliner_style: 0,
            eyeliner_strength: default_globalskin_eyeliner(),
            roughness: default_globalskin_roughness(),
            specular: default_globalskin_specular(),
            specular_ior: default_globalskin_ior(),
            coat: default_globalskin_coat(),
            coat_roughness: default_globalskin_coat_roughness(),
            subsurface: default_globalskin_sss(),
            subsurface_scale: default_globalskin_sss_scale(),
            subsurface_radius: default_globalskin_sss_radius(),
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PoseSettings {
    #[serde(default)]
    pub mappings: Vec<PoseMapping>,
    #[serde(default)]
    pub entries: Vec<PoseEntry>,
}
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PoseEntry {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub dependency_id: Option<String>,
    pub animation_path: String,
    pub mode: String,
    pub pose_time: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bvh: Option<PoseBvhSource>,
    #[serde(default)]
    pub joints: Option<Vec<PoseJoint>>,
    #[serde(default)]
    pub blend_shapes: Vec<String>,
    #[serde(default)]
    pub blend_shape_weights: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub facial_controls: Option<BTreeMap<String, f64>>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PoseMapping {
    pub id: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    pub skeleton_path: String,
    #[serde(default)]
    pub entry_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retarget: Option<PoseRetarget>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PoseBvhSource {
    pub meters_per_unit: f64,
    pub up_axis: String,
    pub forward_axis: String,
    pub reference_frame: Option<u32>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PoseRetarget {
    pub joints: Vec<PoseJointMapping>,
    pub root_motion: String,
    pub horizontal_scale: f64,
    pub vertical_scale: f64,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PoseJointMapping {
    pub role: String,
    pub source: String,
    pub target: String,
}

impl PoseRetarget {
    fn valid(&self) -> bool {
        let mut roles = HashSet::new();
        let mut sources = HashSet::new();
        let mut targets = HashSet::new();
        let valid_name = |name: &str| !name.trim().is_empty() && name.len() <= 4096;
        matches!(
            self.root_motion.as_str(),
            "inPlace" | "preserveDistance" | "scaleToCharacter"
        ) && [self.horizontal_scale, self.vertical_scale]
            .into_iter()
            .all(|v| v.is_finite() && (0.0..=1000.0).contains(&v))
            && !self.joints.is_empty()
            && self.joints.len() <= 1024
            && self.joints.iter().all(|joint| {
                valid_name(&joint.role)
                    && valid_name(&joint.source)
                    && valid_name(&joint.target)
                    && roles.insert(&joint.role)
                    && sources.insert(&joint.source)
                    && targets.insert(&joint.target)
            })
            && (self.root_motion == "inPlace" || self.has_roles(&["pelvis"]))
            && (self.root_motion != "scaleToCharacter"
                || self.has_roles(&["leftUpperLeg", "leftLowerLeg", "leftFoot"])
                || self.has_roles(&["rightUpperLeg", "rightLowerLeg", "rightFoot"]))
    }

    fn has_roles(&self, roles: &[&str]) -> bool {
        roles
            .iter()
            .all(|role| self.joints.iter().any(|joint| joint.role == *role))
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PoseJoint {
    pub name: String,
    pub translation: [f64; 3],
    pub rotation: [f64; 4],
    pub scale: [f64; 3],
    pub rotation_offset: [f64; 3],
    pub translation_offset: [f64; 3],
}

fn default_unit_scale() -> [f64; 3] {
    [1.0, 1.0, 1.0]
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct HairSurfaceBinding {
    pub id: String,
    pub groom_query: String,
    pub target_mesh_path: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct HairPostEffect {
    pub preset: String,
    pub strands_per_guide: u32,
    pub guide_step: u32,
    pub radius: f64,
    pub width: f64,
    pub turns: f64,
    pub seed: u32,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct HairSettings {
    #[serde(default)]
    pub target_query: String,
    #[serde(default = "default_hair_width_mode")]
    pub width_mode: String,
    #[serde(default = "default_hair_width")]
    pub width: f64,
    #[serde(default)]
    pub taper: f64,
    #[serde(default = "default_hair_width")]
    pub root_scale: f64,
    #[serde(default)]
    pub sim_enabled: bool,
    #[serde(default = "default_hair_sim_mode")]
    pub sim_mode: String,
    #[serde(default = "default_hair_settle_steps")]
    pub settle_steps: u32,
    #[serde(default = "default_hair_collider_query")]
    pub collider_query: String,
    #[serde(default = "default_hair_start_frame")]
    pub start_frame: f64,
    #[serde(default = "default_hair_end_frame")]
    pub end_frame: f64,
    #[serde(default = "default_hair_substeps")]
    pub substeps: u32,
    #[serde(default = "default_hair_iterations")]
    pub iterations: u32,
    #[serde(default = "default_hair_stiffness")]
    pub stiffness: f64,
    #[serde(default = "default_hair_bend_stiffness")]
    pub bend_stiffness: f64,
    #[serde(default = "default_hair_damping")]
    pub damping: f64,
    #[serde(default = "default_hair_gravity")]
    pub gravity: f64,
    #[serde(default)]
    pub wind: [f64; 3],
    #[serde(default = "default_hair_collision_margin")]
    pub collision_margin: f64,
    #[serde(default = "default_hair_friction")]
    pub friction: f64,
    #[serde(default = "default_hair_sim_scale")]
    pub sim_scale: f64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub surface_mesh_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_bindings: Option<Vec<HairSurfaceBinding>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub groom_deltas: BTreeMap<String, HairGroomDelta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_effect: Option<HairPostEffect>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eyebrow: Option<EyebrowSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eyelash: Option<EyelashSettings>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hair_locks: Vec<HairLockEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct FurGroomEntry {
    pub id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_fur_mode")]
    pub mode: String,
    #[serde(default)]
    pub groom_query: String,
    #[serde(default)]
    pub surface_mesh_path: String,
    #[serde(default)]
    pub output_prim_path: String,
    #[serde(default = "default_fur_density")]
    pub density: u32,
    #[serde(default = "default_fur_length")]
    pub length: f64,
    #[serde(default = "default_fur_length_jitter")]
    pub length_jitter: f64,
    #[serde(default = "default_fur_segments")]
    pub segments: u32,
    #[serde(default = "default_fur_width")]
    pub width: f64,
    #[serde(default = "default_fur_taper")]
    pub taper: f64,
    #[serde(default = "default_hair_width")]
    pub root_scale: f64,
    #[serde(default = "default_fur_clump_strength")]
    pub clump_strength: f64,
    #[serde(default = "default_fur_clump_count")]
    pub clump_count: u32,
    #[serde(default = "default_fur_frizz")]
    pub frizz: f64,
    #[serde(default = "default_fur_frizz_freq")]
    pub frizz_freq: f64,
    #[serde(default = "default_fur_bend")]
    pub bend: f64,
    #[serde(default = "default_fur_seed")]
    pub seed: u32,
    #[serde(default)]
    pub guide_query: String,
    #[serde(default)]
    pub hide_guides: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct FurTextureAssignment {
    pub id: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub groom_id: String,
    #[serde(default = "default_fur_param")]
    pub parameter: String,
    #[serde(default)]
    pub texture_dependency_id: String,
    #[serde(default = "default_fur_channel")]
    pub channel: String,
    #[serde(default)]
    pub invert: bool,
    #[serde(default = "default_hair_width")]
    pub strength: f64,
    #[serde(default = "default_fur_mask_res")]
    pub resolution: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inline_mask_png: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct FurSettings {
    #[serde(default)]
    pub grooms: Vec<FurGroomEntry>,
    #[serde(default)]
    pub texture_assignments: Vec<FurTextureAssignment>,
    #[serde(default)]
    pub hide_fur_while_painting: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct EyebrowSplinePoint {
    pub world_pos: [f64; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tri_index: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub barycentric: Option<[f64; 2]>,
    #[serde(default = "default_eyebrow_one")]
    pub width_scale: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct EyebrowSettings {
    #[serde(default)]
    pub target_prim: String,
    #[serde(default)]
    pub points: Vec<EyebrowSplinePoint>,
    #[serde(default = "default_eyebrow_preset")]
    pub preset: String,
    #[serde(default = "default_true")]
    pub mirror_enabled: bool,
    #[serde(default = "default_eyebrow_mirror_axis")]
    pub mirror_axis: String,
    #[serde(default = "default_true")]
    pub mirror_before_random: bool,
    #[serde(default = "default_eyebrow_width")]
    pub width: f64,
    #[serde(default = "default_eyebrow_head_width")]
    pub head_width: f64,
    #[serde(default = "default_eyebrow_arch_width")]
    pub arch_width: f64,
    #[serde(default = "default_eyebrow_tail_width")]
    pub tail_width: f64,
    #[serde(default = "default_eyebrow_arch_position")]
    pub arch_position: f64,
    #[serde(default = "default_eyebrow_edge_feather")]
    pub edge_feather: f64,
    #[serde(default = "default_eyebrow_profile_height")]
    pub profile_height: f64,
    #[serde(default = "default_eyebrow_hair_focus")]
    pub hair_focus: f64,
    #[serde(default = "default_eyebrow_head_up_angle")]
    pub head_up_angle: f64,
    #[serde(default = "default_eyebrow_lay_flat")]
    pub lay_flat: f64,
    #[serde(default = "default_eyebrow_curvature")]
    pub curvature: f64,
    #[serde(default = "default_eyebrow_density")]
    pub density: u32,
    #[serde(default = "default_eyebrow_length")]
    pub length: f64,
    #[serde(default = "default_eyebrow_length_random")]
    pub length_random: f64,
    #[serde(default = "default_eyebrow_root_radius")]
    pub root_radius: f64,
    #[serde(default = "default_eyebrow_tip_radius")]
    pub tip_radius: f64,
    #[serde(default = "default_eyebrow_one")]
    pub width_scale: f64,
    #[serde(default = "default_eyebrow_clump")]
    pub clump: f64,
    #[serde(default = "default_eyebrow_curl_amplitude")]
    pub curl_amplitude: f64,
    #[serde(default = "default_eyebrow_curl_frequency")]
    pub curl_frequency: f64,
    #[serde(default = "default_eyebrow_seed")]
    pub seed: u32,
    #[serde(default = "default_true")]
    pub stray_enabled: bool,
    #[serde(default = "default_eyebrow_stray_ratio")]
    pub stray_ratio: f64,
    #[serde(default = "default_eyebrow_stray_spread")]
    pub stray_spread: f64,
    #[serde(default = "default_eyebrow_stray_clump")]
    pub stray_clump: f64,
    #[serde(default = "default_eyebrow_stray_length_scale")]
    pub stray_length_scale: f64,
    #[serde(default = "default_true")]
    pub collision_push_out: bool,
    #[serde(default = "default_eyebrow_collision_offset")]
    pub collision_offset: f64,
    #[serde(default = "default_eyebrow_color_root")]
    pub color_root: [f64; 3],
    #[serde(default = "default_eyebrow_color_tip")]
    pub color_tip: [f64; 3],
    #[serde(default = "default_eyebrow_color_variation")]
    pub color_variation: f64,
    #[serde(default = "default_eyebrow_roughness")]
    pub roughness: f64,
}

impl Default for EyebrowSettings {
    fn default() -> Self {
        Self {
            target_prim: String::new(),
            points: Vec::new(),
            preset: default_eyebrow_preset(),
            mirror_enabled: true,
            mirror_axis: default_eyebrow_mirror_axis(),
            mirror_before_random: true,
            width: default_eyebrow_width(),
            head_width: default_eyebrow_head_width(),
            arch_width: default_eyebrow_arch_width(),
            tail_width: default_eyebrow_tail_width(),
            arch_position: default_eyebrow_arch_position(),
            edge_feather: default_eyebrow_edge_feather(),
            profile_height: default_eyebrow_profile_height(),
            hair_focus: default_eyebrow_hair_focus(),
            head_up_angle: default_eyebrow_head_up_angle(),
            lay_flat: default_eyebrow_lay_flat(),
            curvature: default_eyebrow_curvature(),
            density: default_eyebrow_density(),
            length: default_eyebrow_length(),
            length_random: default_eyebrow_length_random(),
            root_radius: default_eyebrow_root_radius(),
            tip_radius: default_eyebrow_tip_radius(),
            width_scale: 1.0,
            clump: default_eyebrow_clump(),
            curl_amplitude: default_eyebrow_curl_amplitude(),
            curl_frequency: default_eyebrow_curl_frequency(),
            seed: default_eyebrow_seed(),
            stray_enabled: true,
            stray_ratio: default_eyebrow_stray_ratio(),
            stray_spread: default_eyebrow_stray_spread(),
            stray_clump: default_eyebrow_stray_clump(),
            stray_length_scale: default_eyebrow_stray_length_scale(),
            collision_push_out: true,
            collision_offset: default_eyebrow_collision_offset(),
            color_root: default_eyebrow_color_root(),
            color_tip: default_eyebrow_color_tip(),
            color_variation: default_eyebrow_color_variation(),
            roughness: default_eyebrow_roughness(),
        }
    }
}

fn default_eyebrow_one() -> f64 {
    1.0
}
fn default_eyebrow_preset() -> String {
    "natural".into()
}
fn default_eyebrow_mirror_axis() -> String {
    "x".into()
}
fn default_eyebrow_width() -> f64 {
    0.006
}
fn default_eyebrow_head_width() -> f64 {
    1.0
}
fn default_eyebrow_arch_width() -> f64 {
    0.9
}
fn default_eyebrow_tail_width() -> f64 {
    0.22
}
fn default_eyebrow_arch_position() -> f64 {
    0.65
}
fn default_eyebrow_edge_feather() -> f64 {
    0.35
}
fn default_eyebrow_profile_height() -> f64 {
    0.72
}
fn default_eyebrow_hair_focus() -> f64 {
    0.88
}
fn default_eyebrow_head_up_angle() -> f64 {
    0.78
}
fn default_eyebrow_lay_flat() -> f64 {
    0.82
}
fn default_eyebrow_curvature() -> f64 {
    0.45
}
fn default_eyebrow_density() -> u32 {
    550
}
fn default_eyebrow_length() -> f64 {
    0.009
}
fn default_eyebrow_length_random() -> f64 {
    0.22
}
fn default_eyebrow_root_radius() -> f64 {
    0.00018
}
fn default_eyebrow_tip_radius() -> f64 {
    0.00005
}
fn default_eyebrow_clump() -> f64 {
    0.45
}
fn default_eyebrow_curl_amplitude() -> f64 {
    0.00035
}
fn default_eyebrow_curl_frequency() -> f64 {
    1.8
}
fn default_eyebrow_seed() -> u32 {
    1
}
fn default_eyebrow_stray_ratio() -> f64 {
    0.16
}
fn default_eyebrow_stray_spread() -> f64 {
    1.45
}
fn default_eyebrow_stray_clump() -> f64 {
    0.15
}
fn default_eyebrow_stray_length_scale() -> f64 {
    0.72
}
fn default_eyebrow_collision_offset() -> f64 {
    0.00015
}
fn default_eyebrow_color_root() -> [f64; 3] {
    [0.08, 0.055, 0.04]
}
fn default_eyebrow_color_tip() -> [f64; 3] {
    [0.14, 0.10, 0.075]
}
fn default_eyebrow_color_variation() -> f64 {
    0.15
}
fn default_eyebrow_roughness() -> f64 {
    0.38
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct EyelashSettings {
    #[serde(default)]
    pub target_prim: String,
    #[serde(default)]
    pub upper_points: Vec<EyebrowSplinePoint>,
    #[serde(default)]
    pub lower_points: Vec<EyebrowSplinePoint>,
    #[serde(default = "default_true")]
    pub upper_enabled: bool,
    #[serde(default = "default_true")]
    pub lower_enabled: bool,
    #[serde(default = "default_true")]
    pub mirror_enabled: bool,
    #[serde(default = "default_eyebrow_mirror_axis")]
    pub mirror_axis: String,
    #[serde(default = "default_true")]
    pub mirror_before_random: bool,
    #[serde(default = "default_eyelash_upper_count")]
    pub upper_count: u32,
    #[serde(default = "default_eyelash_lower_count")]
    pub lower_count: u32,
    #[serde(default = "default_eyelash_upper_length")]
    pub upper_length: f64,
    #[serde(default = "default_eyelash_lower_length")]
    pub lower_length: f64,
    #[serde(default = "default_eyelash_upper_curl")]
    pub upper_curl: f64,
    #[serde(default = "default_eyelash_lower_curl")]
    pub lower_curl: f64,
    #[serde(default = "default_eyelash_tilt_noise")]
    pub tilt_noise: f64,
    #[serde(default = "default_eyelash_length_peak")]
    pub length_peak: f64,
    #[serde(default = "default_eyelash_length_variation")]
    pub length_variation: f64,
    #[serde(default = "default_eyelash_clump_count")]
    pub clump_count: u32,
    #[serde(default = "default_eyelash_children")]
    pub children_count: u32,
    #[serde(default = "default_eyelash_clump")]
    pub clump: f64,
    #[serde(default = "default_eyelash_root_radius")]
    pub root_radius: f64,
    #[serde(default = "default_eyelash_tip_radius")]
    pub tip_radius: f64,
    #[serde(default = "default_eyebrow_one")]
    pub width_scale: f64,
    #[serde(default = "default_eyebrow_seed")]
    pub seed: u32,
    #[serde(default = "default_eyelash_color")]
    pub color: [f64; 3],
    #[serde(default = "default_eyelash_roughness")]
    pub roughness: f64,
}

impl Default for EyelashSettings {
    fn default() -> Self {
        Self {
            target_prim: String::new(),
            upper_points: Vec::new(),
            lower_points: Vec::new(),
            upper_enabled: true,
            lower_enabled: true,
            mirror_enabled: true,
            mirror_axis: default_eyebrow_mirror_axis(),
            mirror_before_random: true,
            upper_count: default_eyelash_upper_count(),
            lower_count: default_eyelash_lower_count(),
            upper_length: default_eyelash_upper_length(),
            lower_length: default_eyelash_lower_length(),
            upper_curl: default_eyelash_upper_curl(),
            lower_curl: default_eyelash_lower_curl(),
            tilt_noise: default_eyelash_tilt_noise(),
            length_peak: default_eyelash_length_peak(),
            length_variation: default_eyelash_length_variation(),
            clump_count: default_eyelash_clump_count(),
            children_count: default_eyelash_children(),
            clump: default_eyelash_clump(),
            root_radius: default_eyelash_root_radius(),
            tip_radius: default_eyelash_tip_radius(),
            width_scale: 1.0,
            seed: default_eyebrow_seed(),
            color: default_eyelash_color(),
            roughness: default_eyelash_roughness(),
        }
    }
}

fn default_eyelash_upper_count() -> u32 {
    120
}
fn default_eyelash_lower_count() -> u32 {
    75
}
fn default_eyelash_upper_length() -> f64 {
    0.0085
}
fn default_eyelash_lower_length() -> f64 {
    0.0045
}
fn default_eyelash_upper_curl() -> f64 {
    0.65
}
fn default_eyelash_lower_curl() -> f64 {
    0.4
}
fn default_eyelash_tilt_noise() -> f64 {
    0.22
}
fn default_eyelash_length_peak() -> f64 {
    0.66
}
fn default_eyelash_length_variation() -> f64 {
    0.55
}
fn default_eyelash_clump_count() -> u32 {
    14
}
fn default_eyelash_children() -> u32 {
    2
}
fn default_eyelash_clump() -> f64 {
    0.55
}
fn default_eyelash_root_radius() -> f64 {
    0.0001
}
fn default_eyelash_tip_radius() -> f64 {
    0.000016
}
fn default_eyelash_color() -> [f64; 3] {
    [0.03, 0.025, 0.02]
}
fn default_eyelash_roughness() -> f64 {
    0.3
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct HairLockEntry {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_prim: Option<String>,
    #[serde(default)]
    pub name: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub points: Vec<EyebrowSplinePoint>,
    #[serde(default)]
    pub mirror_enabled: bool,
    #[serde(default = "default_eyebrow_mirror_axis")]
    pub mirror_axis: String,
    #[serde(default = "default_lock_strand_count")]
    pub strand_count: u32,
    #[serde(default = "default_lock_radius")]
    pub lock_radius: f64,
    #[serde(default = "default_lock_tip_taper")]
    pub tip_taper: f64,
    #[serde(default = "default_lock_clump")]
    pub clump: f64,
    #[serde(default = "default_lock_curl_amp")]
    pub curl_amplitude: f64,
    #[serde(default = "default_lock_curl_freq")]
    pub curl_frequency: f64,
    #[serde(default = "default_lock_root_jitter")]
    pub root_jitter: f64,
    #[serde(default)]
    pub braid_enabled: bool,
    #[serde(default = "default_lock_braid_twists")]
    pub braid_twists: f64,
    #[serde(default = "default_lock_root_radius")]
    pub root_radius: f64,
    #[serde(default = "default_lock_tip_radius")]
    pub tip_radius: f64,
    #[serde(default = "default_eyebrow_one")]
    pub width_scale: f64,
    #[serde(default = "default_eyebrow_seed")]
    pub seed: u32,
    #[serde(default = "default_eyebrow_color_root")]
    pub color_root: [f64; 3],
    #[serde(default = "default_eyebrow_color_tip")]
    pub color_tip: [f64; 3],
    #[serde(default = "default_eyebrow_roughness")]
    pub roughness: f64,
}

fn default_lock_strand_count() -> u32 {
    80
}
fn default_lock_radius() -> f64 {
    0.012
}
fn default_lock_tip_taper() -> f64 {
    0.25
}
fn default_lock_clump() -> f64 {
    0.55
}
fn default_lock_curl_amp() -> f64 {
    0.0025
}
fn default_lock_curl_freq() -> f64 {
    2.0
}
fn default_lock_root_jitter() -> f64 {
    0.35
}
fn default_lock_braid_twists() -> f64 {
    6.0
}
fn default_lock_root_radius() -> f64 {
    0.00022
}
fn default_lock_tip_radius() -> f64 {
    0.00006
}

fn default_fur_mode() -> String {
    "generate".into()
}
fn default_fur_density() -> u32 {
    2000
}
fn default_fur_length() -> f64 {
    0.03
}
fn default_fur_length_jitter() -> f64 {
    0.2
}
fn default_fur_segments() -> u32 {
    6
}
fn default_fur_width() -> f64 {
    0.0008
}
fn default_fur_taper() -> f64 {
    0.75
}
fn default_fur_clump_strength() -> f64 {
    0.35
}
fn default_fur_clump_count() -> u32 {
    64
}
fn default_fur_frizz() -> f64 {
    0.1
}
fn default_fur_frizz_freq() -> f64 {
    2.5
}
fn default_fur_bend() -> f64 {
    0.25
}
fn default_fur_seed() -> u32 {
    1
}
fn default_fur_param() -> String {
    "density".into()
}
fn default_fur_channel() -> String {
    "luma".into()
}
fn default_fur_mask_res() -> u32 {
    1024
}
fn default_hair_sim_scale() -> f64 {
    1.0
}
fn default_hair_width_mode() -> String {
    "multiply".into()
}
fn default_hair_width() -> f64 {
    1.0
}
fn default_hair_collider_query() -> String {
    "__none__".into()
}
fn default_hair_sim_mode() -> String {
    "static".into()
}
fn default_hair_settle_steps() -> u32 {
    24
}
fn default_hair_start_frame() -> f64 {
    1.0
}
fn default_hair_end_frame() -> f64 {
    48.0
}
fn default_hair_substeps() -> u32 {
    4
}
fn default_hair_iterations() -> u32 {
    8
}
fn default_hair_stiffness() -> f64 {
    0.95
}
fn default_hair_bend_stiffness() -> f64 {
    0.4
}
fn default_hair_damping() -> f64 {
    0.04
}
fn default_hair_gravity() -> f64 {
    9.81
}
fn default_hair_collision_margin() -> f64 {
    0.005
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CacheEditDelta {
    pub count: usize,
    #[serde(
        default,
        rename = "indicesZB64",
        alias = "indicesZb64",
        skip_serializing_if = "Option::is_none"
    )]
    pub indices_zb64: Option<String>,
    #[serde(rename = "deltasZB64", alias = "deltasZb64")]
    pub deltas_zb64: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CacheEditMask {
    pub count: usize,
    #[serde(rename = "weightsZB64", alias = "weightsZb64")]
    pub weights_zb64: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CacheEditLayer {
    pub id: String,
    pub name: String,
    #[serde(default = "default_true_flag")]
    pub enabled: bool,
    #[serde(default = "default_cache_weight")]
    pub weight: f64,
    #[serde(default = "default_cache_mode")]
    pub mode: String,
    #[serde(default)]
    pub center_frame: f64,
    #[serde(default = "default_cache_fade")]
    pub fade_in: f64,
    #[serde(default = "default_cache_fade")]
    pub fade_out: f64,
    #[serde(default = "default_cache_falloff")]
    pub falloff: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bake_skinning: Option<bool>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub deltas: BTreeMap<String, CacheEditDelta>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AnatomyFitRecord {
    pub version: u32,
    pub fingerprint: String,
    pub payload: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CacheEditSettings {
    #[serde(default)]
    pub target_query: String,
    #[serde(default = "default_hair_collider_query")]
    pub collider_query: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anatomy_collider_query: Option<String>,
    #[serde(default)]
    pub active_layer_id: String,
    #[serde(default)]
    pub temporal_smooth_frames: u32,
    #[serde(default)]
    pub temporal_smooth_strength: f64,
    #[serde(default = "default_cache_cloth_substeps")]
    pub cloth_substeps: u32,
    #[serde(default = "default_cache_cloth_iterations")]
    pub cloth_iterations: u32,
    #[serde(default = "default_cache_cloth_stretch")]
    pub cloth_stretch_stiffness: f64,
    #[serde(default = "default_cache_cloth_bend")]
    pub cloth_bend_stiffness: f64,
    #[serde(default = "default_cache_cloth_damping")]
    pub cloth_damping: f64,
    #[serde(default = "default_hair_gravity")]
    pub cloth_gravity: f64,
    #[serde(default = "default_cache_cloth_margin")]
    pub cloth_collision_margin: f64,
    #[serde(default = "default_cache_cloth_friction")]
    pub cloth_friction: f64,
    #[serde(default = "default_cache_cloth_patch_falloff")]
    pub cloth_drag_pin_falloff: f64,
    #[serde(default = "default_anatomy_gravity")]
    pub anatomy_gravity: f64,
    #[serde(default = "default_anatomy_intensity")]
    pub anatomy_intensity: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ecorche_path: Option<String>,
    #[serde(default)]
    pub ecorche_offset: [f64; 3],
    #[serde(default = "default_ecorche_scale")]
    pub ecorche_scale: [f64; 3],
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub anatomy_fits: BTreeMap<String, AnatomyFitRecord>,
    #[serde(default = "default_cache_sim_scale")]
    pub cloth_sim_scale: f64,
    #[serde(default = "default_cache_cloth_solver")]
    pub cloth_solver: String,
    #[serde(default = "default_cache_cloth_proxy_target")]
    pub cloth_proxy_target: u32,
    #[serde(default)]
    pub sim_enabled: bool,
    #[serde(default = "default_cache_sim_mode")]
    pub sim_mode: String,
    #[serde(default)]
    pub sim_start_frame: f64,
    #[serde(default = "default_cache_sim_end_frame")]
    pub sim_end_frame: f64,
    #[serde(default = "default_cache_sim_fps")]
    pub sim_fps: f64,
    #[serde(default = "default_cache_sim_settle_steps")]
    pub sim_settle_steps: u32,
    #[serde(default = "default_cache_sim_fabric_preset")]
    pub sim_fabric_preset: String,
    #[serde(default = "default_cache_sim_air_drag")]
    pub sim_air_drag: f64,
    #[serde(default)]
    pub sim_wind: [f64; 3],
    #[serde(default = "default_true_flag")]
    pub sim_self_collision: bool,
    #[serde(default = "default_cache_sim_self_thickness")]
    pub sim_self_thickness: f64,
    #[serde(default = "default_true_flag")]
    pub sim_pin_to_collider: bool,
    #[serde(default)]
    pub sim_cache_version: u32,
    #[serde(default = "default_drape_transition_frames")]
    pub drape_transition_frames: u32,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub mask_weights: BTreeMap<String, CacheEditMask>,
    #[serde(default)]
    pub layers: Vec<CacheEditLayer>,
}

fn default_true_flag() -> bool {
    true
}
fn default_drape_transition_frames() -> u32 {
    30
}
fn default_cache_weight() -> f64 {
    1.0
}
fn default_cache_mode() -> String {
    "frameRange".into()
}
fn default_cache_fade() -> f64 {
    8.0
}
fn default_cache_falloff() -> String {
    "smoothstep".into()
}
fn default_cache_cloth_substeps() -> u32 {
    4
}
fn default_cache_cloth_solver() -> String {
    "style3d".into()
}
fn default_cache_cloth_proxy_target() -> u32 {
    4000
}
fn default_cache_cloth_iterations() -> u32 {
    8
}
fn default_cache_cloth_stretch() -> f64 {
    0.95
}
fn default_cache_cloth_bend() -> f64 {
    0.35
}
fn default_cache_cloth_damping() -> f64 {
    0.08
}
fn default_cache_cloth_margin() -> f64 {
    0.004
}
fn default_cache_cloth_friction() -> f64 {
    0.35
}
fn default_cache_cloth_patch_falloff() -> f64 {
    1.4
}

fn default_anatomy_gravity() -> f64 {
    0.65
}

fn default_ecorche_scale() -> [f64; 3] {
    [1.0, 1.0, 1.0]
}

fn default_anatomy_intensity() -> f64 {
    1.0
}
fn default_cache_sim_scale() -> f64 {
    1.0
}
fn default_cache_sim_mode() -> String {
    "animated".into()
}
fn default_cache_sim_end_frame() -> f64 {
    48.0
}
fn default_cache_sim_fps() -> f64 {
    24.0
}
fn default_cache_sim_settle_steps() -> u32 {
    12
}
fn default_cache_sim_fabric_preset() -> String {
    "custom".into()
}
fn default_cache_sim_air_drag() -> f64 {
    0.05
}
fn default_cache_sim_self_thickness() -> f64 {
    0.004
}
fn default_hair_friction() -> f64 {
    0.25
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GarmentSolidifySettings {
    pub thickness_mm: f64,
    pub offset: f64,
    pub edge_mode: GarmentEdgeMode,
    pub rim_segments: u8,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GarmentCacheSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_mesh_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_mesh_paths: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material_path: Option<String>,
    pub start_frame: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transfer_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subdivide: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smooth_normals: Option<bool>,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub enum GarmentEdgeMode {
    Closed,
    Open,
    RimOnly,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct HdriDomeItem {
    pub id: String,
    pub prim_path: String,
    #[serde(default = "default_hdri_dome_mode")]
    pub mode: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub texture_dependency_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intensity: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blur: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub texture_format: Option<String>,
}
fn default_hdri_dome_mode() -> String {
    "override".into()
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct HdriSettings {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub texture_dependency_id: Option<String>,
    #[serde(default = "default_hdri_intensity")]
    pub intensity: f64,
    #[serde(default)]
    pub exposure: f64,
    #[serde(default)]
    pub rotation: f64,
    #[serde(default)]
    pub blur: f64,
    #[serde(default = "default_hdri_color")]
    pub color: [f64; 3],
    #[serde(default = "default_hdri_format")]
    pub texture_format: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub domes: Vec<HdriDomeItem>,
}
fn default_hdri_intensity() -> f64 {
    1.0
}
fn default_hdri_color() -> [f64; 3] {
    [1.0, 1.0, 1.0]
}
fn default_hdri_format() -> String {
    "latlong".into()
}

fn valid_fog_prim_path(path: &str) -> bool {
    path.starts_with('/')
        && path.len() > 1
        && path.split('/').skip(1).all(|part| {
            !part.is_empty()
                && part.chars().enumerate().all(|(i, c)| {
                    c == '_' || c.is_ascii_alphabetic() || (i > 0 && c.is_ascii_digit())
                })
        })
}

fn default_fog_volumetric_mode() -> String {
    "perlin".to_string()
}
fn default_fog_volumetric_density() -> f64 {
    0.25
}
fn default_fog_volumetric_color() -> [f64; 3] {
    [0.85, 0.88, 0.92]
}
fn default_fog_volumetric_anisotropy() -> f64 {
    0.5
}
fn default_fog_volumetric_noise_scale() -> f64 {
    4.0
}
fn default_fog_volumetric_noise_octaves() -> i32 {
    3
}
fn default_fog_volumetric_noise_contrast() -> f64 {
    0.7
}
fn default_fog_volumetric_auto_bounds() -> bool {
    true
}
fn default_fog_volumetric_center() -> [f64; 3] {
    [0.0, 2.0, 0.0]
}
fn default_fog_volumetric_size() -> [f64; 3] {
    [20.0, 10.0, 20.0]
}

fn default_smoke_tendril_count() -> u32 {
    3
}
fn default_smoke_filaments() -> u32 {
    4
}
fn default_smoke_resolution() -> u32 {
    256
}
fn default_smoke_swirl() -> f64 {
    0.65
}
fn default_smoke_thickness() -> f64 {
    0.018
}
fn default_smoke_turbulence() -> f64 {
    0.65
}

fn default_silk_ribbon_width() -> f64 {
    0.13
}
fn default_silk_twist() -> f64 {
    0.8
}
fn default_silk_feather() -> f64 {
    0.28
}
fn default_silk_secondary_color() -> [f64; 3] {
    [0.24, 0.78, 0.82]
}
fn default_silk_secondary_density() -> f64 {
    0.7
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct FogSettings {
    pub enabled: bool,
    pub atmosphere_enabled: bool,
    pub volumes_enabled: bool,
    pub color: [f64; 3],
    pub intensity: f64,
    pub distance_density: f64,
    pub start_distance: f64,
    pub end_distance: f64,
    pub height: f64,
    pub height_density: f64,
    pub height_falloff: f64,
    pub volume_paths: Vec<String>,
    pub volume_auto_bounds: bool,
    pub volume_center: [f64; 3],
    pub volume_size: [f64; 3],
    pub density_scale: f64,
    pub volume_color: [f64; 3],
    pub anisotropy: f64,
    #[serde(default)]
    pub volumetric_enabled: bool,
    #[serde(default = "default_fog_volumetric_mode")]
    pub volumetric_mode: String,
    #[serde(default = "default_fog_volumetric_density")]
    pub volumetric_density: f64,
    #[serde(default = "default_fog_volumetric_color")]
    pub volumetric_color: [f64; 3],
    #[serde(default = "default_fog_volumetric_anisotropy")]
    pub volumetric_anisotropy: f64,
    #[serde(default = "default_fog_volumetric_noise_scale")]
    pub volumetric_noise_scale: f64,
    #[serde(default = "default_fog_volumetric_noise_octaves")]
    pub volumetric_noise_octaves: i32,
    #[serde(default = "default_fog_volumetric_noise_contrast")]
    pub volumetric_noise_contrast: f64,
    #[serde(default)]
    pub volumetric_noise_phase: f64,
    #[serde(default)]
    pub volumetric_billowing: bool,
    #[serde(default = "default_fog_volumetric_auto_bounds")]
    pub volumetric_auto_bounds: bool,
    #[serde(default = "default_fog_volumetric_center")]
    pub volumetric_center: [f64; 3],
    #[serde(default = "default_fog_volumetric_size")]
    pub volumetric_size: [f64; 3],
    #[serde(default = "default_smoke_tendril_count")]
    pub smoke_tendril_count: u32,
    #[serde(default = "default_smoke_filaments")]
    pub smoke_filaments: u32,
    #[serde(default = "default_smoke_resolution")]
    pub smoke_resolution: u32,
    #[serde(default)]
    pub smoke_seed: u32,
    #[serde(default = "default_smoke_swirl")]
    pub smoke_swirl: f64,
    #[serde(default = "default_smoke_thickness")]
    pub smoke_thickness: f64,
    #[serde(default = "default_smoke_turbulence")]
    pub smoke_turbulence: f64,
    #[serde(default = "default_silk_ribbon_width")]
    pub silk_ribbon_width: f64,
    #[serde(default = "default_silk_twist")]
    pub silk_twist: f64,
    #[serde(default = "default_silk_feather")]
    pub silk_feather: f64,
    #[serde(default = "default_silk_secondary_color")]
    pub silk_secondary_color: [f64; 3],
    #[serde(default = "default_silk_secondary_density")]
    pub silk_secondary_density: f64,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PostFxSettings {
    #[serde(default = "default_postfx_tonemap_operator")]
    pub tonemap_operator: String,
    #[serde(default = "default_postfx_tonemap_color_mode")]
    pub tonemap_color_mode: String,
    #[serde(default = "default_postfx_exposure_key")]
    pub exposure_key: f64,
    #[serde(default = "default_postfx_white_scale")]
    pub white_scale: f64,
    #[serde(default = "default_postfx_max_white_luminance")]
    pub max_white_luminance: f64,
    #[serde(default = "default_rgb_one")]
    pub whitepoint: [f64; 3],
    #[serde(default)]
    pub dither: f64,
    #[serde(default = "default_postfx_iray_burn")]
    pub iray_burn_highlights: f64,
    #[serde(default = "default_postfx_iray_crush")]
    pub iray_crush_blacks: f64,
    #[serde(default = "default_one")]
    pub iray_saturation: f64,

    #[serde(default)]
    pub grade_enabled: bool,
    #[serde(default)]
    pub grade_black_point: [f64; 3],
    #[serde(default = "default_rgb_one")]
    pub grade_white_point: [f64; 3],
    #[serde(default)]
    pub grade_lift: [f64; 3],
    #[serde(default = "default_rgb_one")]
    pub grade_gain: [f64; 3],
    #[serde(default = "default_rgb_one")]
    pub grade_multiply: [f64; 3],
    #[serde(default)]
    pub grade_offset: [f64; 3],
    #[serde(default = "default_rgb_one")]
    pub grade_gamma: [f64; 3],
    #[serde(default = "default_rgb_one")]
    pub grade_contrast: [f64; 3],
    #[serde(default = "default_rgb_one")]
    pub grade_saturation: [f64; 3],

    #[serde(default)]
    pub auto_exposure_enabled: bool,
    #[serde(default = "default_postfx_auto_exp_white_point")]
    pub auto_exposure_white_point_scale: f64,
    #[serde(default = "default_postfx_auto_exp_speed")]
    pub auto_exposure_adaptation_speed: f64,
    #[serde(default = "default_postfx_auto_exp_filter")]
    pub auto_exposure_histogram_filter: String,
    #[serde(default = "default_postfx_auto_exp_min_lum")]
    pub auto_exposure_min_luminance: f64,
    #[serde(default = "default_postfx_auto_exp_max_lum")]
    pub auto_exposure_max_luminance: f64,

    #[serde(default)]
    pub bloom_enabled: bool,
    #[serde(default = "default_one")]
    pub bloom_scale: f64,
    #[serde(default)]
    pub bloom_cutoff: f64,
    #[serde(default = "default_half")]
    pub bloom_cutoff_fuzziness: f64,
    #[serde(default)]
    pub bloom_energy_conserving_blend: bool,
    #[serde(default = "default_postfx_bloom_fstop")]
    pub bloom_f_stop: f64,
    #[serde(default = "default_postfx_bloom_focal")]
    pub bloom_focal_length: f64,
    #[serde(default = "default_postfx_bloom_blades")]
    pub bloom_blades: i32,
    #[serde(default)]
    pub bloom_aperture_circular: bool,
    #[serde(default = "default_postfx_bloom_fstop")]
    pub bloom_aperture_rotation: f64,
    #[serde(default = "default_postfx_bloom_aniso")]
    pub bloom_aniso_flare_weight: f64,
    #[serde(default = "default_postfx_bloom_halo")]
    pub bloom_halo_flare_weight: f64,
    #[serde(default = "default_postfx_bloom_iso")]
    pub bloom_isotropic_flare_weight: f64,

    #[serde(default)]
    pub chromab_enabled: bool,
    #[serde(default = "default_postfx_chromab_r")]
    pub chromab_strength_r: f64,
    #[serde(default = "default_postfx_chromab_g")]
    pub chromab_strength_g: f64,
    #[serde(default = "default_postfx_chromab_b")]
    pub chromab_strength_b: f64,
    #[serde(default)]
    pub chromab_use_lanczos: bool,

    #[serde(default)]
    pub vignette_enabled: bool,
    #[serde(default = "default_postfx_vignette_strength")]
    pub vignette_strength: f64,
    #[serde(default = "default_postfx_vignette_size")]
    pub vignette_size: f64,
    #[serde(default)]
    pub film_grain_enabled: bool,
    #[serde(default = "default_postfx_grain_amount")]
    pub film_grain_amount: f64,
    #[serde(default = "default_postfx_grain_size")]
    pub film_grain_size: f64,

    #[serde(default = "default_half")]
    pub sharpness: f64,
}
fn default_postfx_tonemap_operator() -> String {
    "acesApproximation".into()
}
fn default_postfx_tonemap_color_mode() -> String {
    "sRGBLinear".into()
}
fn default_postfx_exposure_key() -> f64 {
    0.25
}
fn default_postfx_white_scale() -> f64 {
    40.2
}
fn default_postfx_max_white_luminance() -> f64 {
    10.0
}
fn default_rgb_one() -> [f64; 3] {
    [1.0, 1.0, 1.0]
}
fn default_half() -> f64 {
    0.5
}
fn default_postfx_iray_burn() -> f64 {
    0.7
}
fn default_postfx_iray_crush() -> f64 {
    0.5
}
fn default_postfx_auto_exp_white_point() -> f64 {
    10.0
}
fn default_postfx_auto_exp_speed() -> f64 {
    3.5
}
fn default_postfx_auto_exp_filter() -> String {
    "median".into()
}
fn default_postfx_auto_exp_min_lum() -> f64 {
    50.0
}
fn default_postfx_auto_exp_max_lum() -> f64 {
    100000.0
}
fn default_postfx_bloom_fstop() -> f64 {
    5.0
}
fn default_postfx_bloom_focal() -> f64 {
    35.0
}
fn default_postfx_bloom_blades() -> i32 {
    5
}
fn default_postfx_bloom_aniso() -> f64 {
    0.6
}
fn default_postfx_bloom_halo() -> f64 {
    0.01
}
fn default_postfx_bloom_iso() -> f64 {
    0.4
}
fn default_postfx_chromab_r() -> f64 {
    -0.055
}
fn default_postfx_chromab_g() -> f64 {
    -0.075
}
fn default_postfx_chromab_b() -> f64 {
    0.015
}
fn default_postfx_vignette_strength() -> f64 {
    0.7
}
fn default_postfx_vignette_size() -> f64 {
    107.0
}
fn default_postfx_grain_amount() -> f64 {
    0.05
}
fn default_postfx_grain_size() -> f64 {
    1.6
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MaterialXRule {
    pub id: String,
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub override_params: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_color_correction: Option<BaseColorCorrection>,
    pub search_type: String,
    pub query: String,
    pub material: MaterialXSettings,
}
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct BaseColorCorrection {
    pub tint: [f64; 3],
    pub exposure: f64,
}
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ProceduralConfig {
    pub r#type: String,
    #[serde(default = "default_space")]
    pub space: String,
    #[serde(default = "default_scale_vec")]
    pub scale: [f64; 2],
    #[serde(default = "default_one")]
    pub amplitude: f64,
    #[serde(default = "default_octaves")]
    pub octaves: i32,
    #[serde(default)]
    pub color1: Option<[f64; 3]>,
    #[serde(default)]
    pub color2: Option<[f64; 3]>,
}
fn default_space() -> String {
    "uv".into()
}
fn default_scale_vec() -> [f64; 2] {
    [1.0, 1.0]
}
fn default_one() -> f64 {
    1.0
}
fn default_octaves() -> i32 {
    3
}

fn deserialize_color_or_default<'de, D>(deserializer: D) -> Result<[f64; 3], D::Error>
where
    D: serde::Deserializer<'de>,
{
    let opt = Option::<[f64; 3]>::deserialize(deserializer)?;
    Ok(opt.unwrap_or([1.0, 1.0, 1.0]))
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MaterialXSettings {
    pub name: String,
    pub base_color: [f64; 3],
    pub metalness: f64,
    pub roughness: f64,
    pub specular: f64,
    pub opacity: f64,
    #[serde(default = "default_one")]
    pub base_weight: f64,
    #[serde(
        default = "default_one_color",
        deserialize_with = "deserialize_color_or_default"
    )]
    pub specular_color: [f64; 3],
    #[serde(default = "default_ior")]
    pub specular_ior: f64,
    #[serde(default)]
    pub transmission: f64,
    #[serde(
        default = "default_one_color",
        deserialize_with = "deserialize_color_or_default"
    )]
    pub transmission_color: [f64; 3],
    #[serde(default)]
    pub emission: f64,
    #[serde(
        default = "default_one_color",
        deserialize_with = "deserialize_color_or_default"
    )]
    pub emission_color: [f64; 3],
    #[serde(default)]
    pub coat: f64,
    #[serde(default = "default_coat_roughness")]
    pub coat_roughness: f64,
    #[serde(
        default = "default_one_color",
        deserialize_with = "deserialize_color_or_default"
    )]
    pub coat_color: [f64; 3],
    #[serde(default)]
    pub sheen: f64,
    #[serde(default = "default_sheen_roughness")]
    pub sheen_roughness: f64,
    #[serde(
        default = "default_one_color",
        deserialize_with = "deserialize_color_or_default"
    )]
    pub sheen_color: [f64; 3],
    #[serde(default)]
    pub subsurface: f64,
    #[serde(
        default = "default_one_color",
        deserialize_with = "deserialize_color_or_default"
    )]
    pub subsurface_color: [f64; 3],
    #[serde(default = "default_one")]
    pub subsurface_scale: f64,
    #[serde(
        default = "default_one_color",
        deserialize_with = "deserialize_color_or_default"
    )]
    pub subsurface_radius: [f64; 3],
    #[serde(default)]
    pub subsurface_anisotropy: f64,

    pub binding_targets: Vec<String>,
    pub base_color_texture_dependency_id: Option<String>,
    pub roughness_texture_dependency_id: Option<String>,
    #[serde(default)]
    pub metallic_texture_dependency_id: Option<String>,
    #[serde(default)]
    pub emission_texture_dependency_id: Option<String>,
    #[serde(default)]
    pub normal_texture_dependency_id: Option<String>,
    #[serde(default)]
    pub opacity_texture_dependency_id: Option<String>,
    #[serde(default)]
    pub transmission_texture_dependency_id: Option<String>,

    #[serde(default)]
    pub procedural_base_color: Option<ProceduralConfig>,
    #[serde(default)]
    pub procedural_roughness: Option<ProceduralConfig>,
    #[serde(default)]
    pub uv_mode: Option<String>,
}
fn default_ior() -> f64 {
    1.5
}
fn default_coat_roughness() -> f64 {
    0.1
}
fn default_sheen_roughness() -> f64 {
    0.3
}
fn default_one_color() -> [f64; 3] {
    [1.0, 1.0, 1.0]
}

impl MaterialXSettings {
    pub fn texture_dependencies(&self) -> Vec<&String> {
        [
            &self.base_color_texture_dependency_id,
            &self.roughness_texture_dependency_id,
            &self.metallic_texture_dependency_id,
            &self.emission_texture_dependency_id,
            &self.normal_texture_dependency_id,
            &self.opacity_texture_dependency_id,
            &self.transmission_texture_dependency_id,
        ]
        .into_iter()
        .flatten()
        .collect()
    }
}

impl Default for MaterialXSettings {
    fn default() -> Self {
        Self {
            name: "OrchFlowMaterial".into(),
            base_color: [0.7, 0.35, 0.15],
            metalness: 0.,
            roughness: 0.4,
            specular: 0.5,
            opacity: 1.,
            base_weight: 1.0,
            specular_color: [1.0, 1.0, 1.0],
            specular_ior: 1.5,
            transmission: 0.0,
            transmission_color: [1.0, 1.0, 1.0],
            emission: 0.0,
            emission_color: [1.0, 1.0, 1.0],
            coat: 0.0,
            coat_roughness: 0.1,
            coat_color: [1.0, 1.0, 1.0],
            sheen: 0.0,
            sheen_roughness: 0.3,
            sheen_color: [1.0, 1.0, 1.0],
            subsurface: 0.0,
            subsurface_color: [1.0, 1.0, 1.0],
            subsurface_scale: 1.0,
            subsurface_radius: [1.0, 1.0, 1.0],
            subsurface_anisotropy: 0.0,
            binding_targets: vec!["*".into()],
            base_color_texture_dependency_id: None,
            roughness_texture_dependency_id: None,
            metallic_texture_dependency_id: None,
            emission_texture_dependency_id: None,
            normal_texture_dependency_id: None,
            opacity_texture_dependency_id: None,
            transmission_texture_dependency_id: None,
            procedural_base_color: None,
            procedural_roughness: None,
            uv_mode: None,
        }
    }
}
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AssetOverride {
    pub original_path: String,
    pub replacement_dependency_id: String,
}
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NativePreparation {
    pub policy: crate::application_profiles::PolicySnapshot,
    pub native_dependency_id: String,
    pub handoff_dependency_id: String,
    pub conversion: CoordinateDraft,
    pub report: serde_json::Value,
}
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NativeImport {
    pub baseline_dependency_id: String,
    pub policy: crate::application_profiles::PolicySnapshot,
    pub native_dependency_id: Option<String>,
    pub handoff_dependency_id: String,
    pub conversion: CoordinateDraft,
    pub report: serde_json::Value,
}
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Reconciliation {
    pub input_dependency_id: String,
    pub layer_dependency_ids: Vec<String>,
    pub graph_revision: String,
}
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LiveAdjustment {
    #[serde(default)]
    pub correspondence: Vec<serde_json::Value>,
    #[serde(default, skip_serializing, rename = "roundTripMs")]
    #[allow(dead_code)]
    pub transport_round_trip_ms: Option<f64>,
    pub revision: String,
    pub layer: String,
    pub edited_dependency_id: String,
    pub baseline_dependency_id: String,
    pub handoff_dependency_id: String,
    pub policy: crate::application_profiles::PolicySnapshot,
    #[serde(default)]
    pub conversion: Option<CoordinateDraft>,
    pub report: serde_json::Value,
    pub guards: serde_json::Value,
    pub file_revisions: Vec<serde_json::Value>,
}
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Publication {
    #[serde(default)]
    pub revision: String,
    #[serde(default)]
    pub reconciliation: Option<Reconciliation>,
    pub dependency_id: String,
    pub edit_layer_dependency_id: String,
    pub edited_dependency_id: String,
    pub baseline_dependency_id: String,
    pub handoff_dependency_id: String,
    pub policy: crate::application_profiles::PolicySnapshot,
    #[serde(default)]
    pub conversion: Option<CoordinateDraft>,
    pub report: serde_json::Value,
    pub source_revisions: Vec<serde_json::Value>,
    pub correspondence: Vec<serde_json::Value>,
}
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Handoff {
    #[serde(default)]
    pub selection: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection_rules: Option<Vec<String>>,
    #[serde(default)]
    pub input_edges: std::collections::BTreeMap<String, String>,
    pub policy: crate::application_profiles::PolicySnapshot,
    pub dependency_id: String,
    pub layer_dependency_ids: Vec<String>,
    pub conversion: CoordinateDraft,
}
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CoordinateDraft {
    pub version: u32,
    pub app: String,
    pub up_axis: String,
    pub meters_per_unit: f64,
    pub scale: f64,
    pub factor: f64,
    pub forward: [[f64; 4]; 4],
    pub inverse: [[f64; 4]; 4],
    pub input_revision: String,
    pub graph_revision: String,
    pub usd_version: String,
}
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct BackgroundParallax {
    pub vertical_fov: f64,
    pub camera_height: f64,
    pub ground_break: f64,
    pub depth_spacing: f64,
    #[serde(default = "default_true", skip_serializing_if = "std::ops::Not::not")]
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub projection_shapes: Vec<BackgroundProjectionItem>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct BackgroundProjectionItem {
    pub id: String,
    pub name: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub shape: BackgroundProjectionShape,
    pub transform: Transform,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(rename_all = "camelCase")]
pub enum BackgroundProjectionShape {
    #[default]
    Box,
    Card,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Transform {
    pub translation: [f64; 3],
    pub rotation: [f64; 3],
    pub scale: [f64; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pivot: Option<[f64; 3]>,
}
fn validate_draft(draft: &CoordinateDraft) -> Result<(), String> {
    if draft.version != 1
        || !["Y", "Z"].contains(&draft.up_axis.as_str())
        || [draft.meters_per_unit, draft.scale, draft.factor]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
        || draft
            .forward
            .iter()
            .chain(draft.inverse.iter())
            .flatten()
            .any(|v| !v.is_finite())
        || draft.graph_revision.len() != 64
        || draft.input_revision.len() != 64
    {
        return Err("Invalid coordinate preparation snapshot".into());
    }
    let f = draft.factor;
    if ((draft.scale / draft.meters_per_unit) - f).abs() > 1e-9 * f {
        return Err("Coordinate factor differs from its recorded units/scale".into());
    }
    let expected = if draft.up_axis == "Y" {
        [
            [f, 0., 0., 0.],
            [0., f, 0., 0.],
            [0., 0., f, 0.],
            [0., 0., 0., 1.],
        ]
    } else {
        [
            [f, 0., 0., 0.],
            [0., 0., f, 0.],
            [0., -f, 0., 0.],
            [0., 0., 0., 1.],
        ]
    };
    for i in 0..4 {
        for j in 0..4 {
            if (draft.forward[i][j] - expected[i][j]).abs() > 1e-9 * f.max(1.) {
                return Err("Coordinate forward matrix differs from recorded convention".into());
            }
            let product: f64 = (0..4)
                .map(|k| draft.forward[i][k] * draft.inverse[k][j])
                .sum();
            if (product - if i == j { 1. } else { 0. }).abs() > 1e-8 {
                return Err("Coordinate return matrix is not the inverse".into());
            }
        }
    }
    Ok(())
}
impl Default for Transform {
    fn default() -> Self {
        Self {
            translation: [0.; 3],
            rotation: [0.; 3],
            scale: [1.; 3],
            pivot: None,
        }
    }
}
#[derive(Serialize, Deserialize)]
pub struct Edge {
    pub id: String,
    pub source: String,
    pub target: String,
    #[serde(flatten)]
    pub ui: HashMap<String, serde_json::Value>,
}
/// Canonicalize existing originals (including junctions/symlinks), otherwise
/// retain a lexical key so missing/offline Windows files still match reliably.
pub fn file_key(path: &str) -> String {
    let resolved = std::fs::canonicalize(path).unwrap_or_else(|_| std::path::PathBuf::from(path));
    let mut text = resolved.to_string_lossy().replace('\\', "/");
    if text.starts_with("//?/UNC/") {
        text = format!("//{}", &text[8..]);
    } else if text.starts_with("//?/") {
        text = text[4..].into();
    }
    let windows = text.as_bytes().get(1) == Some(&b':') || text.starts_with("//");
    let prefix = if text.starts_with("//") {
        "//"
    } else if text.starts_with('/') {
        "/"
    } else {
        ""
    };
    let mut parts: Vec<&str> = Vec::new();
    for part in text.split('/') {
        if part.is_empty() || part == "." {
            continue;
        }
        if part == ".."
            && parts
                .last()
                .is_some_and(|last| *last != ".." && !last.ends_with(':'))
        {
            parts.pop();
        } else {
            parts.push(part);
        }
    }
    let key = format!("{prefix}{}", parts.join("/"));
    if windows { key.to_lowercase() } else { key }
}
impl Project {
    /// Upgrade v1 entirely in memory. Never alter external files or the opened JSON.
    pub fn from_value(mut value: serde_json::Value) -> Result<Self, String> {
        if value.get("applicationProfiles").is_some() {
            return Err("Project-level applicationProfiles are not supported. Use application-level settings and node overrides".into());
        }
        match value.get("version").and_then(|v| v.as_u64()) {
            Some(1) => {
                let mut dependencies = Vec::new();
                let mut links: HashMap<String, String> = HashMap::new();
                let nodes = value
                    .get_mut("nodes")
                    .and_then(|v| v.as_array_mut())
                    .ok_or("Missing nodes")?;
                for node in nodes {
                    let data = node
                        .get_mut("data")
                        .and_then(|v| v.as_object_mut())
                        .ok_or("Missing node data")?;
                    for (old, new, kind) in [
                        ("path", "inputDependencyId", DependencyKind::Usd),
                        (
                            "nativeProject",
                            "nativeProjectDependencyId",
                            DependencyKind::NativeProject,
                        ),
                        (
                            "publishedPath",
                            "publishedDependencyId",
                            DependencyKind::Usd,
                        ),
                    ] {
                        let path = match data.remove(old) {
                            Some(serde_json::Value::String(path)) => path,
                            None if old != "path" => String::new(),
                            _ => return Err(format!("Invalid legacy {old}")),
                        };
                        let id = if path.trim().is_empty() {
                            None
                        } else {
                            let key = file_key(&path);
                            let id = links
                                .entry(key)
                                .or_insert_with(|| {
                                    let id = format!("dep-{}", dependencies.len() + 1);
                                    dependencies.push(Dependency {
                                        id: id.clone(),
                                        kind,
                                        path,
                                        usd_references: Vec::new(),
                                    });
                                    id
                                })
                                .clone();
                            Some(id)
                        };
                        data.insert(
                            new.into(),
                            serde_json::to_value(id).map_err(|e| e.to_string())?,
                        );
                    }
                    data.insert("assetDependencyIds".into(), serde_json::json!([]));
                }
                value["version"] = 2.into();
                value["dependencies"] =
                    serde_json::to_value(dependencies).map_err(|e| e.to_string())?;
            }
            Some(2) => {}
            _ => return Err("Unsupported project version".into()),
        }
        let project: Self = serde_json::from_value(value).map_err(|e| e.to_string())?;
        project.validate()?;
        Ok(project)
    }
    pub fn validate(&self) -> Result<(), String> {
        validate_project_variables(&self.global_variables)?;
        if self.version != 2 {
            return Err("Unsupported project version".into());
        }
        if self.nodes.len() > 10_000
            || self.edges.len() > 50_000
            || self.dependencies.len() > 100_000
        {
            return Err("Project exceeds graph/dependency limits".into());
        }
        let mut dependencies = HashMap::new();
        for dependency in &self.dependencies {
            if dependency.id.is_empty()
                || dependency.path.trim().is_empty()
                || dependencies
                    .insert(dependency.id.as_str(), &dependency.kind)
                    .is_some()
            {
                return Err("Duplicate/empty dependency ID or empty file path".into());
            }
        }
        for dependency in &self.dependencies {
            for reference in &dependency.usd_references {
                if reference.path.trim().is_empty()
                    || !dependencies.contains_key(reference.source_dependency_id.as_str())
                {
                    return Err("Invalid USD dependency provenance".into());
                }
            }
        }
        let check = |id: &str, _kind: &DependencyKind| -> Result<(), String> {
            if !dependencies.contains_key(id) {
                return Err(format!("Missing dependency: {id}"));
            }
            Ok(())
        };
        let mut ids = HashSet::new();
        let mut media_nodes = HashSet::new();
        let mut indegree = HashMap::new();
        let mut outgoing: HashMap<&str, Vec<&str>> = HashMap::new();
        for n in &self.nodes {
            if n.data.blender_scene.as_ref().is_some_and(|scene| {
                scene.trim().is_empty() || scene.len() > 1024 || scene.contains('\0')
            }) {
                return Err("Blender scene must be a non-empty name of at most 1024 bytes".into());
            }
            if n.data
                .blender_geometry_node_object
                .as_ref()
                .is_some_and(|obj| obj.trim().is_empty() || obj.len() > 1024 || obj.contains('\0'))
            {
                return Err(
                    "Blender geometry node object must be a non-empty name of at most 1024 bytes"
                        .into(),
                );
            }
            if std::iter::once(&n.data.transform)
                .chain(n.data.scene_transform.iter())
                .chain(
                    n.data
                        .transform_targets
                        .iter()
                        .flatten()
                        .filter_map(|row| row.transform.as_ref()),
                )
                .flat_map(|transform| {
                    transform
                        .translation
                        .iter()
                        .chain(transform.rotation.iter())
                        .chain(transform.scale.iter())
                        .chain(transform.pivot.iter().flatten())
                })
                .any(|value| !value.is_finite())
            {
                return Err("Transform values must be finite".into());
            }
            if n.data
                .source_variable_overrides
                .iter()
                .any(|(id, value)| id.is_empty() || !value.is_finite())
            {
                return Err(
                    "Source variable overrides require a variable ID and a finite value".into(),
                );
            }
            if n.id.is_empty() || !ids.insert(n.id.as_str()) {
                return Err("Duplicate or empty node ID".into());
            }
            if n.kind != "stage"
                || ![
                    "source",
                    "backgroundPlane",
                    "blender",
                    "substance_painter",
                    "marvelous_designer",
                    "zbrush",
                    "metahuman",
                    "globalskin",
                    "application",
                    "transform",
                    "output",
                    "comfyui",
                    "magi2",
                    "assetOverride",
                    "materialx",
                    "material_bind",
                    "light",
                    "hdri",
                    "postfx",
                    "fog",
                    "hair",
                    "fur",
                    "cache_edit",
                    "camera",
                    "delete",
                    "group",
                    "restructure",
                    "scatter",
                    "instancer",
                    "character",
                    "pose",
                    "animation",
                ]
                .contains(&n.data.operation.as_str())
            {
                return Err("Unknown node type or operation".into());
            }
            if is_media_node(&n.data.operation) {
                media_nodes.insert(n.id.as_str());
            }
            if n.data.operation == "magi2" {
                if let Some(settings) = &n.data.magi_settings {
                    settings.validate()?;
                }
                for id in [
                    &n.data.magi_first_frame_dependency_id,
                    &n.data.magi_last_frame_dependency_id,
                    &n.data.magi_video_dependency_id,
                ]
                .into_iter()
                .flatten()
                {
                    check(id, &DependencyKind::Asset)?;
                }
            }
            if n.data.operation == "comfyui" {
                for id in [
                    &n.data.comfy_workflow_dependency_id,
                    &n.data.comfy_first_frame_dependency_id,
                    &n.data.comfy_last_frame_dependency_id,
                ]
                .into_iter()
                .flatten()
                {
                    check(id, &DependencyKind::Asset)?;
                }
            }
            if !n.data.scale.is_finite()
                || n.data.scale <= 0.0
                || !n.position.x.is_finite()
                || !n.position.y.is_finite()
                || !["preserve", "Y", "-Y", "Z", "-Z", "X", "-X"].contains(&n.data.axis.as_str())
                || !["preserve", "Y", "-Y", "Z", "-Z", "X", "-X"]
                    .contains(&n.data.front_axis.as_str())
            {
                return Err("Invalid axis, scale, or position".into());
            }
            if n.data.operation == "animation" {
                if let Some(settings) = &n.data.animation {
                    validate_animation(settings)?;
                }
            }
            if let Some(id) = &n.data.input_dependency_id {
                check(
                    id,
                    if matches!(n.data.operation.as_str(), "metahuman" | "backgroundPlane") {
                        &DependencyKind::Asset
                    } else {
                        &DependencyKind::Usd
                    },
                )?;
                if n.data.operation == "backgroundPlane" {
                    let image = self.dependencies.iter().find(|d| &d.id == id).unwrap();
                    let extension = std::path::Path::new(&image.path)
                        .extension()
                        .and_then(|ext| ext.to_str())
                        .map(str::to_ascii_lowercase);
                    if image.kind != DependencyKind::Asset
                        || !matches!(extension.as_deref(), Some("png" | "jpg" | "jpeg"))
                    {
                        return Err(
                            "Background Plane requires a PNG or JPEG image registered as an asset"
                                .into(),
                        );
                    }
                }
                if n.data.operation == "metahuman"
                    && dependencies[id.as_str()] != &DependencyKind::Asset
                {
                    return Err("MetaHuman DNA input must be registered as an asset".into());
                }
                if n.data.operation == "metahuman"
                    && !self
                        .dependencies
                        .iter()
                        .find(|d| &d.id == id)
                        .unwrap()
                        .path
                        .to_ascii_lowercase()
                        .ends_with(".dna")
                {
                    return Err("MetaHuman input must be a .dna asset".into());
                }
            }
            if let Some(cache) = &n.data.source_conversion {
                check(&cache.original_dependency_id, &DependencyKind::Usd)?;
                if n.data.operation != "source"
                    || n.data.input_dependency_id.as_ref() == Some(&cache.original_dependency_id)
                    || n.data.input_dependency_id.is_none()
                    || cache.cache_id.is_empty()
                    || cache.cache_id.len() > 128
                    || cache.revision == 0
                    || n.data.source_project_follow_pin
                    || !self.dependencies.iter().any(|dep| {
                        Some(&dep.id) == n.data.input_dependency_id.as_ref()
                            && matches!(
                                std::path::Path::new(&dep.path)
                                    .extension()
                                    .and_then(|ext| ext.to_str())
                                    .map(str::to_ascii_lowercase)
                                    .as_deref(),
                                Some("usd" | "usda" | "usdc")
                            )
                    })
                {
                    return Err("Invalid Source conversion cache".into());
                }
            }
            if n.data.source_project_follow_pin {
                let linked_project = self.dependencies.iter().any(|dep| {
                    n.data.input_dependency_id.as_ref() == Some(&dep.id)
                        && std::path::Path::new(&dep.path)
                            .extension()
                            .and_then(|ext| ext.to_str())
                            .is_some_and(|ext| {
                                matches!(
                                    ext.to_ascii_lowercase().as_str(),
                                    "sublayer" | "orchflow" | "json"
                                )
                            })
                });
                if n.data.operation != "source" || !linked_project {
                    return Err("Following the pin requires a linked project Source".into());
                }
            }
            if let Some(id) = &n.data.metahuman_body_dependency_id {
                check(id, &DependencyKind::Asset)?;
                if dependencies[id.as_str()] != &DependencyKind::Asset {
                    return Err("MetaHuman body DNA input must be registered as an asset".into());
                }
                if !self
                    .dependencies
                    .iter()
                    .find(|d| &d.id == id)
                    .unwrap()
                    .path
                    .to_ascii_lowercase()
                    .ends_with(".dna")
                {
                    return Err("MetaHuman body input must be a .dna asset".into());
                }
            }
            if let Some(id) = &n.data.metahuman_warp_portrait_dependency_id {
                check(id, &DependencyKind::Asset)?;
                if dependencies[id.as_str()] != &DependencyKind::Asset {
                    return Err("MetaHuman warp portrait must be registered as an asset".into());
                }
            }
            if let Some(id) = &n.data.metahuman_head_basecolor_dependency_id {
                check(id, &DependencyKind::Asset)?;
                if dependencies[id.as_str()] != &DependencyKind::Asset {
                    return Err(
                        "MetaHuman head basecolor texture must be registered as an asset".into(),
                    );
                }
            }
            if let Some(settings) = &n.data.background_parallax {
                if n.data.operation != "backgroundPlane"
                    || !(15.0..=100.0).contains(&settings.vertical_fov)
                    || !(0.1..=100.0).contains(&settings.camera_height)
                    || !(0.05..=0.45).contains(&settings.ground_break)
                    || !(0.1..=1000.0).contains(&settings.depth_spacing)
                {
                    return Err("Invalid Background Plane parallax settings".into());
                }
                let mut ids = std::collections::HashSet::new();
                if settings.projection_shapes.len() > 64
                    || settings.projection_shapes.iter().any(|item| {
                        let transform = &item.transform;
                        item.id.is_empty()
                            || item.id.len() > 64
                            || !item
                                .id
                                .bytes()
                                .all(|ch| ch.is_ascii_alphanumeric() || ch == b'_')
                            || !ids.insert(&item.id)
                            || item.name.len() > 256
                            || transform
                                .translation
                                .iter()
                                .chain(&transform.rotation)
                                .chain(transform.pivot.iter().flatten())
                                .any(|value| !value.is_finite())
                            || transform
                                .scale
                                .iter()
                                .any(|value| !value.is_finite() || *value <= 0.0)
                    })
                {
                    return Err("Invalid Background Plane projection shapes".into());
                }
            }
            if n.data.metahuman_lod > 31 {
                return Err("MetaHuman LOD must be between 0 and 31".into());
            }
            if n.data.megascans_lod.is_some_and(|lod| lod > 15) {
                return Err("Megascans LOD must be between 0 and 15".into());
            }
            if let Some(res) = &n.data.megascans_resolution {
                if !["auto", "16K", "8K", "4K", "2K", "1K"].contains(&res.as_str()) {
                    return Err("Megascans resolution must be auto, 16K, 8K, 4K, 2K, or 1K".into());
                }
            }
            if let Some(conv) = &n.data.megascans_normal_convention {
                if !["opengl", "directx"].contains(&conv.as_str()) {
                    return Err("Megascans normal convention must be opengl or directx".into());
                }
            }
            if let Some(id) = &n.data.published_dependency_id {
                check(id, &DependencyKind::Usd)?;
            }
            if let Some(id) = &n.data.native_project_dependency_id {
                check(id, &DependencyKind::NativeProject)?;
            }
            if let Some(id) = &n.data.md_bridge_dependency_id {
                check(id, &DependencyKind::Asset)?;
            }
            if let Some(id) = &n.data.md_handoff_abc_dependency_id {
                check(id, &DependencyKind::Asset)?;
            }
            if let Some(id) = &n.data.md_handoff_obj_dependency_id {
                check(id, &DependencyKind::Asset)?;
            }
            match (
                &n.data.md_garment_cache_dependency_id,
                &n.data.md_garment_cache,
            ) {
                (Some(id), Some(settings)) => {
                    check(id, &DependencyKind::Asset)?;
                    let valid_path = |path: &str| {
                        path.starts_with('/')
                            && !path.ends_with('/')
                            && !path.contains("//")
                            && !path.contains(['.', '{', '}', '[', ']'])
                            && !path.chars().any(char::is_whitespace)
                            && path.len() <= 4096
                    };
                    let valid_selection =
                        match (&settings.target_mesh_path, &settings.target_mesh_paths) {
                            (Some(path), None) => {
                                valid_path(path) && settings.material_path.is_none()
                            }
                            (None, Some(paths)) => {
                                !paths.is_empty()
                                    && paths.len() <= 1000
                                    && paths.iter().all(|path| valid_path(path))
                                    && paths.iter().collect::<HashSet<_>>().len() == paths.len()
                                    && settings.material_path.as_deref().is_none_or(valid_path)
                            }
                            _ => false,
                        };
                    let abc = self.dependencies.iter().any(|dep| {
                        dep.id == *id
                            && std::path::Path::new(&dep.path)
                                .extension()
                                .is_some_and(|extension| extension.eq_ignore_ascii_case("abc"))
                    });
                    let valid_mode = matches!(
                        settings.transfer_mode.as_deref(),
                        None | Some("replace") | Some("wrap")
                    );
                    if n.data.operation != "marvelous_designer"
                        || !abc
                        || !valid_selection
                        || !valid_mode
                        || !settings.start_frame.is_finite()
                        || settings.start_frame.abs() > 1e9
                    {
                        return Err("Invalid Marvelous Designer garment cache settings".into());
                    }
                }
                (None, None) => {}
                _ => {
                    return Err(
                        "Marvelous Designer garment cache needs a file and target mesh".into(),
                    );
                }
            }
            if let Some(settings) = &n.data.md_solidify {
                if n.data.operation != "marvelous_designer"
                    || !(0.0..=1000.0).contains(&settings.thickness_mm)
                    || !(-1.0..=1.0).contains(&settings.offset)
                    || !(1..=8).contains(&settings.rim_segments)
                {
                    return Err("Invalid Marvelous Designer garment solidify settings".into());
                }
            }
            if let Some(id) = &n.data.app_executable_dependency_id {
                check(id, &DependencyKind::Executable)?;
            }
            if n.data
                .application_meters_per_unit
                .is_some_and(|v| !v.is_finite() || v <= 0.0)
            {
                return Err("Application meters per unit must be positive and finite".into());
            }
            let mut scope = HashSet::new();
            if n.data.edit_scope.iter().any(|s| {
                !crate::application_profiles::SCOPES.contains(&s.as_str()) || !scope.insert(s)
            }) {
                return Err("Unknown or duplicate node edit scope".into());
            }
            if let Some(settings) = &n.data.instancer {
                if n.data.operation != "instancer"
                    || !["ground", "free", "x", "y", "z", "custom"]
                        .contains(&settings.movement.as_str())
                    || settings.instances.len() > 100_000
                {
                    return Err("Invalid Instancer settings or instance limit exceeded".into());
                }
                let mut ids = HashSet::new();
                for item in &settings.instances {
                    if item.id.is_empty()
                        || item.id.len() > 128
                        || !item
                            .id
                            .bytes()
                            .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
                        || !ids.insert(&item.id)
                    {
                        return Err("Instancer IDs must be unique and contain only letters, digits, underscores or hyphens".into());
                    }
                    if !item.source_path.starts_with('/')
                        || item.source_path == "/"
                        || item.source_path.split('/').skip(1).any(|part| {
                            part.is_empty()
                                || !part.chars().enumerate().all(|(i, c)| {
                                    c == '_' || c.is_alphabetic() || (i > 0 && c.is_ascii_digit())
                                })
                        })
                    {
                        return Err("Instancer source must be an absolute prim path".into());
                    }
                    if item
                        .transform
                        .translation
                        .iter()
                        .chain(item.transform.rotation.iter())
                        .chain(item.transform.scale.iter())
                        .any(|v| !v.is_finite())
                        || item.transform.scale.iter().any(|v| *v <= 0.0)
                    {
                        return Err(
                            "Instancer transforms must be finite with positive scale".into()
                        );
                    }
                }
            }
            if let Some(scatter) = &n.data.scatter {
                if scatter.count == 0 || scatter.count > 1_000_000 {
                    return Err("Scatter count must be between 1 and 1,000,000".into());
                }
                if !["random", "grid", "circle", "surface"].contains(&scatter.distribution.as_str())
                {
                    return Err(
                        "Scatter distribution must be random, grid, circle, or surface".into(),
                    );
                }
                if !["none", "outward", "inward", "tangent"]
                    .contains(&scatter.circle_align.as_str())
                {
                    return Err(
                        "Scatter circleAlign must be none, outward, inward, or tangent".into(),
                    );
                }
                if !["hsv", "ramp"].contains(&scatter.color_variation_mode.as_str()) {
                    return Err("Scatter colorVariationMode must be hsv or ramp".into());
                }
                let bad_color_var = scatter
                    .color_tint_base
                    .iter()
                    .chain(scatter.color_ramp_a.iter())
                    .chain(scatter.color_ramp_b.iter())
                    .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
                    || !scatter.color_hue_jitter.is_finite()
                    || !(0.0..=180.0).contains(&scatter.color_hue_jitter)
                    || !scatter.color_sat_jitter.is_finite()
                    || !(0.0..=1.0).contains(&scatter.color_sat_jitter)
                    || !scatter.color_val_jitter.is_finite()
                    || !(0.0..=1.0).contains(&scatter.color_val_jitter);
                if bad_color_var {
                    return Err("Invalid scatter color variation parameters".into());
                }
                let bad_scale_vec = (0..3).any(|i| {
                    !scatter.scale_min_vec[i].is_finite()
                        || !scatter.scale_max_vec[i].is_finite()
                        || scatter.scale_min_vec[i] <= 0.0
                        || scatter.scale_max_vec[i] < scatter.scale_min_vec[i]
                });
                let bad_rot_range = match (scatter.rotation_min, scatter.rotation_max) {
                    (Some(rmin), Some(rmax)) => (0..3)
                        .any(|i| !rmin[i].is_finite() || !rmax[i].is_finite() || rmax[i] < rmin[i]),
                    (Some(r), None) | (None, Some(r)) => r.iter().any(|v| !v.is_finite()),
                    (None, None) => false,
                };
                let bad_height = match (scatter.height_min, scatter.height_max) {
                    (Some(hmin), Some(hmax)) => {
                        !hmin.is_finite() || !hmax.is_finite() || hmax < hmin
                    }
                    (Some(h), None) | (None, Some(h)) => !h.is_finite(),
                    (None, None) => false,
                };
                if scatter.area_size.iter().any(|v| !v.is_finite() || *v < 0.0)
                    || scatter.area_offset.iter().any(|v| !v.is_finite())
                    || !scatter.grid_jitter.is_finite()
                    || !(0.0..=1.0).contains(&scatter.grid_jitter)
                    || !scatter.inner_radius_ratio.is_finite()
                    || !(0.0..=1.0).contains(&scatter.inner_radius_ratio)
                    || !scatter.scale_min.is_finite()
                    || !scatter.scale_max.is_finite()
                    || scatter.scale_min <= 0.0
                    || scatter.scale_max < scatter.scale_min
                    || bad_scale_vec
                    || scatter.rotation_offset.iter().any(|v| !v.is_finite())
                    || bad_rot_range
                    || !scatter.surface_offset.is_finite()
                    || !scatter.align_strength.is_finite()
                    || !(0.0..=1.0).contains(&scatter.align_strength)
                    || !scatter.min_slope_deg.is_finite()
                    || !(0.0..=180.0).contains(&scatter.min_slope_deg)
                    || !scatter.max_slope_deg.is_finite()
                    || !(0.0..=180.0).contains(&scatter.max_slope_deg)
                    || scatter.max_slope_deg < scatter.min_slope_deg
                    || bad_height
                    || !scatter.min_spacing.is_finite()
                    || scatter.min_spacing < 0.0
                {
                    return Err(
                        "Invalid scatter area, slope, height, spacing, rotation, or scale bounds"
                            .into(),
                    );
                }
                if scatter.prototypes.len() > 1000
                    || scatter
                        .prototypes
                        .iter()
                        .any(|p| p.id.trim().is_empty() || !p.weight.is_finite() || p.weight < 0.0)
                {
                    return Err("Invalid scatter prototype list".into());
                }
            }
            if let Some(group_name) = &n.data.group_name {
                if group_name.len() > 128 {
                    return Err("Group name must be 128 characters or fewer".into());
                }
            }
            if let Some(group_mode) = &n.data.group_mode {
                if !matches!(group_mode.as_str(), "reparent" | "merge") {
                    return Err("Group mode must be 'reparent' or 'merge'".into());
                }
            }
            if matches!(
                n.data.operation.as_str(),
                "application" | "substance_painter" | "marvelous_designer"
            ) && n.data.published_dependency_id.is_some()
                && n.data.publication.is_none()
            {
                return Err(
                    "Application output must be a reviewed publication, not a raw export link"
                        .into(),
                );
            }
            if let Some(policy) = &n.data.publication_policy {
                policy.validate()?;
            }
            if let Some(live) = &n.data.live_adjustment {
                if !matches!(
                    n.data.operation.as_str(),
                    "application" | "substance_painter" | "marvelous_designer"
                ) || live.revision.is_empty()
                    || !live.layer.starts_with("#usda")
                {
                    return Err("Invalid live adjustment".into());
                }
                let is_sp = live.revision.starts_with("sp-");
                check(&live.edited_dependency_id, &DependencyKind::Usd)?;
                for id in [&live.baseline_dependency_id, &live.handoff_dependency_id] {
                    if !is_sp || !id.is_empty() {
                        check(id, &DependencyKind::Usd)?;
                    }
                }
                live.policy.validate()?;
                if let Some(conv) = &live.conversion {
                    validate_draft(conv)?;
                }
            }
            if let Some(publication) = &n.data.publication {
                if let Some(reconciliation) = &publication.reconciliation {
                    check(&reconciliation.input_dependency_id, &DependencyKind::Usd)?;
                    for id in &reconciliation.layer_dependency_ids {
                        check(id, &DependencyKind::Usd)?;
                    }
                    if reconciliation.graph_revision.len() != 64
                        || !reconciliation
                            .graph_revision
                            .bytes()
                            .all(|b| b.is_ascii_hexdigit())
                    {
                        return Err("Invalid reconciled graph revision".into());
                    }
                }
                publication.policy.validate()?;
                if let Some(conv) = &publication.conversion {
                    validate_draft(conv)?;
                }
                for id in [
                    &publication.dependency_id,
                    &publication.edit_layer_dependency_id,
                    &publication.edited_dependency_id,
                    &publication.baseline_dependency_id,
                    &publication.handoff_dependency_id,
                ] {
                    check(id, &DependencyKind::Usd)?;
                }
                if n.data.published_dependency_id.as_ref() != Some(&publication.dependency_id) {
                    return Err("Publication output link differs from validated output".into());
                }
            }
            if let Some(import) = &n.data.native_import {
                check(&import.baseline_dependency_id, &DependencyKind::Usd)?;
                import.policy.validate()?;
                check(
                    import
                        .native_dependency_id
                        .as_deref()
                        .ok_or("Native import requires a native project")?,
                    &DependencyKind::NativeProject,
                )?;
                check(&import.handoff_dependency_id, &DependencyKind::Usd)?;
                validate_draft(&import.conversion)?;
                if import
                    .report
                    .get("adapterVersion")
                    .and_then(serde_json::Value::as_u64)
                    != Some(2)
                    || import
                        .report
                        .get("blenderVersion")
                        .and_then(serde_json::Value::as_str)
                        .is_none()
                {
                    return Err("Invalid native import provenance".into());
                }
            }
            if let Some(prep) = &n.data.native_preparation {
                check(&prep.native_dependency_id, &DependencyKind::NativeProject)?;
                check(&prep.handoff_dependency_id, &DependencyKind::Usd)?;
                prep.policy.validate()?;
                validate_draft(&prep.conversion)?;
            }
            if let Some(baseline) = &n.data.manual_baseline {
                check(&baseline.baseline_dependency_id, &DependencyKind::Usd)?;
                if let Some(id) = &baseline.native_dependency_id {
                    check(id, &DependencyKind::NativeProject)?;
                }
                check(&baseline.handoff_dependency_id, &DependencyKind::Usd)?;
                baseline.policy.validate()?;
                validate_draft(&baseline.conversion)?;
                if baseline
                    .report
                    .get("origin")
                    .and_then(serde_json::Value::as_str)
                    != Some("manual")
                    || baseline
                        .report
                        .get("baselineDigest")
                        .and_then(serde_json::Value::as_str)
                        .is_none_or(|s| s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()))
                {
                    return Err("Invalid manual baseline record".into());
                }
            }
            if let Some(handoff) = &n.data.handoff {
                handoff.policy.validate()?;
                check(&handoff.dependency_id, &DependencyKind::Usd)?;
                for id in &handoff.layer_dependency_ids {
                    check(id, &DependencyKind::Usd)?;
                }
                validate_draft(&handoff.conversion)?;
            }
            if let Some(draft) = &n.data.coordinate_draft {
                validate_draft(draft)?;
            }
            let exact_handoff_path = |p: &str| {
                p.starts_with('/') && p != "/" && p.len() <= 4096 && !p.contains(['*', '?'])
            };
            for selection in [
                n.data.handoff_selection.as_ref(),
                n.data
                    .handoff
                    .as_ref()
                    .and_then(|h| h.selection_rules.as_ref()),
            ]
            .into_iter()
            .flatten()
            {
                if selection.len() > 1000
                    || selection.iter().any(|p| {
                        !exact_handoff_path(p)
                            && !(p.contains(['*', '?'])
                                && p.len() <= 512
                                && !p.chars().any(char::is_whitespace))
                    })
                {
                    return Err("Invalid handoff object selection".into());
                }
            }
            if let Some(selection) = n.data.handoff.as_ref().and_then(|h| h.selection.as_ref()) {
                if selection.len() > 1000 || selection.iter().any(|p| !exact_handoff_path(p)) {
                    return Err("Invalid resolved handoff object selection".into());
                }
            }
            if n.data.delete_paths.len() > 1000
                || n.data.delete_paths.iter().any(|p| {
                    let target = p.trim();
                    if target.starts_with('/') && !target.contains('*') && !target.ends_with('$') {
                        target.ends_with('/')
                            || target.contains("//")
                            || target.contains(['.', '{', '}', '[', ']'])
                            || target.chars().any(char::is_whitespace)
                            || target.chars().count() > 4096
                    } else {
                        target.is_empty() || target.chars().count() > 512
                    }
                })
            {
                return Err(
                    "Delete targets must be absolute USD prim paths or search patterns".into(),
                );
            }
            if let Some(rules) = &n.data.restructure_rules {
                if rules.len() > 512 {
                    return Err("Restructure supports up to 512 rules".into());
                }
                for r in rules {
                    if r.id.is_empty()
                        || r.source_query.len() > 512
                        || !matches!(r.container_type.as_str(), "Scope" | "Xform")
                    {
                        return Err("Invalid Restructure rule".into());
                    }
                    let tp = r.target_parent.trim();
                    if !tp.is_empty()
                        && (!tp.starts_with('/')
                            || tp.contains("//")
                            || tp.contains(['.', '{', '}', '[', ']']))
                    {
                        return Err(
                            "Restructure targetParent must be an absolute USD prim path".into()
                        );
                    }
                }
            }
            if n.data.source_pass_through.is_some() && n.data.operation != "source" {
                return Err("Input pass-through is a Source node setting".into());
            }
            if let Some(rules) = &n.data.source_replacements {
                let mut ids = HashSet::new();
                if n.data.operation != "source"
                    || rules.len() > 256
                    || rules.iter().any(|rule| {
                        rule.id.is_empty()
                            || rule.id.len() > 128
                            || !ids.insert(&rule.id)
                            || [&rule.source, &rule.target].iter().any(|selector| {
                                let value = selector.value.trim();
                                match selector.mode.as_str() {
                                    "pattern" => value.len() > 512,
                                    "prim" => {
                                        value.len() > 4096
                                            || (!value.is_empty()
                                                && (!value.starts_with('/')
                                                    || value.ends_with('/')
                                                    || value.contains("//")
                                                    || value
                                                        .contains(['.', '{', '}', '[', ']', '*'])
                                                    || value.chars().any(char::is_whitespace)))
                                    }
                                    _ => true,
                                }
                            })
                    })
                {
                    return Err("Invalid Source replacement rule".into());
                }
            }
            if let Some(gs) = &n.data.global_skin {
                if !matches!(gs.slot.as_str(), "auto" | "head" | "body")
                    || !(1..=5).contains(&gs.skin_tone)
                    || !(1..=4).contains(&gs.pore_preset)
                    || gs.eyeliner_style > 2
                    || gs.plugin_folder.len() > 1024
                    || gs.target_query.len() > 16384
                    || gs.head_target_query.len() > 16384
                    || gs.body_target_query.len() > 16384
                    || ![
                        gs.ao_strength,
                        gs.pore_strength,
                        gs.micro_pore_strength,
                        gs.micro_pore_scale,
                        gs.freckles_strength,
                        gs.acne_strength,
                        gs.blemish_strength,
                        gs.veins_strength,
                        gs.vitiligo_strength,
                        gs.makeup_strength,
                        gs.lip_strength,
                        gs.eyeliner_strength,
                        gs.roughness,
                        gs.specular,
                        gs.specular_ior,
                        gs.coat,
                        gs.coat_roughness,
                        gs.subsurface,
                        gs.subsurface_scale,
                    ]
                    .iter()
                    .all(|v| v.is_finite())
                {
                    return Err("Invalid GlobalSkin node settings".into());
                }
            }
            if let Some(pose) = &n.data.pose {
                let mut entry_ids = HashSet::new();
                let mut mapping_ids = HashSet::new();
                if pose.entries.len() > 128
                    || pose.entries.iter().any(|e| {
                        e.id.is_empty()
                            || !entry_ids.insert(&e.id)
                            || e.name.len() > 256
                            || !["pose", "clip"].contains(&e.mode.as_str())
                            || !e.pose_time.is_finite()
                            || (e.joints.is_none() && !e.animation_path.starts_with('/'))
                            || e.animation_path.len() > 4096
                    })
                    || pose.mappings.len() > 128
                    || pose.mappings.iter().any(|m| {
                        m.id.is_empty()
                            || !mapping_ids.insert(&m.id)
                            || m.skeleton_path.len() > 4096
                            || !m.skeleton_path.starts_with('/')
                            || m.entry_id
                                .as_ref()
                                .is_some_and(|id| !pose.entries.iter().any(|e| &e.id == id))
                    })
                {
                    return Err("Invalid Pose library or active entry".into());
                }
                for row in &pose.mappings {
                    if let Some(retarget) = &row.retarget {
                        if !retarget.valid()
                            || !pose.entries.iter().any(|entry| {
                                Some(&entry.id) == row.entry_id.as_ref() && entry.bvh.is_some()
                            })
                        {
                            return Err("Invalid BVH retarget mapping".into());
                        }
                    }
                }
                for entry in &pose.entries {
                    if let Some(joints) = &entry.joints {
                        let mut names = HashSet::new();
                        if entry.blend_shapes.len() != entry.blend_shape_weights.len()
                            || entry.blend_shape_weights.iter().any(|v| !v.is_finite())
                            || entry.facial_controls.as_ref().is_some_and(|fc| {
                                fc.len() > 2048
                                    || fc.iter().any(|(k, v)| {
                                        k.is_empty()
                                            || k.len() > 256
                                            || !v.is_finite()
                                            || !(-1.0..=1.0).contains(v)
                                    })
                            })
                            || entry.mode != "pose"
                            || entry.dependency_id.is_some()
                            || joints.is_empty()
                            || joints.len() > 20000
                            || joints.iter().any(|j| {
                                j.name.is_empty()
                                    || !names.insert(&j.name)
                                    || j.translation
                                        .iter()
                                        .chain(j.rotation.iter())
                                        .chain(j.scale.iter())
                                        .chain(j.rotation_offset.iter())
                                        .chain(j.translation_offset.iter())
                                        .any(|v| !v.is_finite())
                                    || j.rotation.iter().map(|v| v * v).sum::<f64>() < 1e-12
                            })
                        {
                            return Err("Invalid authored Pose joints".into());
                        }
                    }
                }
                for entry in &pose.entries {
                    if let Some(bvh) = &entry.bvh {
                        let axes = ["X", "Y", "Z", "-X", "-Y", "-Z"];
                        if entry.joints.is_some()
                            || entry.dependency_id.is_some()
                            || !entry.blend_shapes.is_empty()
                            || !entry.blend_shape_weights.is_empty()
                            || !bvh.meters_per_unit.is_finite()
                            || !(1e-9..=1000.0).contains(&bvh.meters_per_unit)
                            || !axes.contains(&bvh.up_axis.as_str())
                            || !axes.contains(&bvh.forward_axis.as_str())
                            || bvh.up_axis.trim_start_matches('-')
                                == bvh.forward_axis.trim_start_matches('-')
                            || bvh.reference_frame.is_some_and(|frame| frame >= 10_000)
                            || entry.pose_time < 0.0
                            || entry.pose_time >= 10_000.0
                            || entry.pose_time.fract() != 0.0
                        {
                            return Err("Invalid BVH source, axes, units or frame index".into());
                        }
                    } else if let Some(id) = &entry.dependency_id {
                        check(id, &DependencyKind::Usd)?;
                    }
                }
            }
            if n.data.operation == "character" {
                if let Some(ch) = &n.data.character {
                    let mut anim_ids = HashSet::new();
                    if ch.animation_overrides.len() > 64
                        || ch.animation_overrides.iter().any(|r| {
                            r.id.is_empty()
                                || !anim_ids.insert(&r.id)
                                || !["pose", "clip"].contains(&r.mode.as_str())
                                || !r.pose_time.is_finite()
                        })
                    {
                        return Err("Invalid character animation overrides".into());
                    }
                    let mut ja_ids = HashSet::new();
                    if ch.joint_attachments.len() > 256
                        || ch.joint_attachments.iter().any(|r| {
                            let forward = r.forward_axis.as_deref().unwrap_or("Z");
                            let up = r.up_axis.as_deref().unwrap_or("Y");
                            let axes = ["X", "-X", "Y", "-Y", "Z", "-Z"];
                            r.id.is_empty()
                                || !ja_ids.insert(&r.id)
                                || r.target_query.len() > 512
                                || !axes.contains(&forward)
                                || !axes.contains(&up)
                                || forward.trim_start_matches('-') == up.trim_start_matches('-')
                                || r.offset_translation.iter().any(|v| !v.is_finite())
                                || r.offset_rotation.iter().any(|v| !v.is_finite())
                                || r.offset_scale.iter().any(|v| !v.is_finite() || *v == 0.0)
                                || r.offset_pivot
                                    .map(|p| p.iter().any(|v| !v.is_finite()))
                                    .unwrap_or(false)
                        })
                    {
                        return Err("Invalid character joint attachment rules".into());
                    }
                    let mut clothing_ids = HashSet::new();
                    let mut clothing_paths = HashSet::new();
                    let mut clothing_patterns = HashSet::new();
                    let prim_path = |path: &str| {
                        path.len() <= 4096
                            && path.starts_with('/')
                            && path[1..].split('/').all(|part| {
                                !part.is_empty()
                                    && part.chars().all(|c| c == '_' || c.is_alphanumeric())
                            })
                    };
                    if (!ch.clothing_body_path.is_empty() && !prim_path(&ch.clothing_body_path))
                        || ch.skinned_clothing.len() > 256
                        || ch.skinned_clothing.iter().any(|row| {
                            row.id.is_empty()
                                || !clothing_ids.insert(&row.id)
                                || (!row.prim_path.is_empty()
                                    && (!prim_path(&row.prim_path)
                                        || !clothing_paths.insert(&row.prim_path)))
                                || row.mesh_pattern.as_ref().is_some_and(|pattern| {
                                    !row.prim_path.is_empty()
                                        || pattern.len() > 512
                                        || (!pattern.trim().is_empty()
                                            && !clothing_patterns.insert(pattern.trim()))
                                })
                                || !row.transfer_frame.map_or(true, f64::is_finite)
                                || !row
                                    .transfer_mode
                                    .as_deref()
                                    .map_or(true, |m| matches!(m, "voxelHeat" | "surface"))
                                || (row.transfer_weights
                                    && ((row.prim_path.is_empty()
                                        && row
                                            .mesh_pattern
                                            .as_ref()
                                            .is_none_or(|p| p.trim().is_empty()))
                                        || ch.clothing_body_path.is_empty()
                                        || row.prim_path == ch.clothing_body_path))
                        })
                    {
                        return Err(
                            "Invalid Character clothing assignment or body mesh path".into()
                        );
                    }
                    let mut sm_ids = HashSet::new();
                    if ch.skeleton_merges.len() > 256
                        || ch.skeleton_merges.iter().any(|r| {
                            r.id.is_empty()
                                || !sm_ids.insert(&r.id)
                                || r.base_skeleton_path.len() > 512
                                || r.attached_skeleton_path.len() > 512
                                || (!r.base_skeleton_path.trim().is_empty()
                                    && r.base_skeleton_path.trim()
                                        == r.attached_skeleton_path.trim())
                        })
                    {
                        return Err("Invalid character skeleton merge rules".into());
                    }
                    let mut sb_ids = HashSet::new();
                    if ch.skeleton_bindings.len() > 256
                        || ch.skeleton_bindings.iter().any(|r| {
                            r.id.is_empty() || !sb_ids.insert(&r.id) || r.target_query.len() > 512
                        })
                    {
                        return Err("Invalid character skeleton binding rules".into());
                    }
                    let mut cc_ids = HashSet::new();
                    if ch.cloth_caches.len() > 256 {
                        return Err("Too many character cloth cache entries".into());
                    }
                    for cc in &ch.cloth_caches {
                        if cc.id.is_empty()
                            || !cc_ids.insert(&cc.id)
                            || !cc.scale.is_finite()
                            || cc.scale <= 0.0
                            || !cc.time_offset.is_finite()
                            || !["preserve", "Y", "-Y", "Z", "-Z", "X", "-X"]
                                .contains(&cc.axis.as_str())
                            || !["preserve", "Y", "-Y", "Z", "-Z", "X", "-X"]
                                .contains(&cc.front_axis.as_str())
                        {
                            return Err("Invalid character cloth cache settings".into());
                        }
                        if let Some(did) = &cc.dependency_id {
                            if !did.is_empty() {
                                check(did, &DependencyKind::Usd)?;
                            }
                        }
                    }
                    let mut hg_ids = HashSet::new();
                    if ch.head_grooms.len() > 256 {
                        return Err("Too many character head groom entries".into());
                    }
                    for hg in &ch.head_grooms {
                        if hg.id.is_empty()
                            || !hg_ids.insert(&hg.id)
                            || !["file", "upstream"].contains(&hg.source_mode.as_str())
                            || !["joint", "surface"].contains(&hg.attach_mode.as_str())
                            || hg.target_query.len() > 512
                            || hg.head_mesh_path.len() > 512
                            || !hg.scale.is_finite()
                            || hg.scale <= 0.0
                            || !["preserve", "Y", "-Y", "Z", "-Z", "X", "-X"]
                                .contains(&hg.axis.as_str())
                            || !["preserve", "Y", "-Y", "Z", "-Z", "X", "-X"]
                                .contains(&hg.front_axis.as_str())
                            || hg.offset_translation.iter().any(|v| !v.is_finite())
                            || hg.offset_rotation.iter().any(|v| !v.is_finite())
                            || hg.offset_scale.iter().any(|v| !v.is_finite() || *v == 0.0)
                        {
                            return Err("Invalid character head groom settings".into());
                        }
                        if hg.source_mode == "file" {
                            if let Some(did) = &hg.dependency_id {
                                if !did.is_empty() {
                                    check(did, &DependencyKind::Usd)?;
                                }
                            }
                        }
                    }
                }
            }
            if n.data.operation == "material_bind" {
                let mut rule_ids = HashSet::new();
                if let Some(rules) = &n.data.material_bindings {
                    if rules.len() > 256
                        || rules.iter().any(|r| {
                            r.id.is_empty()
                                || !rule_ids.insert(&r.id)
                                || r.target_query.trim().is_empty()
                                || r.target_query.len() > 512
                                || r.material_path.trim().is_empty()
                                || !r.material_path.starts_with('/')
                                || r.shader_inputs.len() > 64
                                || r.shader_inputs.iter().any(|(name, value)| {
                                    name.is_empty() || name.len() > 128
                                        || !name.bytes().enumerate().all(|(i, b)| b == b'_' || b.is_ascii_alphabetic() || (i > 0 && b.is_ascii_digit()))
                                        || matches!(value, MaterialShaderInputValue::Float(v) if !v.is_finite() || v.abs() > f32::MAX as f64)
                                })
                                || !["strongerThanDescendants", "weakerThanDescendants"]
                                    .contains(&r.strength.as_str())
                        })
                    {
                        return Err("Invalid material binding rules".into());
                    }
                }
            }
            if n.data.operation == "hdri" {
                if let Some(h) = &n.data.hdri {
                    if let Some(tid) = &h.texture_dependency_id {
                        if !tid.is_empty() {
                            check(tid, &DependencyKind::Asset)?;
                        }
                    }
                    if !h.intensity.is_finite()
                        || h.intensity < 0.0
                        || !h.exposure.is_finite()
                        || !h.rotation.is_finite()
                        || !h.blur.is_finite()
                        || h.blur < 0.0
                        || h.blur > 1.0
                        || h.color.iter().any(|v| !v.is_finite() || *v < 0.0)
                        || !["latlong", "automatic", "angular", "mirroredBall"]
                            .contains(&h.texture_format.as_str())
                    {
                        return Err("Invalid HDRI settings".into());
                    }
                    let mut dome_ids = HashSet::new();
                    for d in &h.domes {
                        if let Some(tid) = &d.texture_dependency_id {
                            if !tid.is_empty() {
                                check(tid, &DependencyKind::Asset)?;
                            }
                        }
                        if d.id.trim().is_empty()
                            || !dome_ids.insert(&d.id)
                            || d.prim_path.trim().is_empty()
                            || !d.prim_path.starts_with('/')
                            || !["override", "create"].contains(&d.mode.as_str())
                            || d.intensity.map_or(false, |v| !v.is_finite() || v < 0.0)
                            || d.exposure.map_or(false, |v| !v.is_finite())
                            || d.rotation.map_or(false, |v| !v.is_finite())
                            || d.blur
                                .map_or(false, |v| !v.is_finite() || v < 0.0 || v > 1.0)
                            || d.color
                                .map_or(false, |c| c.iter().any(|v| !v.is_finite() || *v < 0.0))
                            || d.texture_format.as_ref().map_or(false, |f| {
                                !["latlong", "automatic", "angular", "mirroredBall"]
                                    .contains(&f.as_str())
                            })
                        {
                            return Err("Invalid HDRI dome settings".into());
                        }
                    }
                }
            }
            if let Some(f) = &n.data.fog {
                if ![
                    f.intensity,
                    f.distance_density,
                    f.start_distance,
                    f.end_distance,
                    f.height_density,
                    f.height_falloff,
                    f.density_scale,
                    f.volumetric_density,
                ]
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0 && *v <= 1e12)
                    || !f.height.is_finite()
                    || f.height.abs() > 1e12
                    || f.end_distance <= f.start_distance
                    || !f.anisotropy.is_finite()
                    || f.anisotropy.abs() > 0.99
                    || !matches!(
                        f.volumetric_mode.as_str(),
                        "uniform" | "perlin" | "worley" | "wisps" | "tendrils" | "silk"
                    )
                    || !(1..=12).contains(&f.smoke_tendril_count)
                    || f.smoke_filaments > 8
                    || !matches!(f.smoke_resolution, 64 | 128 | 256 | 512)
                    || f.smoke_seed > 2147483647
                    || !(-3.0..=3.0).contains(&f.smoke_swirl)
                    || !(0.005..=0.12).contains(&f.smoke_thickness)
                    || !(0.0..=1.0).contains(&f.smoke_turbulence)
                    || !(0.025..=0.24).contains(&f.silk_ribbon_width)
                    || !(-3.0..=3.0).contains(&f.silk_twist)
                    || !(0.05..=1.0).contains(&f.silk_feather)
                    || !(0.0..=2.0).contains(&f.silk_secondary_density)
                    || !f.volumetric_anisotropy.is_finite()
                    || f.volumetric_anisotropy.abs() > 0.99
                    || !f.volumetric_noise_scale.is_finite()
                    || f.volumetric_noise_scale <= 0.0
                    || f.volumetric_noise_scale > 1e12
                    || !(1..=6).contains(&f.volumetric_noise_octaves)
                    || !f.volumetric_noise_contrast.is_finite()
                    || !(0.0..=1.0).contains(&f.volumetric_noise_contrast)
                    || !f.volumetric_noise_phase.is_finite()
                    || f.volumetric_noise_phase.abs() > 1e12
                    || !f
                        .color
                        .iter()
                        .chain(f.volume_color.iter())
                        .chain(f.volumetric_color.iter())
                        .chain(f.silk_secondary_color.iter())
                        .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
                    || !f
                        .volume_center
                        .iter()
                        .chain(f.volumetric_center.iter())
                        .all(|v| v.is_finite() && v.abs() <= 1e12)
                    || !f
                        .volume_size
                        .iter()
                        .chain(f.volumetric_size.iter())
                        .all(|v| v.is_finite() && *v > 0.0 && *v <= 1e12)
                    || f.volume_paths.len() > 10000
                    || f.volume_paths.iter().any(|p| !valid_fog_prim_path(p))
                {
                    return Err("Invalid Fog settings: check distances, density, color, anisotropy and volume prim paths".into());
                }
            }
            if n.data.operation == "postfx" {
                if let Some(p) = &n.data.post_fx {
                    let valid_ops = [
                        "raw",
                        "none",
                        "reinhard",
                        "modifiedReinhard",
                        "hejiHableAlu",
                        "hableUc2",
                        "acesApproximation",
                        "iray",
                    ];
                    let valid_color_modes = ["sRGBLinear", "ACEScg"];
                    let valid_filters = ["median", "average"];
                    let scalars = [
                        p.exposure_key,
                        p.white_scale,
                        p.max_white_luminance,
                        p.dither,
                        p.iray_burn_highlights,
                        p.iray_crush_blacks,
                        p.iray_saturation,
                        p.auto_exposure_white_point_scale,
                        p.auto_exposure_adaptation_speed,
                        p.auto_exposure_min_luminance,
                        p.auto_exposure_max_luminance,
                        p.bloom_scale,
                        p.bloom_cutoff,
                        p.bloom_cutoff_fuzziness,
                        p.bloom_f_stop,
                        p.bloom_focal_length,
                        p.bloom_aperture_rotation,
                        p.bloom_aniso_flare_weight,
                        p.bloom_halo_flare_weight,
                        p.bloom_isotropic_flare_weight,
                        p.chromab_strength_r,
                        p.chromab_strength_g,
                        p.chromab_strength_b,
                        p.vignette_strength,
                        p.vignette_size,
                        p.film_grain_amount,
                        p.film_grain_size,
                        p.sharpness,
                    ];
                    let vectors = [
                        &p.whitepoint,
                        &p.grade_black_point,
                        &p.grade_white_point,
                        &p.grade_lift,
                        &p.grade_gain,
                        &p.grade_multiply,
                        &p.grade_offset,
                        &p.grade_gamma,
                        &p.grade_contrast,
                        &p.grade_saturation,
                    ];
                    if !valid_ops.contains(&p.tonemap_operator.as_str())
                        || !valid_color_modes.contains(&p.tonemap_color_mode.as_str())
                        || !valid_filters.contains(&p.auto_exposure_histogram_filter.as_str())
                        || scalars.iter().any(|v| !v.is_finite())
                        || vectors.iter().any(|vec| vec.iter().any(|v| !v.is_finite()))
                        || p.bloom_blades < 3
                        || p.bloom_blades > 16
                    {
                        return Err("Invalid PostFX settings".into());
                    }
                }
            }
            if n.data.operation == "cache_edit" {
                if let Some(ce) = &n.data.cache_edit {
                    if ce.anatomy_fits.iter().any(|(path, fit)| {
                        !path.starts_with('/')
                            || fit.version == 0
                            || fit.fingerprint.len() != 64
                            || !fit.fingerprint.bytes().all(|c| c.is_ascii_hexdigit())
                            || fit.payload.is_empty()
                            || fit.payload.len() > 256 * 1024 * 1024
                    }) {
                        return Err("Invalid saved anatomy fit record".into());
                    }
                    if ce.temporal_smooth_frames > 30
                        || !ce.temporal_smooth_strength.is_finite()
                        || ce.temporal_smooth_strength < 0.0
                        || ce.temporal_smooth_strength > 1.0
                        || ce.cloth_substeps == 0
                        || ce.cloth_substeps > 32
                        || ce.cloth_iterations == 0
                        || ce.cloth_iterations > 64
                        || !ce.cloth_stretch_stiffness.is_finite()
                        || ce.cloth_stretch_stiffness < 0.0
                        || ce.cloth_stretch_stiffness > 1.0
                        || !ce.cloth_bend_stiffness.is_finite()
                        || ce.cloth_bend_stiffness < 0.0
                        || ce.cloth_bend_stiffness > 1.0
                        || !ce.cloth_damping.is_finite()
                        || ce.cloth_damping < 0.0
                        || ce.cloth_damping > 1.0
                        || !ce.cloth_gravity.is_finite()
                        || !ce.cloth_collision_margin.is_finite()
                        || ce.cloth_collision_margin < 0.0
                        || !ce.cloth_friction.is_finite()
                        || ce.cloth_friction < 0.0
                        || ce.cloth_friction > 1.0
                        || !ce.cloth_drag_pin_falloff.is_finite()
                        || ce.cloth_drag_pin_falloff < 1.0
                        || ce.cloth_drag_pin_falloff > 10.0
                        || !ce.cloth_sim_scale.is_finite()
                        || ce.cloth_sim_scale <= 0.0
                        || ce.cloth_sim_scale > 10000.0
                        || !["style3d", "newton", "xpbd"].contains(&ce.cloth_solver.as_str())
                        || !matches!(ce.cloth_proxy_target, 4000 | 8000 | 16000)
                        || !["animated", "static"].contains(&ce.sim_mode.as_str())
                        || !ce.sim_start_frame.is_finite()
                        || !ce.sim_end_frame.is_finite()
                        || ce.sim_end_frame < ce.sim_start_frame
                        || (ce.sim_end_frame - ce.sim_start_frame) > 10000.0
                        || !ce.sim_fps.is_finite()
                        || ce.sim_fps <= 0.0
                        || ce.sim_fps > 240.0
                        || ce.sim_settle_steps > 500
                        || !["custom", "silk", "cotton", "denim", "wool", "leather"]
                            .contains(&ce.sim_fabric_preset.as_str())
                        || !ce.sim_air_drag.is_finite()
                        || ce.sim_air_drag < 0.0
                        || ce.sim_air_drag > 5.0
                        || !ce.sim_wind.iter().all(|v| v.is_finite())
                        || !ce.sim_self_thickness.is_finite()
                        || ce.sim_self_thickness < 0.0
                        || ce.sim_self_thickness > 1.0
                    {
                        return Err("Invalid cache edit physics or temporal settings".into());
                    }
                    for layer in &ce.layers {
                        if layer.id.trim().is_empty()
                            || !layer.weight.is_finite()
                            || layer.weight < -10.0
                            || layer.weight > 10.0
                            || !["allFrames", "frameRange", "singleFrame"]
                                .contains(&layer.mode.as_str())
                            || !layer.center_frame.is_finite()
                            || !layer.fade_in.is_finite()
                            || layer.fade_in < 0.0
                            || !layer.fade_out.is_finite()
                            || layer.fade_out < 0.0
                            || !["smoothstep", "gaussian", "linear", "constant"]
                                .contains(&layer.falloff.as_str())
                        {
                            return Err("Invalid cache edit layer settings".into());
                        }
                    }
                }
            }
            if n.data.operation == "hair" {
                if let Some(hair) = &n.data.hair {
                    if let Some(rows) = &hair.surface_bindings {
                        let mut ids = HashSet::new();
                        if rows.len() > 256
                            || rows.iter().any(|row| {
                                row.id.is_empty()
                                    || !ids.insert(&row.id)
                                    || row.groom_query.len() > 4096
                                    || row.target_mesh_path.len() > 4096
                                    || (!row.target_mesh_path.is_empty()
                                        && !row.target_mesh_path.starts_with('/'))
                            })
                        {
                            return Err("Hair surface bindings require unique row IDs and absolute mesh paths (up to 256 rows)".into());
                        }
                    }
                    if !["multiply", "set"].contains(&hair.width_mode.as_str())
                        || !hair.width.is_finite()
                        || hair.width <= 0.0
                        || !hair.taper.is_finite()
                        || hair.taper < 0.0
                        || hair.taper > 1.0
                        || !hair.root_scale.is_finite()
                        || hair.root_scale <= 0.0
                        || hair.root_scale > 10.0
                    {
                        return Err("Invalid hair width or taper settings".into());
                    }
                    if !["static", "animated", "groom_only"].contains(&hair.sim_mode.as_str())
                        || hair.settle_steps == 0
                        || hair.settle_steps > 500
                        || !hair.start_frame.is_finite()
                        || !hair.end_frame.is_finite()
                        || hair.end_frame < hair.start_frame
                        || (hair.end_frame - hair.start_frame) > 10000.0
                        || hair.substeps == 0
                        || hair.substeps > 64
                        || hair.iterations == 0
                        || hair.iterations > 128
                        || !hair.stiffness.is_finite()
                        || hair.stiffness < 0.0
                        || hair.stiffness > 1.0
                        || !hair.bend_stiffness.is_finite()
                        || hair.bend_stiffness < 0.0
                        || hair.bend_stiffness > 1.0
                        || !hair.damping.is_finite()
                        || hair.damping < 0.0
                        || hair.damping > 1.0
                        || !hair.gravity.is_finite()
                        || hair.gravity < -100.0
                        || hair.gravity > 100.0
                        || hair.wind.iter().any(|w| !w.is_finite() || w.abs() > 200.0)
                        || !hair.collision_margin.is_finite()
                        || hair.collision_margin < 0.0
                        || hair.collision_margin > 1.0
                        || !hair.sim_scale.is_finite()
                        || hair.sim_scale < 0.001
                        || hair.sim_scale > 10000.0
                        || !hair.friction.is_finite()
                        || hair.friction < 0.0
                        || hair.friction > 1.0
                    {
                        return Err("Invalid hair simulation settings".into());
                    }
                    if let Some(effect) = &hair.post_effect {
                        if !["dreads", "waves", "curls", "fill"].contains(&effect.preset.as_str())
                            || !(1..=64).contains(&effect.strands_per_guide)
                            || !(1..=1000).contains(&effect.guide_step)
                            || !(0.00001..=1.0).contains(&effect.radius)
                            || !(0.000001..=0.1).contains(&effect.width)
                            || !(0.0..=20.0).contains(&effect.turns)
                        {
                            return Err("Invalid Hair guided strands settings".into());
                        }
                    }
                    for (prim_path, delta) in &hair.groom_deltas {
                        if prim_path.trim().is_empty()
                            || delta.point_count == 0
                            || delta.curve_count == 0
                            || delta.deltas_z_b64.trim().is_empty()
                        {
                            return Err("Invalid hair groom delta entry".into());
                        }
                    }
                }
            }
            if n.data.operation == "light" {
                if let Some(s) = n.data.light_intensity_scale {
                    if !s.is_finite() || s <= 0.0 {
                        return Err("Invalid light intensity scale".into());
                    }
                }
                let mut light_ids = HashSet::new();
                if let Some(overrides) = &n.data.light_overrides {
                    const VALID_LIGHT_TYPES: &[&str] = &[
                        "DistantLight",
                        "RectLight",
                        "DiskLight",
                        "SphereLight",
                        "CylinderLight",
                        "DomeLight",
                    ];
                    if overrides.len() > 256
                        || overrides.iter().any(|o| {
                            o.id.is_empty()
                                || !light_ids.insert(&o.id)
                                || o.light_path.trim().is_empty()
                                || !o.light_path.starts_with('/')
                                || o.light_type
                                    .as_deref()
                                    .map_or(false, |t| !VALID_LIGHT_TYPES.contains(&t))
                                || o.mode
                                    .as_deref()
                                    .map_or(false, |m| m != "override" && m != "create")
                                || o.intensity.map_or(false, |v| !v.is_finite() || v < 0.)
                                || o.exposure.map_or(false, |v| !v.is_finite())
                                || o.color
                                    .map_or(false, |c| c.iter().any(|v| !v.is_finite() || *v < 0.))
                                || o.color_temperature
                                    .map_or(false, |v| !v.is_finite() || v < 0.)
                                || o.translate
                                    .map_or(false, |t| t.iter().any(|v| !v.is_finite()))
                                || o.rotate.map_or(false, |r| r.iter().any(|v| !v.is_finite()))
                                || o.scale.map_or(false, |s| s.iter().any(|v| !v.is_finite()))
                                || o.width.map_or(false, |v| !v.is_finite() || v < 0.)
                                || o.height.map_or(false, |v| !v.is_finite() || v < 0.)
                                || o.radius.map_or(false, |v| !v.is_finite() || v < 0.)
                                || o.angle.map_or(false, |v| !v.is_finite() || v < 0.)
                        })
                    {
                        return Err("Invalid light overrides".into());
                    }
                }
            }
            if n.data.operation == "materialx" {
                let mut rule_ids = HashSet::new();
                if let Some(rules) = &n.data.material_x_rules {
                    if rules.len() > 256
                        || rules.iter().any(|r| {
                            r.id.is_empty()
                                || !rule_ids.insert(&r.id)
                                || !["simple", "regex"].contains(&r.search_type.as_str())
                                || r.query.len() > 512
                                || r.base_color_correction.as_ref().is_some_and(|correction| {
                                    !(-10.0..=10.0).contains(&correction.exposure)
                                        || correction
                                            .tint
                                            .iter()
                                            .any(|value| !(0.0..=1.0).contains(value))
                                })
                        })
                    {
                        return Err("Invalid MaterialX search rules".into());
                    }
                }
                for m in std::iter::once(&n.data.material_x).chain(
                    n.data
                        .material_x_rules
                        .iter()
                        .flat_map(|rules| rules.iter().map(|r| &r.material)),
                ) {
                    if m.name.is_empty()
                        || m.name.len() > 100
                        || !m.name.chars().enumerate().all(|(i, c)| {
                            c == '_' || c.is_ascii_alphabetic() || (i > 0 && c.is_ascii_digit())
                        })
                        || m.base_color
                            .iter()
                            .chain([&m.metalness, &m.roughness, &m.specular, &m.opacity])
                            .any(|v| !v.is_finite() || *v < 0. || *v > 1.)
                        || m.binding_targets.is_empty()
                        || m.binding_targets.len() > 1000
                        || m.binding_targets.iter().any(|p| {
                            p != "*" && (!p.starts_with('/') || p.contains('.') || p.contains('{'))
                        })
                        || m.uv_mode
                            .as_deref()
                            .is_some_and(|mode| !matches!(mode, "auto" | "root" | "strand"))
                    {
                        return Err("Invalid MaterialX material parameters or binding paths".into());
                    }
                    for id in m.texture_dependencies() {
                        check(id, &DependencyKind::Asset)?;
                    }
                }
            }
            let mut overrides = HashSet::new();
            for item in &n.data.asset_overrides {
                check(&item.replacement_dependency_id, &DependencyKind::Asset)?;
                if item.original_path.trim().is_empty()
                    || !overrides.insert(item.original_path.to_lowercase())
                {
                    return Err("Empty or duplicate asset override".into());
                }
            }
            let mut assets = HashSet::new();
            for id in &n.data.asset_dependency_ids {
                check(id, &DependencyKind::Asset)?;
                if !assets.insert(id) {
                    return Err("Duplicate node asset reference".into());
                }
            }
            if let Some(cam) = &n.data.camera {
                validate_viewport_camera(cam)?;
            }
            if let Some(overrides) = &n.data.camera_overrides {
                if n.data.operation != "camera"
                    || overrides.len() > 1000
                    || overrides.iter().any(|(path, settings)| {
                        !path.starts_with('/')
                            || path.ends_with('/')
                            || path.contains("//")
                            || path.contains(['.', '{', '}', '[', ']'])
                            || path.chars().any(char::is_whitespace)
                            || path.len() > 4096
                            || !settings.is_valid()
                    })
                {
                    return Err("Invalid scene camera override".into());
                }
            }
            if let Some(views) = &n.data.camera_views {
                let mut view_ids = HashSet::new();
                for view in views {
                    if view.id.trim().is_empty() || !view_ids.insert(view.id.as_str()) {
                        return Err("Camera view IDs must be non-empty and unique".into());
                    }
                    validate_viewport_camera(&view.camera)?;
                }
            }
            indegree.insert(n.id.as_str(), 0usize);
        }
        if let Some(id) = &self.viewport.pinned_node_id {
            if !ids.contains(id.as_str()) {
                return Err("Pinned viewport node does not exist".into());
            }
            if media_nodes.contains(id.as_str()) {
                return Err("This media node has no USD output to pin".into());
            }
        }
        if let Some(axis) = &self.viewport.up_axis {
            if axis != "Y" && axis != "Z" {
                return Err("Viewport upAxis must be Y or Z".into());
            }
        }
        if let Some(mode) = &self.viewport.ovrtx_mode {
            if mode != "realtime" && mode != "pathTracing" {
                return Err("Viewport ovrtxMode must be realtime or pathTracing".into());
            }
        }
        if let Some(mat) = &self.viewport.materials {
            if !matches!(mat.as_str(), "auto" | "scene" | "solid") {
                return Err("Viewport materials must be auto, scene, or solid".into());
            }
        }
        if let Some(cam) = &self.viewport.camera {
            validate_viewport_camera(cam)?;
        }
        let mut edge_ids = HashSet::new();
        for e in &self.edges {
            if media_nodes.contains(e.source.as_str()) || media_nodes.contains(e.target.as_str()) {
                return Err("Media nodes do not accept USD connections".into());
            }
            if e.id.is_empty()
                || !edge_ids.insert(&e.id)
                || !ids.contains(e.source.as_str())
                || !ids.contains(e.target.as_str())
            {
                return Err("Duplicate edge ID or dangling edge".into());
            }
            *indegree.get_mut(e.target.as_str()).unwrap() += 1;
            outgoing.entry(&e.source).or_default().push(&e.target);
        }
        if self
            .nodes
            .iter()
            .any(|node| node.data.operation == "animation" && indegree[&node.id.as_str()] > 1)
        {
            return Err("Animation nodes accept one incoming scene".into());
        }
        if self
            .nodes
            .iter()
            .any(|node| node.data.operation == "backgroundPlane" && indegree[&node.id.as_str()] > 0)
        {
            return Err("Background Plane nodes do not accept incoming scenes".into());
        }
        let mut queue: VecDeque<_> = indegree
            .iter()
            .filter(|(_, d)| **d == 0)
            .map(|(id, _)| *id)
            .collect();
        let mut visited = 0;
        while let Some(id) = queue.pop_front() {
            visited += 1;
            for target in outgoing.get(id).into_iter().flatten() {
                let degree = indegree.get_mut(target).unwrap();
                *degree -= 1;
                if *degree == 0 {
                    queue.push_back(target);
                }
            }
        }
        if visited != self.nodes.len() {
            return Err("Graph contains a cycle".into());
        }
        if let Some(pg) = &self.procedural_graph {
            validate_procedural_graph(pg)?;
            for node in pg.nodes.iter().filter(|node| node.data.kind == "image2d") {
                if let Some(id) = node
                    .data
                    .params
                    .as_ref()
                    .and_then(|params| params.get("textureDependencyId"))
                {
                    let id = id
                        .as_str()
                        .ok_or("Texture 2D requires an asset dependency ID")?;
                    if dependencies.get(id).copied() != Some(&DependencyKind::Asset) {
                        return Err(format!(
                            "Texture 2D dependency is not a registered asset: {id}"
                        ));
                    }
                }
                if let Some(space) = node
                    .data
                    .params
                    .as_ref()
                    .and_then(|params| params.get("colorSpace"))
                {
                    if !matches!(space.as_str(), Some("raw" | "srgb_texture")) {
                        return Err("Invalid Texture 2D color space".into());
                    }
                }
            }
            let operations: HashMap<_, _> = self
                .nodes
                .iter()
                .map(|node| (node.id.as_str(), &node.data))
                .collect();
            let project_sources: HashSet<_> = self
                .dependencies
                .iter()
                .filter(|dependency| {
                    std::path::Path::new(&dependency.path)
                        .extension()
                        .and_then(|extension| extension.to_str())
                        .is_some_and(|extension| {
                            extension.eq_ignore_ascii_case("sublayer")
                                || extension.eq_ignore_ascii_case("orchflow")
                        })
                })
                .map(|dependency| dependency.id.as_str())
                .collect();
            for output in &pg.nodes {
                let data = &output.data;
                if let Some(id) = &data.variable_id {
                    if data.kind != "global_input"
                        || !self
                            .global_variables
                            .iter()
                            .any(|variable| &variable.id == id)
                    {
                        return Err(format!("Unknown procedural project variable: {id}"));
                    }
                }
                if let Some(target) = data.target_node_id.as_deref() {
                    let target_data = operations.get(target).copied();
                    let operation = target_data
                        .map(|node| node.operation.as_str())
                        .unwrap_or_default();
                    let parameter = data.parameter.as_deref().unwrap_or_default();
                    let valid = match operation {
                        "transform" => matches!(
                            parameter,
                            "translation.0"
                                | "translation.1"
                                | "translation.2"
                                | "rotation.0"
                                | "rotation.1"
                                | "rotation.2"
                                | "scale.0"
                                | "scale.1"
                                | "scale.2"
                        ),
                        "light" => parameter == "lightIntensityScale",
                        "scatter" => matches!(parameter, "count" | "seed"),
                        "source" => {
                            parameter
                                .strip_prefix("global:")
                                .is_some_and(|id| !id.is_empty())
                                && target_data
                                    .and_then(|node| {
                                        node.source_conversion
                                            .as_ref()
                                            .map(|cache| cache.original_dependency_id.as_str())
                                            .or(node.input_dependency_id.as_deref())
                                    })
                                    .is_some_and(|id| project_sources.contains(id))
                        }
                        _ => false,
                    };
                    if data.kind != "parameter_output" || !valid {
                        return Err(format!(
                            "Unsupported procedural target {target}: {parameter}"
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

fn validate_animation(settings: &serde_json::Value) -> Result<(), String> {
    let objects = settings["objects"]
        .as_array()
        .ok_or("Missing Animation objects")?;
    let assignments = settings["assignments"]
        .as_array()
        .ok_or("Missing Animation assignments")?;
    let mut object_ids = HashSet::new();
    for object in objects {
        let id = object["id"].as_str().ok_or("Missing Animation object ID")?;
        let start = object["startFrame"]
            .as_i64()
            .ok_or("Invalid Animation start frame")?;
        let end = object["endFrame"]
            .as_i64()
            .ok_or("Invalid Animation end frame")?;
        if id.is_empty()
            || !object_ids.insert(id)
            || !object["algorithmId"]
                .as_str()
                .is_some_and(|v| !v.is_empty())
            || !object["version"].as_str().is_some_and(|v| !v.is_empty())
            || !object["parameters"].is_object()
            || start >= end
            || !matches!(
                object["playback"].as_str(),
                Some("once" | "loop" | "pingpong")
            )
            || !matches!(
                object["variation"].as_str(),
                Some("sync" | "stagger" | "vary")
            )
            || object["seed"].as_i64().is_none()
            || (!object["repeatUntil"].is_null()
                && !object["repeatUntil"].as_i64().is_some_and(|v| v >= end))
        {
            return Err(format!("Invalid Animation object {id}"));
        }
    }
    let mut row_ids = HashSet::new();
    for row in assignments {
        let id = row["id"]
            .as_str()
            .ok_or("Missing Animation assignment ID")?;
        if id.is_empty()
            || !row_ids.insert(id)
            || !row["objectId"]
                .as_str()
                .is_some_and(|id| object_ids.contains(id))
            || !matches!(row["searchType"].as_str(), Some("simple" | "regex"))
            || !row["query"].is_string()
            || !row["enabled"].is_boolean()
        {
            return Err(format!("Invalid Animation assignment {id}"));
        }
    }
    Ok(())
}

fn validate_procedural_graph(pg: &ProceduralGraph) -> Result<(), String> {
    if pg.nodes.len() > 2_000 || pg.edges.len() > 10_000 {
        return Err("Procedural graph exceeds node/edge limits".into());
    }
    let mut kinds = HashMap::new();
    let mut indegree = HashMap::new();
    let mut outgoing: HashMap<&str, Vec<&str>> = HashMap::new();
    for n in &pg.nodes {
        if n.id.is_empty() || kinds.insert(n.id.as_str(), n.data.kind.as_str()).is_some() {
            return Err("Duplicate or empty procedural node ID".into());
        }
        if !n.position.x.is_finite() || !n.position.y.is_finite() {
            return Err("Procedural node position must be finite".into());
        }
        if !PROCEDURAL_NODE_KINDS.contains(&n.data.kind.as_str()) {
            return Err(format!("Unknown procedural node kind: {}", n.data.kind));
        }
        if let Some(mapping) = &n.data.mapping_type {
            if n.data.kind == "parameter_output" && mapping == "bump_normal" {
                return Err("Scene parameter outputs cannot use bump mapping".into());
            }
            if !matches!(
                mapping.as_str(),
                "replace" | "multiply" | "add" | "mix" | "bump_normal"
            ) {
                return Err(format!("Invalid procedural mappingType: {mapping}"));
            }
        }
        if let Some(strength) = n.data.strength {
            if !strength.is_finite() {
                return Err("Procedural strength must be finite".into());
            }
        }
        indegree.insert(n.id.as_str(), 0usize);
    }
    let mut edge_ids = HashSet::new();
    for e in &pg.edges {
        if e.id.is_empty()
            || !edge_ids.insert(e.id.as_str())
            || e.source == e.target
            || !kinds.contains_key(e.source.as_str())
            || !kinds.contains_key(e.target.as_str())
        {
            return Err("Duplicate, self-looping, or dangling procedural edge".into());
        }
        if kinds[e.source.as_str()] == "split3"
            && !matches!(e.source_handle.as_deref(), Some("x" | "y" | "z"))
        {
            return Err("Split Vector 3 requires an X, Y or Z output".into());
        }
        if kinds[e.target.as_str()] == "split3"
            && !matches!(e.target_handle.as_deref(), None | Some("" | "in"))
        {
            return Err("Split Vector 3 accepts only its Vector input".into());
        }
        *indegree.get_mut(e.target.as_str()).unwrap() += 1;
        outgoing
            .entry(e.source.as_str())
            .or_default()
            .push(e.target.as_str());
    }
    let mut queue: VecDeque<_> = indegree
        .iter()
        .filter(|(_, d)| **d == 0)
        .map(|(id, _)| *id)
        .collect();
    let mut visited = 0;
    while let Some(id) = queue.pop_front() {
        visited += 1;
        for target in outgoing.get(id).into_iter().flatten() {
            let degree = indegree.get_mut(target).unwrap();
            *degree -= 1;
            if *degree == 0 {
                queue.push_back(target);
            }
        }
    }
    if visited != pg.nodes.len() {
        return Err("Procedural graph contains a cycle".into());
    }
    Ok(())
}
const MAX_PROJECT_BACKUPS: usize = 3;

fn backup_path(path: &std::path::Path, slot: usize) -> Option<std::path::PathBuf> {
    let stem = path.file_stem()?.to_str()?;
    if stem.is_empty() {
        return None;
    }
    let name = format!("{stem}.{slot}.sublayer.bak");
    Some(match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(name),
        _ => std::path::PathBuf::from(name),
    })
}

fn rotate_project_backups(path: &std::path::Path) -> Result<(), String> {
    if !path.is_file() {
        return Ok(());
    }
    for slot in (1..MAX_PROJECT_BACKUPS).rev() {
        let Some(from) = backup_path(path, slot) else {
            return Ok(());
        };
        let Some(to) = backup_path(path, slot + 1) else {
            return Ok(());
        };
        if from.is_file() {
            if to.exists() {
                std::fs::remove_file(&to)
                    .map_err(|e| format!("Could not rotate backup {}: {e}", to.display()))?;
            }
            std::fs::rename(&from, &to).map_err(|e| {
                format!(
                    "Could not rotate backup {} to {}: {e}",
                    from.display(),
                    to.display()
                )
            })?;
        }
    }
    if let Some(newest) = backup_path(path, 1) {
        std::fs::copy(path, &newest)
            .map_err(|e| format!("Could not create project backup {}: {e}", newest.display()))?;
    }
    Ok(())
}

pub fn save(path: &str, project: &Project) -> Result<(), String> {
    save_with_mode(path, project, false)
}

pub fn save_with_mode(path: &str, project: &Project, create_only: bool) -> Result<(), String> {
    project.validate()?;
    let extension = std::path::Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if !["sublayer", "json"].contains(&extension.as_str()) {
        return Err("Save a Sublayer JSON (.sublayer or .json) file".into());
    }
    let target = file_key(path);
    if project
        .dependencies
        .iter()
        .any(|dependency| file_key(&dependency.path) == target)
    {
        return Err("The project JSON cannot overwrite a linked external file".into());
    }
    let path = std::path::Path::new(path);
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let mut staged = tempfile::NamedTempFile::new_in(parent).map_err(|e| e.to_string())?;
    {
        let mut writer = BufWriter::new(staged.as_file_mut());
        serde_json::to_writer(&mut writer, project).map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())?;
    }
    staged.as_file().sync_all().map_err(|e| e.to_string())?;
    if create_only {
        staged
            .persist_noclobber(path)
            .map_err(|e| e.error.to_string())?;
    } else {
        rotate_project_backups(path)?;
        staged.persist(path).map_err(|e| e.error.to_string())?;
    }
    Ok(())
}
pub fn load(path: &str) -> Result<Project, String> {
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    Project::from_value(serde_json::from_reader(BufReader::new(file)).map_err(|e| e.to_string())?)
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anatomy_fit_record_survives_project_and_evaluation_graph() {
        let mut p = project();
        p.nodes[0].data.operation = "cache_edit".into();
        let mut settings: CacheEditSettings =
            serde_json::from_value(serde_json::json!({})).unwrap();
        assert!(settings.anatomy_fits.is_empty());
        settings.anatomy_fits.insert(
            "/Scene/Body".into(),
            AnatomyFitRecord {
                version: 1,
                fingerprint: "a".repeat(64),
                payload: "YW5hdG9teQ==".into(),
            },
        );
        p.nodes[0].data.cache_edit = Some(settings);
        let restored = Project::from_value(serde_json::to_value(&p).unwrap()).unwrap();
        let graph = crate::application::evaluation_graph(&restored, &p.nodes[0].id, false).unwrap();
        assert_eq!(
            graph["nodes"][0]["cacheEdit"]["anatomyFits"]["/Scene/Body"]["payload"],
            "YW5hdG9teQ=="
        );
    }

    #[test]
    fn cloth_proxy_target_defaults_validates_and_reaches_evaluation() {
        let mut p = project();
        p.nodes[0].data.operation = "cache_edit".into();
        p.nodes[0].data.cache_edit = Some(serde_json::from_value(serde_json::json!({})).unwrap());
        assert_eq!(
            p.nodes[0]
                .data
                .cache_edit
                .as_ref()
                .unwrap()
                .cloth_proxy_target,
            4000
        );

        for target in [4000, 8000, 16000] {
            p.nodes[0]
                .data
                .cache_edit
                .as_mut()
                .unwrap()
                .cloth_proxy_target = target;
            let restored = Project::from_value(serde_json::to_value(&p).unwrap()).unwrap();
            let graph =
                crate::application::evaluation_graph(&restored, &p.nodes[0].id, false).unwrap();
            assert_eq!(graph["nodes"][0]["cacheEdit"]["clothProxyTarget"], target);
        }
        p.nodes[0]
            .data
            .cache_edit
            .as_mut()
            .unwrap()
            .cloth_proxy_target = 20000;
        assert!(p.validate().is_err());
    }

    #[test]
    fn transform_pivot_round_trips_to_evaluation() {
        let mut p = project();
        p.nodes[0].data.operation = "transform".into();
        p.nodes[0].data.transform.pivot = Some([3.5, -2.0, 1.0]);
        p.nodes[0].data.scene_transform = Some(Transform::default());
        p.nodes[0].data.transform_targets = Some(vec![TransformTargetRule {
            id: "scoped-prim".into(),
            enabled: true,
            pattern: "/Scene/Mesh".into(),
            independent: Some(true),
            paths: Some(vec!["/Scene/Mesh".into()]),
            transform: Some(Transform {
                translation: [1.0, 2.0, 3.0],
                ..Transform::default()
            }),
        }]);
        let restored = Project::from_value(serde_json::to_value(&p).unwrap()).unwrap();
        let graph = crate::application::evaluation_graph(&restored, &p.nodes[0].id, false).unwrap();
        assert_eq!(
            graph["nodes"][0]["transform"]["pivot"],
            serde_json::json!([3.5, -2.0, 1.0])
        );
        assert_eq!(
            graph["nodes"][0]["sceneTransform"]["scale"],
            serde_json::json!([1., 1., 1.])
        );
        let row = &graph["nodes"][0]["transformTargets"][0];
        assert_eq!(row["paths"], serde_json::json!(["/Scene/Mesh"]));
        assert_eq!(
            row["transform"]["translation"],
            serde_json::json!([1., 2., 3.])
        );
        assert!(
            serde_json::to_value(Transform::default())
                .unwrap()
                .get("pivot")
                .is_none()
        );
        p.nodes[0].data.transform.pivot = Some([f64::NAN, 0.0, 0.0]);
        assert!(p.validate().is_err());
    }

    #[test]
    fn instancer_validates_persists_and_serializes_domain_graph() {
        let mut p = project();
        p.nodes[0].data.operation = "instancer".into();
        p.nodes[0].data.instancer = Some(serde_json::from_value(serde_json::json!({"instances":[{"id":"one","sourcePath":"/Scene/Tree","transform":{"translation":[3.0,0.0,0.0],"rotation":[0.0,0.0,0.0],"scale":[1.0,1.0,1.0]}}]})).unwrap());
        p.validate().unwrap();
        let restored = Project::from_value(serde_json::to_value(&p).unwrap()).unwrap();
        let graph = crate::application::evaluation_graph(&restored, &p.nodes[0].id, false).unwrap();
        assert_eq!(graph["nodes"][0]["instancer"]["movement"], "ground");
        assert_eq!(
            graph["nodes"][0]["instancer"]["instances"][0]["transform"]["translation"][0],
            3.0
        );
        p.nodes[0].data.instancer.as_mut().unwrap().instances[0]
            .transform
            .scale[0] = 0.0;
        assert!(p.validate().is_err());
        p.nodes[0].data.instancer.as_mut().unwrap().instances[0]
            .transform
            .scale[0] = 1.0;
        p.nodes[0].data.instancer.as_mut().unwrap().instances[0].source_path =
            "/Scene/../Tree".into();
        assert!(p.validate().is_err());
        p.nodes[0].data.instancer.as_mut().unwrap().instances[0].source_path = "/Scene/Tree".into();
        let item: InstancerInstance = serde_json::from_value(
            serde_json::to_value(&p.nodes[0].data.instancer.as_ref().unwrap().instances[0])
                .unwrap(),
        )
        .unwrap();
        p.nodes[0]
            .data
            .instancer
            .as_mut()
            .unwrap()
            .instances
            .push(item);
        assert!(p.validate().is_err());
        p.nodes[0].data.instancer.as_mut().unwrap().instances.pop();
        p.nodes[0].data.instancer.as_mut().unwrap().movement = "invalid".into();
        assert!(p.validate().is_err());
    }

    #[test]
    fn guided_hair_settings_round_trip_to_domain_graph() {
        let mut p = project();
        p.nodes[0].data.operation = "hair".into();
        let effect = serde_json::json!({"preset":"dreads", "strandsPerGuide":16,
            "guideStep":1, "radius":0.004, "width":0.0015, "turns":3.0, "seed":42});
        p.nodes[0].data.hair =
            Some(serde_json::from_value(serde_json::json!({"postEffect":effect})).unwrap());
        p.validate().unwrap();
        let restored = Project::from_value(serde_json::to_value(&p).unwrap()).unwrap();
        let graph = crate::application::evaluation_graph(&restored, &p.nodes[0].id, false).unwrap();
        assert_eq!(
            serde_json::to_value(&restored.nodes[0].data.hair).unwrap()["postEffect"],
            effect
        );
        assert_eq!(graph["nodes"][0]["hair"]["postEffect"], effect);
        p.nodes[0]
            .data
            .hair
            .as_mut()
            .unwrap()
            .post_effect
            .as_mut()
            .unwrap()
            .strands_per_guide = 0;
        assert!(p.validate().is_err());
        p.nodes[0].data.hair.as_mut().unwrap().post_effect = None;
        assert!(p.validate().is_ok());
    }

    #[test]
    fn fog_validates_and_round_trips_to_domain_graph() {
        let mut p = project();
        p.nodes[0].data.operation = "fog".into();
        let mut config = serde_json::json!({"enabled":true,"atmosphereEnabled":true,"volumesEnabled":true,
            "color":[0.75,0.75,0.75],"intensity":1.0,"distanceDensity":0.1,
            "startDistance":0.0,"endDistance":100.0,"height":0.0,"heightDensity":0.0,"heightFalloff":1.0,
            "volumePaths":["/Scene/Volume"],"volumeAutoBounds":true,"volumeCenter":[0.0,0.0,0.0],"volumeSize":[2.0,2.0,2.0],
            "densityScale":2.0,"volumeColor":[0.9,0.9,0.9],"anisotropy":0.0,
            "volumetricEnabled":true,"volumetricMode":"silk","volumetricDensity":0.25,
            "smokeTendrilCount":3,"smokeFilaments":4,"smokeResolution":256,"smokeSeed":0,"smokeSwirl":0.65,"smokeThickness":0.018,"smokeTurbulence":0.65,
            "volumetricColor":[0.85,0.88,0.92],"volumetricAnisotropy":0.5,
            "volumetricNoiseScale":4.0,"volumetricNoiseOctaves":3,"volumetricNoiseContrast":0.7,
            "volumetricNoisePhase":0.0,"volumetricBillowing":false,
            "volumetricAutoBounds":true,"volumetricCenter":[0.0,2.0,0.0],"volumetricSize":[20.0,10.0,20.0]});
        let silk = serde_json::json!({"silkRibbonWidth":0.13,"silkTwist":0.8,"silkFeather":0.28,"silkSecondaryColor":[0.24,0.78,0.82],"silkSecondaryDensity":0.7});
        config
            .as_object_mut()
            .unwrap()
            .extend(silk.as_object().unwrap().clone());
        p.nodes[0].data.fog = Some(serde_json::from_value(config.clone()).unwrap());
        let restored = Project::from_value(serde_json::to_value(&p).unwrap()).unwrap();
        let graph = crate::application::evaluation_graph(&restored, &p.nodes[0].id, false).unwrap();
        assert_eq!(graph["nodes"][0]["fog"], config);
        for (key, value) in [
            ("endDistance", serde_json::json!(0)),
            ("densityScale", serde_json::json!(-1)),
            ("anisotropy", serde_json::json!(1)),
            ("color", serde_json::json!([2, 0, 0])),
            ("volumeSize", serde_json::json!([0, 1, 1])),
            ("volumePaths", serde_json::json!(["/Scene/../Volume"])),
            ("volumetricMode", serde_json::json!("bogus")),
            ("volumetricNoiseOctaves", serde_json::json!(9)),
            ("smokeResolution", serde_json::json!(17)),
            ("smokeTendrilCount", serde_json::json!(0)),
            ("smokeFilaments", serde_json::json!(9)),
            ("silkRibbonWidth", serde_json::json!(0)),
            ("silkFeather", serde_json::json!(2)),
            ("silkSecondaryColor", serde_json::json!([2, 0, 0])),
            ("smokeThickness", serde_json::json!(0.5)),
        ] {
            let mut bad = config.clone();
            bad[key] = value;
            p.nodes[0].data.fog = Some(serde_json::from_value(bad).unwrap());
            assert!(p.validate().is_err(), "accepted invalid Fog {key}");
        }
    }

    #[test]
    fn metahuman_asset_lod_and_domain_graph_round_trip() {
        let mut p = project();
        p.nodes[0].data.operation = "metahuman".into();
        p.nodes[0].data.metahuman_lod = 2;
        let id = p.nodes[0].data.input_dependency_id.clone().unwrap();
        let dep = p.dependencies.iter_mut().find(|d| d.id == id).unwrap();
        dep.kind = DependencyKind::Asset;
        dep.path = "I:/characters/offline.dna".into();
        p.validate().unwrap();
        let restored = Project::from_value(serde_json::to_value(&p).unwrap()).unwrap();
        assert_eq!(restored.nodes[0].data.metahuman_lod, 2);
        let graph = crate::application::evaluation_graph(&restored, &p.nodes[0].id, false).unwrap();
        assert_eq!(graph["nodes"][0]["metahumanLod"], 2);
        assert_eq!(
            graph["dependencies"][0]["path"],
            "I:/characters/offline.dna"
        );
        p.nodes[0].data.metahuman_lod = 32;
        assert!(p.validate().is_err());
        p.nodes[0].data.metahuman_lod = 0;
        p.dependencies.iter_mut().find(|d| d.id == id).unwrap().kind = DependencyKind::Usd;
        assert!(p.validate().is_err());
        let dep = p.dependencies.iter_mut().find(|d| d.id == id).unwrap();
        dep.kind = DependencyKind::Asset;
        dep.path = "I:/characters/wrong.mhb".into();
        assert!(p.validate().is_err());
    }
    #[test]
    fn materialx_parameters_and_texture_dependencies_validate() {
        let mut p = Project::from_value(legacy()).unwrap();
        p.nodes[0].data.operation = "materialx".into();
        p.validate().unwrap();
        p.nodes[0].data.material_x.roughness = 1.1;
        assert!(p.validate().is_err());
        p.nodes[0].data.material_x.roughness = 0.3;
        p.nodes[0].data.material_x.base_color_texture_dependency_id = Some("missing".into());
        assert!(p.validate().is_err());
        p.nodes[0].data.material_x.base_color_texture_dependency_id = None;
        p.nodes[0].data.material_x.binding_targets = vec!["relative".into()];
        assert!(p.validate().is_err());

        let legacy_matx = serde_json::json!({
            "name": "LegacyMaterial",
            "baseColor": [0.5, 0.5, 0.5],
            "metalness": 0.0,
            "roughness": 0.5,
            "specular": 0.5,
            "opacity": 1.0,
            "specularColor": null,
            "coatColor": null,
            "bindingTargets": ["*"],
            "baseColorTextureDependencyId": null,
            "roughnessTextureDependencyId": null
        });
        let deserialized: MaterialXSettings = serde_json::from_value(legacy_matx).unwrap();
        assert_eq!(deserialized.specular_color, [1.0, 1.0, 1.0]);
        assert_eq!(deserialized.coat_color, [1.0, 1.0, 1.0]);
    }
    #[test]
    fn viewport_pin_and_usd_reference_provenance_round_trip() {
        let mut p = project();
        p.viewport.pinned_node_id = Some("b".into());
        let source_id = p.dependencies[0].id.clone();
        p.dependencies[1].usd_references.push(UsdReference {
            source_dependency_id: source_id,
            path: "I:/Texture/missing.png".into(),
        });
        let loaded = Project::from_value(serde_json::to_value(&p).unwrap()).unwrap();
        assert_eq!(loaded.viewport.pinned_node_id.as_deref(), Some("b"));
        assert_eq!(
            loaded.dependencies[1].usd_references[0].path,
            "I:/Texture/missing.png"
        );
        p.viewport.pinned_node_id = Some("missing".into());
        assert!(p.validate().is_err());
    }
    #[test]
    fn file_keys_match_windows_aliases() {
        assert_eq!(
            file_key("Z:/offline/folder/../Asset.usd"),
            file_key("z:\\offline\\asset.usd")
        );
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        assert_eq!(
            file_key(&root.join("Cargo.toml").to_string_lossy()),
            file_key(&root.join("src/../Cargo.toml").to_string_lossy())
        );
    }
    #[test]
    fn saves_only_project_json_and_never_overwrites_dependencies() {
        let folder = std::env::temp_dir().join(format!(
            "orchflow-json-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&folder).unwrap();
        let usd = folder.join("original.usd");
        let native = folder.join("original.json");
        let json = folder.join("scene.sublayer");
        std::fs::write(&usd, b"original USD bytes").unwrap();
        std::fs::write(&native, b"original native bytes").unwrap();
        let mut p = project();
        p.dependencies[0].path = usd.to_string_lossy().into_owned();
        p.dependencies[1].path = native.to_string_lossy().into_owned();
        save(&json.to_string_lossy(), &p).unwrap();
        assert_eq!(load(&json.to_string_lossy()).unwrap().dependencies.len(), 2);
        assert!(save(&usd.to_string_lossy(), &p).is_err());
        assert!(save(&native.to_string_lossy(), &p).is_err());
        assert_eq!(std::fs::read(&usd).unwrap(), b"original USD bytes");
        assert_eq!(std::fs::read(&native).unwrap(), b"original native bytes");
        assert_eq!(
            std::fs::read_dir(&folder).unwrap().count(),
            3,
            "no managed folders or asset copies"
        );
        for path in [usd, native, json] {
            std::fs::remove_file(path).unwrap();
        }
        std::fs::remove_dir(folder).unwrap();
    }
    #[test]
    fn replaces_and_reopens_project_above_previous_size_limit() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("large.sublayer");
        let path = path.to_str().unwrap();
        let mut p = project();
        std::fs::write(path, serde_json::to_vec_pretty(&p).unwrap()).unwrap();
        assert_eq!(load(path).unwrap().nodes.len(), p.nodes.len());

        p.nodes[0].data.label = "x".repeat(20_000_001);
        save(path, &p).unwrap();
        assert!(std::fs::metadata(path).unwrap().len() > 20_000_000);
        assert_eq!(
            load(path).unwrap().nodes[0].data.label,
            p.nodes[0].data.label
        );
        assert_eq!(std::fs::read_dir(folder.path()).unwrap().count(), 1);
    }

    fn legacy() -> serde_json::Value {
        serde_json::json!({"version":1,"nodes":[{"id":"a","type":"stage","position":{"x":0,"y":0},"selected":true,"data":{"label":"a","path":"I:/original.usd","operation":"source","app":"","axis":"preserve","scale":1}},{"id":"b","type":"stage","position":{"x":1,"y":0},"data":{"label":"b","path":"I:/original.usd","nativeProject":"I:/project.blend","operation":"application","app":"Blender","axis":"Y","scale":1}}],"edges":[{"id":"ab","source":"a","target":"b"}]})
    }
    fn project() -> Project {
        Project::from_value(legacy()).unwrap()
    }
    #[test]
    fn validates_dag() {
        assert!(project().validate().is_ok());
    }
    #[test]
    fn migrates_legacy_and_deduplicates_original_file_links() {
        let p = project();
        assert_eq!(p.version, 2);
        assert_eq!(p.dependencies.len(), 2);
        assert_eq!(
            p.nodes[0].data.input_dependency_id,
            p.nodes[1].data.input_dependency_id
        );
        assert_eq!(p.dependencies[0].path, "I:/original.usd");
        assert_eq!(p.nodes[0].ui["selected"], true);
        let json = serde_json::to_value(&p).unwrap();
        assert!(json["nodes"][0]["data"].get("path").is_none());
        assert!(json["nodes"][1]["data"].get("nativeProject").is_none());
        assert!(Project::from_value(json).is_ok());
    }
    #[test]
    fn rejects_cycle() {
        let mut p = project();
        p.edges.push(Edge {
            id: "ba".into(),
            source: "b".into(),
            target: "a".into(),
            ui: HashMap::new(),
        });
        assert!(p.validate().unwrap_err().contains("cycle"));
    }
    #[test]
    fn rejects_dangling_edge() {
        let mut p = project();
        p.nodes.pop();
        assert!(p.validate().is_err());
    }
    #[test]
    fn rejects_invalid_conversion() {
        let mut p = project();
        p.nodes[0].data.scale = 0.;
        assert!(p.validate().is_err());
    }
    #[test]
    fn rejects_missing_dependency() {
        let mut p = project();
        p.nodes[0].data.input_dependency_id = Some("missing".into());
        assert!(p.validate().is_err());
    }
    #[test]
    fn rejects_duplicate_dependency_ids() {
        let mut p = project();
        p.dependencies[1].id = p.dependencies[0].id.clone();
        assert!(p.validate().is_err());
    }
    #[test]
    fn accepts_offline_dependencies_without_touching_originals() {
        let mut p = project();
        p.dependencies[0].path = "Z:/offline/location.usd".into();
        assert!(p.validate().is_ok());
    }
    #[test]
    fn asset_overrides_round_trip_and_validate_replacement_links() {
        let mut p = project();
        p.nodes[1].data.operation = "assetOverride".into();
        p.nodes[1].data.asset_overrides.push(AssetOverride {
            original_path: "I:/missing.png".into(),
            replacement_dependency_id: p.dependencies[0].id.clone(),
        });
        let saved = serde_json::to_value(&p).unwrap();
        let restored = Project::from_value(saved).unwrap();
        assert_eq!(
            restored.nodes[1].data.asset_overrides[0].original_path,
            "I:/missing.png"
        );
        p.nodes[1].data.asset_overrides[0].replacement_dependency_id = "missing".into();
        assert!(p.validate().is_err());
    }
    #[test]
    fn coordinate_draft_profiles_round_trip_and_reject_invalid_settings() {
        let mut p = project();
        let identity = [
            [1., 0., 0., 0.],
            [0., 1., 0., 0.],
            [0., 0., 1., 0.],
            [0., 0., 0., 1.],
        ];
        p.nodes[0].data.coordinate_draft = Some(CoordinateDraft {
            version: 1,
            app: "Blender".into(),
            up_axis: "Y".into(),
            meters_per_unit: 1.,
            scale: 1.,
            factor: 1.,
            forward: identity,
            inverse: identity,
            input_revision: "a".repeat(64),
            graph_revision: "b".repeat(64),
            usd_version: "25.8".into(),
        });
        let conversion = serde_json::from_value(
            serde_json::to_value(p.nodes[0].data.coordinate_draft.as_ref().unwrap()).unwrap(),
        )
        .unwrap();
        p.nodes[0].data.handoff = Some(Handoff {
            selection: None,
            selection_rules: None,
            input_edges: std::collections::BTreeMap::new(),
            policy: crate::application_profiles::PolicySnapshot {
                profile: crate::application_profiles::Catalog::defaults()
                    .applications
                    .remove(0),
                edit_scope: vec![],
            },
            dependency_id: p.dependencies[0].id.clone(),
            layer_dependency_ids: vec![],
            conversion,
        });
        let restored = Project::from_value(serde_json::to_value(&p).unwrap()).unwrap();
        assert!(
            serde_json::to_value(&restored)
                .unwrap()
                .get("applicationProfiles")
                .is_none()
        );
        assert!(restored.nodes[0].data.handoff.is_some());
        assert_eq!(
            restored.nodes[0]
                .data
                .coordinate_draft
                .as_ref()
                .unwrap()
                .inverse,
            identity
        );
        p.nodes[0].data.application_meters_per_unit = Some(0.);
        assert!(p.validate().is_err());
        p.nodes[0].data.application_meters_per_unit = None;
        p.nodes[0].data.coordinate_draft.as_mut().unwrap().forward[0][0] = f64::NAN;
        assert!(p.validate().is_err());
    }
    #[test]
    fn rejects_project_level_profiles_without_migration() {
        let mut value = serde_json::to_value(project()).unwrap();
        value["applicationProfiles"] = serde_json::json!([]);
        assert!(
            Project::from_value(value)
                .err()
                .unwrap()
                .contains("Project-level")
        );
    }
    #[test]
    fn rejects_unknown_version() {
        let mut v = legacy();
        v["version"] = 99.into();
        assert!(Project::from_value(v).is_err());
    }
    #[test]
    fn source_conversion_cache_validates_and_round_trips() {
        let mut p = project();
        let original = p.nodes[0].data.input_dependency_id.clone().unwrap();
        p.dependencies[0].path = "I:/original.sublayer".into();
        p.dependencies.push(Dependency {
            id: "snapshot".into(),
            kind: DependencyKind::Usd,
            path: "I:/snapshot.usdc".into(),
            usd_references: vec![],
        });
        p.nodes[0].data.input_dependency_id = Some("snapshot".into());
        p.nodes[0].data.source_conversion = Some(SourceConversion {
            original_dependency_id: original,
            cache_id: "cache".into(),
            revision: 2,
            follow_pin: true,
        });
        let node_id = p.nodes[0].id.clone();
        let saved = serde_json::to_value(&p).unwrap();
        let restored = Project::from_value(saved).unwrap();
        let graph = crate::application::evaluation_graph(&restored, &node_id, false).unwrap();
        assert_eq!(graph["nodes"][0]["inputDependencyId"], "snapshot");
        assert_eq!(graph["nodes"][0]["sourceConversionRevision"], 2);
        assert_eq!(graph["nodes"][0]["sourceConversionPreserveRoot"], true);
        p.nodes[0]
            .data
            .source_conversion
            .as_mut()
            .unwrap()
            .original_dependency_id = "invalid".into();
        assert!(p.validate().is_err());
    }

    #[test]
    fn source_replacements_validate_and_round_trip() {
        let mut p = project();
        let node_id = p.nodes[0].id.clone();
        let rules = serde_json::json!([{
            "id": "row",
            "enabled": true,
            "source": {"mode": "prim", "value": "/Scene/Library/Chair"},
            "target": {"mode": "pattern", "value": "Seat*"}
        }]);
        p.nodes[0].data.operation = "source".into();
        p.nodes[0].data.source_replacements = serde_json::from_value(rules.clone()).unwrap();
        p.nodes[0].data.source_pass_through = Some(false);
        let saved = serde_json::to_value(p).unwrap();
        let restored = Project::from_value(saved.clone()).unwrap();
        let graph = crate::application::evaluation_graph(&restored, &node_id, false).unwrap();
        assert_eq!(graph["nodes"][0]["sourceReplacements"], rules);
        assert_eq!(graph["nodes"][0]["sourcePassThrough"], false);
        let mut invalid = saved;
        invalid["nodes"][0]["data"]["sourceReplacements"][0]["source"]["value"] =
            serde_json::json!("/Scene/Library/*");
        assert!(Project::from_value(invalid).is_err());
    }
    #[test]
    fn project_variables_and_source_drivers_round_trip_into_evaluation() {
        let mut p = project();
        p.dependencies[0].path = "I:/nested.sublayer".into();
        let node_id = p.nodes[0].id.clone();
        p.nodes[0].data.operation = "source".into();
        p.nodes[0].data.source_project_follow_pin = true;
        p.nodes[0]
            .data
            .source_variable_overrides
            .insert("child".into(), 2.0);
        p.global_variables.push(ProjectVariable {
            id: "amount".into(),
            name: "Amount".into(),
            value: 3.0,
        });
        p.procedural_graph = Some(serde_json::from_value(serde_json::json!({
            "nodes": [
                {"id":"input","type":"procedural","position":{"x":0,"y":0},
                 "data":{"kind":"global_input","variableId":"amount"}},
                {"id":"output","type":"procedural","position":{"x":1,"y":0},
                 "data":{"kind":"parameter_output","targetNodeId":node_id,"parameter":"global:child"}}
            ],
            "edges": [{"id":"driver","source":"input","target":"output"}]
        })).unwrap());
        let restored = Project::from_value(serde_json::to_value(p).unwrap()).unwrap();
        let graph = crate::application::evaluation_graph(&restored, &node_id, false).unwrap();
        assert_eq!(graph["globalValues"]["amount"], 3.0);
        assert_eq!(graph["nodes"][0]["sourceVariableOverrides"]["child"], 2.0);
        assert_eq!(graph["nodes"][0]["sourceProjectFollowPin"], true);
        assert_eq!(
            graph["proceduralGraph"]["nodes"][1]["data"]["parameter"],
            "global:child"
        );
        let mut invalid = restored;
        invalid.global_variables.clear();
        assert!(
            invalid
                .validate()
                .unwrap_err()
                .contains("Unknown procedural project variable")
        );
    }

    #[test]
    fn validates_procedural_graph_dag_and_rejects_cycles_and_dangling_edges() {
        let mut p = project();
        p.procedural_graph = Some(ProceduralGraph {
            nodes: vec![
                ProceduralNode {
                    id: "n1".into(),
                    kind_type: "procedural".into(),
                    position: Position { x: 0.0, y: 0.0 },
                    data: ProceduralNodeData {
                        kind: "noise2d".into(),
                        label: Some("Noise 2D".into()),
                        params: Some(serde_json::json!({"amplitude": 1.0})),
                        material_x_node_id: None,
                        target_node_id: None,
                        variable_id: None,
                        rule_id: None,
                        parameter: None,
                        mapping_type: None,
                        strength: None,
                        enabled: None,
                    },
                },
                ProceduralNode {
                    id: "out1".into(),
                    kind_type: "procedural".into(),
                    position: Position { x: 240.0, y: 0.0 },
                    data: ProceduralNodeData {
                        kind: "output".into(),
                        label: Some("Output".into()),
                        params: None,
                        material_x_node_id: Some("mx1".into()),
                        target_node_id: None,
                        variable_id: None,
                        rule_id: Some("r1".into()),
                        parameter: Some("base_color".into()),
                        mapping_type: Some("mix".into()),
                        strength: Some(0.75),
                        enabled: Some(true),
                    },
                },
            ],
            edges: vec![ProceduralEdge {
                id: "e1".into(),
                source: "n1".into(),
                source_handle: Some("out".into()),
                target: "out1".into(),
                target_handle: Some("in".into()),
            }],
        });
        let val = serde_json::to_value(&p).unwrap();
        let restored = Project::from_value(val).unwrap();
        assert!(restored.procedural_graph.is_some());

        // Dangling edge
        let mut bad_dangling = project();
        bad_dangling.procedural_graph = Some(ProceduralGraph {
            nodes: p.procedural_graph.as_ref().unwrap().nodes.clone(),
            edges: vec![ProceduralEdge {
                id: "e1".into(),
                source: "n1".into(),
                source_handle: None,
                target: "missing".into(),
                target_handle: None,
            }],
        });
        assert!(bad_dangling.validate().is_err());

        // Cycle
        let mut bad_cycle = project();
        bad_cycle.procedural_graph = Some(ProceduralGraph {
            nodes: p.procedural_graph.as_ref().unwrap().nodes.clone(),
            edges: vec![
                ProceduralEdge {
                    id: "e1".into(),
                    source: "n1".into(),
                    source_handle: None,
                    target: "out1".into(),
                    target_handle: None,
                },
                ProceduralEdge {
                    id: "e2".into(),
                    source: "out1".into(),
                    source_handle: None,
                    target: "n1".into(),
                    target_handle: None,
                },
            ],
        });
        assert!(bad_cycle.validate().is_err());

        // Unknown kind
        let mut bad_kind = project();
        let mut pg = p.procedural_graph.clone().unwrap();
        pg.nodes[0].data.kind = "not_a_node".into();
        bad_kind.procedural_graph = Some(pg);
        assert!(bad_kind.validate().is_err());
    }
    #[test]
    fn animation_settings_round_trip_into_domain_evaluation() {
        let mut p = project();
        p.nodes[0].data.operation = "animation".into();
        let value = serde_json::json!({
            "objects": [{"id":"fly","name":"Fly","algorithmId":"example.fly","version":"1.7",
                "parameters":{"range":[1,2,3]},"startFrame":1,"endFrame":9,"playback":"loop",
                "variation":"vary","seed":13}],
            "assignments": [{"id":"rule","enabled":true,"query":"Bat.*","searchType":"regex","objectId":"fly"}],
        });
        p.nodes[0].data.animation = Some(value.clone());
        let reopened: Project = serde_json::from_slice(&serde_json::to_vec(&p).unwrap()).unwrap();
        reopened.validate().unwrap();
        let graph =
            crate::application::evaluation_graph(&reopened, &reopened.nodes[0].id, false).unwrap();
        assert_eq!(graph["nodes"][0]["animation"], value);
        let mut invalid = reopened;
        invalid.nodes[0].data.animation.as_mut().unwrap()["assignments"][0]["objectId"] =
            serde_json::json!("missing");
        assert!(invalid.validate().is_err());
    }

    #[test]
    fn pose_library_validates_and_survives_domain_graph() {
        let mut p = project();
        p.nodes[0].data.operation = "pose".into();
        p.nodes[0].data.pose = Some(PoseSettings {
            mappings: vec![PoseMapping {
                enabled: true,
                id: "body".into(),
                skeleton_path: "/Scene/Rig/Skeleton".into(),
                entry_id: Some("clip".into()),
                retarget: None,
            }],
            entries: vec![PoseEntry {
                id: "clip".into(),
                name: "Walk".into(),
                joints: None,
                blend_shapes: vec![],
                blend_shape_weights: vec![],
                facial_controls: None,
                dependency_id: p.nodes[0].data.input_dependency_id.clone(),
                animation_path: "/Rig/Animation".into(),
                mode: "clip".into(),
                pose_time: 13.0,
                bvh: None,
            }],
        });
        p.validate().unwrap();
        let saved = serde_json::to_value(&p).unwrap();
        let restored = Project::from_value(saved).unwrap();
        assert_eq!(restored.nodes[0].data.pose, p.nodes[0].data.pose);
        let graph = crate::application::evaluation_graph(&p, &p.nodes[0].id, false).unwrap();
        assert_eq!(graph["nodes"][0]["pose"]["mappings"][0]["entryId"], "clip");
        p.nodes[0].data.pose.as_mut().unwrap().mappings[0].entry_id = Some("missing".into());
        assert!(p.validate().is_err());
    }

    #[test]
    fn bvh_pose_retarget_persists_exact_paths_and_checks_motion_roles() {
        let mut p = project();
        p.nodes[0].data.operation = "pose".into();
        p.nodes[0].data.pose = Some(
            serde_json::from_value(serde_json::json!({
                "entries": [{
                    "id": "clip", "name": "Walk",
                    "animationPath": "/Scene/Motion/Animation", "mode": "clip", "poseTime": 0,
                    "bvh": {"metersPerUnit": 0.01, "upAxis": "Y", "forwardAxis": "Z", "referenceFrame": null}
                }],
                "mappings": [{
                    "id": "body", "skeletonPath": "/Scene/Rig/Skeleton", "entryId": "clip",
                    "retarget": {
                        "rootMotion": "preserveDistance", "horizontalScale": 0.75, "verticalScale": 1.0,
                        "joints": [{"role": "pelvis", "source": "Actor/Hips", "target": "root/pelvis"}]
                    }
                }]
            }))
            .unwrap(),
        );
        let restored = Project::from_value(serde_json::to_value(&p).unwrap()).unwrap();
        assert_eq!(restored.nodes[0].data.pose, p.nodes[0].data.pose);
        let graph = crate::application::evaluation_graph(&restored, &p.nodes[0].id, false).unwrap();
        assert_eq!(
            graph["nodes"][0]["pose"]["mappings"][0]["retarget"]["joints"][0]["target"],
            "root/pelvis"
        );
        let mapping = p.nodes[0].data.pose.as_mut().unwrap().mappings[0]
            .retarget
            .as_mut()
            .unwrap();
        mapping.root_motion = "scaleToCharacter".into();
        assert!(p.validate().is_err());
    }

    #[test]
    fn character_head_grooms_validate_and_round_trip() {
        let mut p = project();
        let dep_id = p.nodes[0].data.input_dependency_id.clone();
        p.nodes[0].data.operation = "character".into();
        p.nodes[0].data.character = Some(CharacterSettings {
            base_skeleton_path: "/Scene/Char/Skeleton".into(),
            skeleton_merges: vec![],
            animation_overrides: vec![],
            joint_attachments: vec![],
            skeleton_bindings: vec![],
            clothing_body_path: String::new(),
            skinned_clothing: vec![],
            cloth_caches: vec![],
            head_grooms: vec![
                CharacterHeadGroom {
                    id: "hg-1".into(),
                    enabled: true,
                    source_mode: "file".into(),
                    dependency_id: dep_id.clone(),
                    target_query: "".into(),
                    attach_mode: "joint".into(),
                    skeleton_path: "".into(),
                    head_joint_name: "head".into(),
                    preserve_rest_position: true,
                    head_mesh_path: "".into(),
                    axis: "preserve".into(),
                    front_axis: "preserve".into(),
                    scale: 1.0,
                    offset_translation: [0.0, 0.0, 0.0],
                    offset_rotation: [0.0, 0.0, 0.0],
                    offset_scale: [1.0, 1.0, 1.0],
                },
                CharacterHeadGroom {
                    id: "hg-2".into(),
                    enabled: true,
                    source_mode: "upstream".into(),
                    dependency_id: None,
                    target_query: "*Eyebrows*".into(),
                    attach_mode: "surface".into(),
                    skeleton_path: "".into(),
                    head_joint_name: "".into(),
                    preserve_rest_position: true,
                    head_mesh_path: "/Scene/Char/head_lod0_mesh".into(),
                    axis: "preserve".into(),
                    front_axis: "preserve".into(),
                    scale: 1.0,
                    offset_translation: [0.0, 0.0, 0.0],
                    offset_rotation: [0.0, 0.0, 0.0],
                    offset_scale: [1.0, 1.0, 1.0],
                },
            ],
        });
        p.validate().unwrap();
        let saved = serde_json::to_value(&p).unwrap();
        let restored = Project::from_value(saved).unwrap();
        assert_eq!(restored.nodes[0].data.character, p.nodes[0].data.character);
        let graph = crate::application::evaluation_graph(&p, &p.nodes[0].id, false).unwrap();
        assert_eq!(
            graph["nodes"][0]["character"]["headGrooms"][0]["id"],
            "hg-1"
        );

        // Invalid attach_mode rejected
        p.nodes[0].data.character.as_mut().unwrap().head_grooms[0].attach_mode = "invalid".into();
        assert!(p.validate().is_err());

        // Missing file dependency rejected
        p.nodes[0].data.character.as_mut().unwrap().head_grooms[0].attach_mode = "joint".into();
        p.nodes[0].data.character.as_mut().unwrap().head_grooms[0].dependency_id =
            Some("missing-dep".into());
        assert!(p.validate().is_err());
    }

    #[test]
    fn scene_camera_overrides_are_sparse_and_validate() {
        let mut p = project();
        p.nodes[0].data.operation = "camera".into();
        let overrides = serde_json::json!({"/Scene/Shot/Camera": {"focalLength": 65.0}});
        p.nodes[0].data.camera_overrides = Some(serde_json::from_value(overrides.clone()).unwrap());
        p.validate().unwrap();
        let restored: Project = serde_json::from_value(serde_json::to_value(&p).unwrap()).unwrap();
        assert_eq!(
            serde_json::to_value(restored.nodes[0].data.camera_overrides.as_ref()).unwrap(),
            overrides
        );
        p.nodes[0].data.camera_overrides = Some(
            serde_json::from_value(serde_json::json!({
                "/Scene/Shot/Camera": {"clippingRange": [100.0, 1.0]}
            }))
            .unwrap(),
        );
        assert!(p.validate().is_err());
    }

    #[test]
    fn orthographic_camera_views_validate_and_round_trip() {
        let mut p = project();
        p.viewport.camera = Some(ViewportCamera {
            yaw: 0.0,
            pitch: 90.0,
            zoom: 1.0,
            pan_x: 0.0,
            pan_y: 0.0,
            projection: Some("orthographic".into()),
            fov: Some(45.0),
            dof_enabled: Some(false),
            focus_distance: Some(5.0),
            f_stop: Some(5.6),
            anchor_center: None,
            anchor_radius: None,
        });
        p.nodes[0].data.operation = "camera".into();
        p.nodes[0].data.camera_views = Some(vec![
            CameraView {
                id: "front-ortho".into(),
                name: "Front Ortho".into(),
                camera: ViewportCamera {
                    yaw: 0.0,
                    pitch: 0.0,
                    zoom: 1.25,
                    pan_x: 0.1,
                    pan_y: -0.1,
                    projection: Some("orthographic".into()),
                    fov: Some(45.0),
                    dof_enabled: None,
                    focus_distance: None,
                    f_stop: None,
                    anchor_center: None,
                    anchor_radius: None,
                },
            },
            CameraView {
                id: "persp-hero".into(),
                name: "Hero Persp".into(),
                camera: ViewportCamera {
                    yaw: 35.0,
                    pitch: 20.0,
                    zoom: 1.0,
                    pan_x: 0.0,
                    pan_y: 0.0,
                    projection: Some("perspective".into()),
                    fov: Some(50.0),
                    dof_enabled: Some(true),
                    focus_distance: Some(3.0),
                    f_stop: Some(2.8),
                    anchor_center: Some([1.0, 2.0, 3.0]),
                    anchor_radius: Some(1.5),
                },
            },
        ]);
        p.validate().unwrap();
        let saved = serde_json::to_value(&p).unwrap();
        let restored = Project::from_value(saved).unwrap();
        assert_eq!(
            restored
                .viewport
                .camera
                .as_ref()
                .and_then(|c| c.projection.as_deref()),
            Some("orthographic")
        );
        assert_eq!(
            restored.nodes[0].data.camera_views,
            p.nodes[0].data.camera_views
        );

        // Reject unknown projection
        p.viewport.camera.as_mut().unwrap().projection = Some("fisheye".into());
        assert!(p.validate().is_err());
    }

    #[test]
    fn character_joint_attachment_axes_validate_and_round_trip() {
        let mut p = project();
        p.nodes[0].data.operation = "character".into();
        p.nodes[0].data.character = Some(
            serde_json::from_value(serde_json::json!({
                "jointAttachments": [
                    {"id": "legacy"},
                    {"id": "prop", "forwardAxis": "-X", "upAxis": "Z", "offsetScale": [100, 100, 100], "mirror": true}
                ]
            }))
            .unwrap(),
        );
        p.validate().unwrap();
        let restored = Project::from_value(serde_json::to_value(&p).unwrap()).unwrap();
        assert_eq!(restored.nodes[0].data.character, p.nodes[0].data.character);

        let attachment = &mut p.nodes[0]
            .data
            .character
            .as_mut()
            .unwrap()
            .joint_attachments[1];
        attachment.up_axis = Some("X".into());
        assert!(p.validate().is_err());
    }

    #[test]
    fn character_skeleton_merges_validate_and_round_trip() {
        let mut p = project();
        p.nodes[0].data.operation = "character".into();
        p.nodes[0].data.character = Some(CharacterSettings {
            base_skeleton_path: "/Scene/Body/Skeleton".into(),
            skeleton_merges: vec![CharacterSkeletonMerge {
                id: "merge-1".into(),
                enabled: true,
                base_skeleton_path: "/Scene/Body/Skeleton".into(),
                attached_skeleton_path: "/Scene/Head/Skeleton".into(),
                align_to_anchor: true,
            }],
            ..CharacterSettings::default()
        });
        p.validate().unwrap();
        let saved = serde_json::to_value(&p).unwrap();
        let restored = Project::from_value(saved).unwrap();
        assert_eq!(restored.nodes[0].data.character, p.nodes[0].data.character);

        // Reject merging a skeleton into itself
        p.nodes[0].data.character.as_mut().unwrap().skeleton_merges[0].attached_skeleton_path =
            "/Scene/Body/Skeleton".into();
        assert!(p.validate().is_err());
    }

    #[test]
    fn pose_facial_controls_validate_and_round_trip() {
        let mut p = project();
        p.nodes[0].data.operation = "pose".into();
        let mut fc = BTreeMap::new();
        fc.insert("CTRL_expressions_mouthSmileL".into(), 0.75);
        fc.insert("CTRL_expressions_mouthSmileR".into(), 0.75);
        p.nodes[0].data.pose = Some(PoseSettings {
            mappings: vec![PoseMapping {
                id: "m1".into(),
                enabled: true,
                skeleton_path: "/Scene/MetaHuman/Skeleton".into(),
                entry_id: Some("e1".into()),
                retarget: None,
            }],
            entries: vec![PoseEntry {
                id: "e1".into(),
                name: "Smile".into(),
                dependency_id: None,
                animation_path: String::new(),
                mode: "pose".into(),
                pose_time: 0.0,
                bvh: None,
                joints: Some(vec![PoseJoint {
                    name: "root".into(),
                    translation: [0.0, 0.0, 0.0],
                    rotation: [1.0, 0.0, 0.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                    rotation_offset: [0.0, 0.0, 0.0],
                    translation_offset: [0.0, 0.0, 0.0],
                }]),
                blend_shapes: vec![],
                blend_shape_weights: vec![],
                facial_controls: Some(fc),
            }],
        });
        p.validate().unwrap();
        let saved = serde_json::to_value(&p).unwrap();
        let restored = Project::from_value(saved).unwrap();
        assert_eq!(restored.nodes[0].data.pose, p.nodes[0].data.pose);

        // Reject out-of-range facial control value
        p.nodes[0].data.pose.as_mut().unwrap().entries[0]
            .facial_controls
            .as_mut()
            .unwrap()
            .insert("CTRL_expressions_jawOpen".into(), 2.5);
        assert!(p.validate().is_err());
    }

    #[test]
    fn globalskin_settings_validate_and_round_trip() {
        let mut p = project();
        p.nodes[0].data.operation = "globalskin".into();
        p.nodes[0].data.global_skin = Some(GlobalSkinSettings {
            plugin_folder: r"C:\Users\Test\global_skin".into(),
            head_target_query: "/Scene/Character/MeshA, /Scene/Character/MeshC".into(),
            body_target_query: "/Scene/Character/MeshB".into(),
            skin_tone: 3,
            pore_preset: 2,
            freckles_strength: 0.4,
            eyeliner_style: 1,
            ..GlobalSkinSettings::default()
        });
        p.validate().unwrap();
        let saved = serde_json::to_value(&p).unwrap();
        let restored = Project::from_value(saved).unwrap();
        assert_eq!(
            restored.nodes[0].data.global_skin,
            p.nodes[0].data.global_skin
        );

        // Reject invalid skin tone
        p.nodes[0].data.global_skin.as_mut().unwrap().skin_tone = 9;
        assert!(p.validate().is_err());
    }

    #[test]
    fn save_rotates_up_to_three_sublayer_backups_and_loads_them() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("scene.sublayer");
        let file_str = file.to_string_lossy().to_string();

        let save_version = |label: &str| {
            let mut p = project();
            p.nodes[0].data.label = label.into();
            save(&file_str, &p).unwrap();
        };

        // Initial save: no backup created yet
        save_version("v1");
        assert!(!dir.path().join("scene.1.sublayer.bak").exists());

        // Second save: v1 moves to .1.sublayer.bak
        save_version("v2");
        assert_eq!(
            load(&dir.path().join("scene.1.sublayer.bak").to_string_lossy())
                .unwrap()
                .nodes[0]
                .data
                .label,
            "v1"
        );
        assert!(!dir.path().join("scene.2.sublayer.bak").exists());

        // Third save: v2 -> .1, v1 -> .2
        save_version("v3");
        assert_eq!(
            load(&dir.path().join("scene.1.sublayer.bak").to_string_lossy())
                .unwrap()
                .nodes[0]
                .data
                .label,
            "v2"
        );
        assert_eq!(
            load(&dir.path().join("scene.2.sublayer.bak").to_string_lossy())
                .unwrap()
                .nodes[0]
                .data
                .label,
            "v1"
        );
        assert!(!dir.path().join("scene.3.sublayer.bak").exists());

        // Fourth save: v3 -> .1, v2 -> .2, v1 -> .3
        save_version("v4");
        assert_eq!(
            load(&dir.path().join("scene.1.sublayer.bak").to_string_lossy())
                .unwrap()
                .nodes[0]
                .data
                .label,
            "v3"
        );
        assert_eq!(
            load(&dir.path().join("scene.2.sublayer.bak").to_string_lossy())
                .unwrap()
                .nodes[0]
                .data
                .label,
            "v2"
        );
        assert_eq!(
            load(&dir.path().join("scene.3.sublayer.bak").to_string_lossy())
                .unwrap()
                .nodes[0]
                .data
                .label,
            "v1"
        );

        // Fifth save: v4 -> .1, v3 -> .2, v2 -> .3 (v1 evicted; no .4 created)
        save_version("v5");
        assert_eq!(load(&file_str).unwrap().nodes[0].data.label, "v5");
        assert_eq!(
            load(&dir.path().join("scene.1.sublayer.bak").to_string_lossy())
                .unwrap()
                .nodes[0]
                .data
                .label,
            "v4"
        );
        assert_eq!(
            load(&dir.path().join("scene.2.sublayer.bak").to_string_lossy())
                .unwrap()
                .nodes[0]
                .data
                .label,
            "v3"
        );
        assert_eq!(
            load(&dir.path().join("scene.3.sublayer.bak").to_string_lossy())
                .unwrap()
                .nodes[0]
                .data
                .label,
            "v2"
        );
        assert!(!dir.path().join("scene.4.sublayer.bak").exists());
    }

    #[test]
    fn group_mode_validation_accepts_reparent_and_merge_and_rejects_invalid() {
        let mut p = project();
        p.nodes[0].data.operation = "group".into();
        p.nodes[0].data.group_name = Some("Props".into());
        p.nodes[0].data.group_mode = Some("reparent".into());
        assert!(p.validate().is_ok());
        p.nodes[0].data.group_mode = Some("merge".into());
        assert!(p.validate().is_ok());
        let graph = crate::application::evaluation_graph(&p, &p.nodes[0].id, false).unwrap();
        assert_eq!(graph["nodes"][0]["groupMode"], "merge");
        p.nodes[0].data.group_mode = Some("invalid".into());
        assert!(p.validate().is_err());
    }
}
