import { invoke, isTauri } from "@tauri-apps/api/core";
import { useState } from "react";
import {
  graphPreview, type BackgroundParallax, type CameraWorldTransform,
  type SceneCameraOverride, type StoredProject, type Transform, type ViewportCamera,
} from "./fileRegistry";
import { eulerXYZToQuat, quatRotateVec } from "./poseRigSolver";
import type { OutputSettings } from "./OutputInspector";

type CameraPose = CameraWorldTransform & { verticalFov: number };
type ScannedCamera = {
  path: string;
  settings: SceneCameraOverride;
  worldTransform: CameraWorldTransform;
  backdropReference: boolean;
};

function facadePivot(settings: BackgroundParallax): Transform["translation"] {
  const tangent = Math.tan(settings.verticalFov * Math.PI / 360);
  const depth = settings.cameraHeight / (tangent * (1 - 2 * settings.groundBreak));
  return [0, settings.cameraHeight, -depth];
}

export function withBackdropGizmoPivot(transform: Transform, settings: BackgroundParallax): Transform {
  if (transform.pivot) return transform;
  const pivot = facadePivot(settings);
  const scaled: Transform["translation"] = [
    pivot[0] * transform.scale[0], pivot[1] * transform.scale[1], pivot[2] * transform.scale[2],
  ];
  const moved = quatRotateVec(eulerXYZToQuat(transform.rotation), scaled);
  return {
    ...transform,
    pivot,
    translation: [
      transform.translation[0] + moved[0] - pivot[0],
      transform.translation[1] + moved[1] - pivot[1],
      transform.translation[2] + moved[2] - pivot[2],
    ],
  };
}

function savedCameraPose(camera: ViewportCamera, aspect: number): CameraPose | undefined {
  const { anchorCenter, anchorRadius, yaw, pitch, panX, panY, zoom } = camera;
  if (!anchorCenter || !anchorRadius || camera.projection === "orthographic") return;
  const rotation: CameraWorldTransform["rotate"] = [-pitch, yaw, 0];
  // The viewport fits distance with a 45° reference lens before applying the shot FOV.
  const fit = Math.sin(Math.atan(Math.tan(Math.PI / 8) * Math.min(aspect, 1)));
  const offset = quatRotateVec(eulerXYZToQuat(rotation), [
    panX * anchorRadius, panY * anchorRadius, zoom * 1.15 * anchorRadius / fit,
  ]);
  return {
    translate: [
      anchorCenter[0] + offset[0], anchorCenter[1] + offset[1], anchorCenter[2] + offset[2],
    ],
    rotate: rotation,
    verticalFov: camera.fov ?? 45,
  };
}

function usdCameraPose(camera: ScannedCamera): CameraPose | undefined {
  const { settings } = camera;
  if (settings.projection !== "perspective" || !settings.verticalAperture || !settings.focalLength
      || settings.horizontalApertureOffset || settings.verticalApertureOffset) return;
  return {
    ...camera.worldTransform,
    verticalFov: 360 / Math.PI * Math.atan(settings.verticalAperture / (2 * settings.focalLength)),
  };
}

export function BackdropCameraAlignment({ project, previewId, frame, settings, onAlign }: {
  project: StoredProject;
  previewId: string | null;
  frame: number;
  settings: BackgroundParallax;
  onAlign: (transform: Transform, settings: BackgroundParallax) => void;
}) {
  const [selected, setSelected] = useState("");
  const [scan, setScan] = useState<{ target: string; frame: number; cameras: ScannedCamera[] }>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const output = project.nodes.find((node) => node.id === previewId && node.data.operation === "output")
    ?? project.nodes.find((node) => node.data.operation === "output");
  const target = project.nodes.find((node) => node.id === previewId && node.data.operation !== "backgroundPlane")
    ?? output;
  const outputSettings = (output?.data as { outputSettings?: OutputSettings } | undefined)?.outputSettings;
  const aspect = (outputSettings?.width ?? 1920) / (outputSettings?.height ?? 1080);
  const saved = project.nodes.filter((node) => node.data.operation === "camera").flatMap((node) => {
    const views = node.data.cameraViews ?? (node.data.camera ? [{ id: "default", name: "Camera 1", camera: node.data.camera }] : []);
    return views.map((view) => ({
      id: `saved:${node.id}::${view.id}`, label: `${node.data.label} / ${view.name}`,
      pose: savedCameraPose(view.camera, aspect),
    }));
  });
  const scene = scan?.target === target?.id && scan?.frame === frame ? scan?.cameras ?? [] : [];
  const available = [...saved, ...scene.map((camera) => ({
    id: `usd:${camera.path}`, label: camera.path, pose: usdCameraPose(camera),
  }))];
  const supported = (pose?: CameraPose) => pose && pose.verticalFov >= 15 && pose.verticalFov <= 100;
  const defaultId = `saved:${outputSettings?.cameraNodeId}`;
  const camera = available.find(({ id }) => id === selected)
    ?? available.find(({ id, pose }) => id === defaultId && supported(pose))
    ?? available.find(({ pose }) => supported(pose));
  const pose = camera?.pose;

  async function scanCameras() {
    if (!target) return;
    setBusy(true);
    setError("");
    setScan(undefined);
    try {
      const result = await invoke<{ cameras: ScannedCamera[] }>("usd_request", {
        request: { operation: "inspect_stage_cameras", graph: JSON.parse(graphPreview(project, target.id)), frame, reload: true },
      });
      setScan({ target: target.id, frame, cameras: result.cameras.filter((entry) => !entry.backdropReference) });
    } catch (reason) {
      setError(String(reason));
    } finally {
      setBusy(false);
    }
  }

  return <>
    <label>
      Align to camera
      <select value={camera?.id ?? ""} onChange={(event) => setSelected(event.currentTarget.value)}>
        <option value="" disabled>Select a perspective camera</option>
        {available.map(({ id, label, pose: entry }) => (
          <option key={id} value={id} disabled={!supported(entry)}>{label}{!supported(entry) ? " (unsupported projection)" : ""}</option>
        ))}
      </select>
    </label>
    <div className="app-section-heading">
      <button type="button" disabled={!target || !isTauri() || busy} onClick={() => void scanCameras()}>
        {busy ? "Scanning…" : "Scan scene cameras"}
      </button>
      <button type="button" disabled={!supported(pose)} onClick={() => {
        if (!pose) return;
        const rotation = eulerXYZToQuat(pose.rotate);
        const aligned = { ...settings, verticalFov: pose.verticalFov };
        const height = quatRotateVec(rotation, [0, settings.cameraHeight, 0]);
        onAlign(withBackdropGizmoPivot({
          translation: [
            pose.translate[0] - height[0], pose.translate[1] - height[1], pose.translate[2] - height[2],
          ],
          rotation: pose.rotate, scale: [1, 1, 1],
        }, aligned), aligned);
      }}>Align backdrop</button>
    </div>
    {error && <p role="alert">{error}</p>}
    {scan && !busy && !scene.length && <p className="hint">No scene cameras found at this frame. Saved camera views are listed separately.</p>}
  </>;
}
