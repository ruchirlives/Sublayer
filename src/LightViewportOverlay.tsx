import { useEffect, useMemo, useState } from "react";
import type { LightOverride, Transform, ViewportCamera } from "./fileRegistry";
import { TransformGizmo } from "./TransformGizmo";

type Vec3 = [number, number, number];
type Mat3 = [Vec3, Vec3, Vec3];

const DEG2RAD = Math.PI / 180;

function round4(n: number): number {
  return Math.round(n * 10000) / 10000;
}

function mat3FromEulerXYZ(rotDeg: Vec3): Mat3 {
  const rx = rotDeg[0] * DEG2RAD;
  const ry = rotDeg[1] * DEG2RAD;
  const rz = rotDeg[2] * DEG2RAD;
  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cz = Math.cos(rz), sz = Math.sin(rz);
  return [
    [cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz],
    [cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz],
    [-sy, sx * cy, cx * cy],
  ];
}

function mulMat3Vec(m: Mat3, v: Vec3): Vec3 {
  return [
    m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
    m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
    m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
  ];
}

function addVec(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function scaleVec(v: Vec3, s: number): Vec3 {
  return [v[0] * s, v[1] * s, v[2] * s];
}

function rgbCss(color?: [number, number, number] | null, enabled = true): string {
  if (!enabled) return "#7a8c92";
  if (!color || color.length < 3) return "#ffd57a";
  const r = Math.round(Math.max(0, Math.min(1, color[0])) * 255);
  const g = Math.round(Math.max(0, Math.min(1, color[1])) * 255);
  const b = Math.round(Math.max(0, Math.min(1, color[2])) * 255);
  // Keep pure white slightly warm/visible against bright viewports
  if (r > 245 && g > 245 && b > 245) return "#ffe39a";
  return `rgb(${r}, ${g}, ${b})`;
}

export interface LightOverlayConfig {
  nodeId: string;
  lights: LightOverride[];
  globalScale: number;
  onUpdateLight: (lightId: string, patch: Partial<LightOverride>) => void;
  onCommit: () => void;
}

export function LightViewportOverlay({
  overlay,
  matrix,
  camera,
  upAxis,
  width,
  height,
  anchorCenter,
  anchorRadius,
  interactive,
  onInteractingChange,
}: {
  overlay: LightOverlayConfig;
  matrix: number[][];
  camera: ViewportCamera;
  upAxis: "Y" | "Z";
  width: number;
  height: number;
  anchorCenter: Vec3;
  anchorRadius: number;
  interactive: boolean;
  onInteractingChange?: (interacting: boolean) => void;
}) {
  const [selectedId, setSelectedId] = useState<string>("");
  const safeScale = Number.isFinite(overlay.globalScale) && overlay.globalScale > 0 ? overlay.globalScale : 1;

  useEffect(() => {
    if (!overlay.lights.length) {
      if (selectedId) setSelectedId("");
      return;
    }
    if (!overlay.lights.some((l) => l.id === selectedId)) {
      setSelectedId(overlay.lights[0].id);
    }
  }, [overlay.lights, selectedId]);

  const project = useMemo(() => {
    return (point: Vec3): [number, number] | null => {
      const x = point[0] * matrix[0][0] + point[1] * matrix[1][0] + point[2] * matrix[2][0] + matrix[3][0];
      const y = point[0] * matrix[0][1] + point[1] * matrix[1][1] + point[2] * matrix[2][1] + matrix[3][1];
      const w = point[0] * matrix[0][3] + point[1] * matrix[1][3] + point[2] * matrix[2][3] + matrix[3][3];
      if (!Number.isFinite(w) || w <= 1e-5) return null;
      return [(0.5 + 0.5 * (x / w)) * width, (0.5 - 0.5 * (y / w)) * height];
    };
  }, [matrix, width, height]);

  function circlePath(center: Vec3, uAxis: Vec3, vAxis: Vec3, r: number, segs = 32): string {
    if (!(r > 0)) return "";
    let d = "";
    let penDown = false;
    for (let i = 0; i <= segs; i++) {
      const a = (i / segs) * Math.PI * 2;
      const pt = addVec(center, addVec(scaleVec(uAxis, Math.cos(a) * r), scaleVec(vAxis, Math.sin(a) * r)));
      const p2 = project(pt);
      if (!p2) {
        penDown = false;
        continue;
      }
      d += `${penDown ? "L" : "M"}${p2[0].toFixed(1)},${p2[1].toFixed(1)}`;
      penDown = true;
    }
    return d;
  }

  function rectPath(center: Vec3, uAxis: Vec3, vAxis: Vec3, halfW: number, halfH: number): string {
    const corners: Vec3[] = [
      addVec(center, addVec(scaleVec(uAxis, -halfW), scaleVec(vAxis, -halfH))),
      addVec(center, addVec(scaleVec(uAxis, halfW), scaleVec(vAxis, -halfH))),
      addVec(center, addVec(scaleVec(uAxis, halfW), scaleVec(vAxis, halfH))),
      addVec(center, addVec(scaleVec(uAxis, -halfW), scaleVec(vAxis, halfH))),
    ];
    const pts = corners.map(project);
    if (pts.some((p) => !p)) return "";
    return `M${pts[0]![0].toFixed(1)},${pts[0]![1].toFixed(1)}L${pts[1]![0].toFixed(1)},${pts[1]![1].toFixed(1)}L${pts[2]![0].toFixed(1)},${pts[2]![1].toFixed(1)}L${pts[3]![0].toFixed(1)},${pts[3]![1].toFixed(1)}Z`;
  }

  const selectedLight = overlay.lights.find((l) => l.id === selectedId) ?? null;
  const selectedWorldPos: Vec3 | null = selectedLight
    ? [
        (selectedLight.translate?.[0] ?? 0) * safeScale,
        (selectedLight.translate?.[1] ?? 0) * safeScale,
        (selectedLight.translate?.[2] ?? 0) * safeScale,
      ]
    : null;

  const selectedTransform: Transform | null = selectedLight && selectedWorldPos
    ? {
        translation: selectedWorldPos,
        rotation: selectedLight.rotate ?? [0, 0, 0],
        scale: selectedLight.scale ?? [1, 1, 1],
      }
    : null;

  const defaultDirLen = Math.max(0.4, (anchorRadius || 1) * 0.25);

  return (
    <>
      <svg
        width={width}
        height={height}
        viewBox={`0 0 ${Math.max(1, width)} ${Math.max(1, height)}`}
        aria-label="Light gizmo visualizations"
        style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none", zIndex: 4 }}
      >
        {overlay.lights.map((light) => {
          const isSelected = light.id === selectedId;
          const enabled = light.enabled !== false;
          const color = rgbCss(light.color, enabled);
          const pos: Vec3 = [
            (light.translate?.[0] ?? 0) * safeScale,
            (light.translate?.[1] ?? 0) * safeScale,
            (light.translate?.[2] ?? 0) * safeScale,
          ];
          const rot: Vec3 = light.rotate ?? [0, 0, 0];
          const rotMat = mat3FromEulerXYZ(rot);
          const localX = mulMat3Vec(rotMat, [1, 0, 0]);
          const localY = mulMat3Vec(rotMat, [0, 1, 0]);
          // UsdLux lights emit along local -Z
          const emitDir = mulMat3Vec(rotMat, [0, 0, -1]);
          const lightType = light.lightType || "RectLight";
          const r = Math.max(0.01, (light.radius ?? 0.5) * safeScale);
          const w = Math.max(0.01, (light.width ?? 1.0) * safeScale);
          const h = Math.max(0.01, (light.height ?? 1.0) * safeScale);
          const dirLen = Math.max(defaultDirLen, lightType === "RectLight" ? Math.max(w, h) * 0.9 : r * 2.2);

          const center2d = project(pos);
          const tip2d = project(addVec(pos, scaleVec(emitDir, dirLen)));
          const shortName = light.lightPath.split("/").pop() || light.lightPath;
          const strokeOpacity = isSelected ? 0.95 : 0.55;
          const strokeWidth = isSelected ? 1.8 : 1.2;

          const showDirection = lightType !== "SphereLight" && lightType !== "DomeLight";

          // Arrowhead in 2D
          let arrowHead = "";
          if (showDirection && center2d && tip2d) {
            const dx = tip2d[0] - center2d[0];
            const dy = tip2d[1] - center2d[1];
            const len = Math.hypot(dx, dy);
            if (len > 8) {
              const ux = dx / len, uy = dy / len;
              const px = -uy, py = ux;
              const sz = 7;
              const b1x = tip2d[0] - ux * sz + px * (sz * 0.45);
              const b1y = tip2d[1] - uy * sz + py * (sz * 0.45);
              const b2x = tip2d[0] - ux * sz - px * (sz * 0.45);
              const b2y = tip2d[1] - uy * sz - py * (sz * 0.45);
              arrowHead = `M${tip2d[0].toFixed(1)},${tip2d[1].toFixed(1)}L${b1x.toFixed(1)},${b1y.toFixed(1)}M${tip2d[0].toFixed(1)},${tip2d[1].toFixed(1)}L${b2x.toFixed(1)},${b2y.toFixed(1)}`;
            }
          }

          return (
            <g key={light.id} opacity={enabled ? 1 : 0.45}>
              {/* Shape & Radius Visualizations */}
              {lightType === "SphereLight" && (
                <>
                  <path d={circlePath(pos, [1, 0, 0], [0, 1, 0], r)} fill="none" stroke={color} strokeWidth={strokeWidth} strokeOpacity={strokeOpacity} strokeDasharray="4 3" />
                  <path d={circlePath(pos, [1, 0, 0], [0, 0, 1], r)} fill="none" stroke={color} strokeWidth={strokeWidth} strokeOpacity={strokeOpacity} strokeDasharray="4 3" />
                  <path d={circlePath(pos, [0, 1, 0], [0, 0, 1], r)} fill="none" stroke={color} strokeWidth={strokeWidth} strokeOpacity={strokeOpacity} strokeDasharray="4 3" />
                </>
              )}
              {lightType === "DiskLight" && (
                <path d={circlePath(pos, localX, localY, r)} fill="none" stroke={color} strokeWidth={strokeWidth} strokeOpacity={strokeOpacity} />
              )}
              {lightType === "RectLight" && (
                <path d={rectPath(pos, localX, localY, w * 0.5, h * 0.5)} fill="none" stroke={color} strokeWidth={strokeWidth} strokeOpacity={strokeOpacity} />
              )}
              {lightType === "CylinderLight" && (
                <>
                  <path d={circlePath(addVec(pos, scaleVec(localX, -w * 0.5)), localY, emitDir, r)} fill="none" stroke={color} strokeWidth={strokeWidth} strokeOpacity={strokeOpacity} />
                  <path d={circlePath(addVec(pos, scaleVec(localX, w * 0.5)), localY, emitDir, r)} fill="none" stroke={color} strokeWidth={strokeWidth} strokeOpacity={strokeOpacity} />
                </>
              )}
              {lightType === "DomeLight" && (
                <path d={circlePath(pos, [1, 0, 0], [0, 0, 1], Math.max(defaultDirLen, r))} fill="none" stroke={color} strokeWidth={strokeWidth} strokeOpacity={strokeOpacity * 0.7} strokeDasharray="6 4" />
              )}

              {/* Direction arrow */}
              {showDirection && center2d && tip2d && (
                <>
                  <line
                    x1={center2d[0]}
                    y1={center2d[1]}
                    x2={tip2d[0]}
                    y2={tip2d[1]}
                    stroke={color}
                    strokeWidth={isSelected ? 2 : 1.4}
                    strokeOpacity={strokeOpacity}
                  />
                  {arrowHead && (
                    <path d={arrowHead} fill="none" stroke={color} strokeWidth={isSelected ? 2 : 1.4} strokeLinecap="round" strokeOpacity={strokeOpacity} />
                  )}
                </>
              )}

              {/* Clickable Light Marker + Label */}
              {center2d && (
                <g
                  style={{ pointerEvents: interactive ? "auto" : "none", cursor: "pointer" }}
                  onPointerDown={(e) => {
                    e.stopPropagation();
                    setSelectedId(light.id);
                  }}
                >
                  <circle
                    cx={center2d[0]}
                    cy={center2d[1]}
                    r={isSelected ? 8 : 6}
                    fill="#101a1d"
                    fillOpacity={0.85}
                    stroke={color}
                    strokeWidth={isSelected ? 2.2 : 1.5}
                  />
                  <circle cx={center2d[0]} cy={center2d[1]} r={isSelected ? 3.2 : 2.5} fill={color} />
                  <text
                    x={center2d[0] + 11}
                    y={center2d[1] + 4}
                    fill={isSelected ? "#ffffff" : color}
                    fontSize="11"
                    fontWeight={isSelected ? 600 : 500}
                    style={{ textShadow: "0 1px 3px #000, 0 0 6px #000" }}
                  >
                    {shortName}
                  </text>
                </g>
              )}
            </g>
          );
        })}
      </svg>

      {/* Transform Gizmo for the selected light */}
      {selectedLight && selectedTransform && (
        <TransformGizmo
          transform={selectedTransform}
          camera={camera}
          upAxis={upAxis}
          width={width}
          height={height}
          radius={anchorRadius}
          anchorTranslation={[0, 0, 0]}
          originOffset={[-anchorCenter[0], -anchorCenter[1], -anchorCenter[2]]}
          interactive={interactive}
          onChange={(nextTransform) => {
            overlay.onUpdateLight(selectedLight.id, {
              translate: [
                round4(nextTransform.translation[0] / safeScale),
                round4(nextTransform.translation[1] / safeScale),
                round4(nextTransform.translation[2] / safeScale),
              ],
              rotate: nextTransform.rotation,
              scale: nextTransform.scale,
            });
          }}
          onCommit={overlay.onCommit}
          onInteractingChange={onInteractingChange}
        />
      )}
    </>
  );
}
