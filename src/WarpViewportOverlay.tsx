import { useEffect, useRef, useState } from "react";
import { invoke, isTauri } from "@tauri-apps/api/core";
import type { MetahumanWarpPair, MetahumanWarpSettings } from "./fileRegistry";

type Vec3 = [number, number, number];

const PAIR_COLORS = [
  "#ff6b6b",
  "#4ecdc4",
  "#ffe66d",
  "#a29bfe",
  "#55efc4",
  "#fd79a8",
  "#74b9ff",
  "#fab1a0",
];

export type WarpOverlayConfig = {
  settings: MetahumanWarpSettings;
  onChange: (next: MetahumanWarpSettings) => void;
};

function projectPoint(
  p: Vec3,
  matrix: number[][],
  width: number,
  height: number,
): { x: number; y: number; visible: boolean } {
  if (!matrix || matrix.length < 4) return { x: 0, y: 0, visible: false };
  const x = p[0] * matrix[0][0] + p[1] * matrix[1][0] + p[2] * matrix[2][0] + matrix[3][0];
  const y = p[0] * matrix[0][1] + p[1] * matrix[1][1] + p[2] * matrix[2][1] + matrix[3][1];
  const z = p[0] * matrix[0][2] + p[1] * matrix[1][2] + p[2] * matrix[2][2] + matrix[3][2];
  const w = p[0] * matrix[0][3] + p[1] * matrix[1][3] + p[2] * matrix[2][3] + matrix[3][3];
  if (!Number.isFinite(w) || Math.abs(w) < 1e-6 || w <= 0) {
    return { x: 0, y: 0, visible: false };
  }
  const ndcX = x / w;
  const ndcY = y / w;
  const ndcZ = z / w;
  return {
    x: (ndcX * 0.5 + 0.5) * width,
    y: (0.5 - ndcY * 0.5) * height,
    visible: ndcZ >= -1.2 && ndcZ <= 1.2,
  };
}

export function WarpViewportOverlay({
  overlay,
  graph,
  upAxis,
  matrix,
  width,
  height,
}: {
  overlay: WarpOverlayConfig;
  graph: unknown;
  upAxis?: string;
  matrix: number[][];
  width: number;
  height: number;
  pick?: (
    clientX: number,
    clientY: number,
    opts?: { targetPrim?: string },
  ) => Promise<{ prim?: string | null; point?: Vec3 | null } | null>;
}) {
  const { settings, onChange } = overlay;
  const [dragId, setDragId] = useState<string | null>(null);
  const [meshCache, setMeshCache] = useState<{ pts: Vec3[]; uvs: [number, number][] } | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const latestSettingsRef = useRef(settings);
  latestSettingsRef.current = settings;

  // Fetch the skinned head mesh (pts + UVs) ONCE when the overlay opens — zero worker calls while dragging!
  useEffect(() => {
    if (!isTauri() || !graph) return;
    let cancelled = false;
    void invoke<{ meshPts?: Vec3[]; meshUvs?: [number, number][] }>("usd_request", {
      request: { operation: "resolve_head_uv", graph, upAxis: upAxis || "Y", returnMesh: true },
    })
      .then((res) => {
        if (cancelled || !res?.meshPts?.length || !res?.meshUvs?.length) return;
        setMeshCache({ pts: res.meshPts, uvs: res.meshUvs });
      })
      .catch(() => {
        // Ignore transient compile errors
      });
    return () => {
      cancelled = true;
    };
  }, [graph, upAxis]);

  const pairs = settings.pairs || [];
  if (pairs.length === 0 || width <= 0 || height <= 0 || !meshCache) return null;

  /** Find nearest 3D world point on cached head mesh for a given normalized UV (u, v). */
  function uvToWorld(u: number, v: number): Vec3 {
    const { pts, uvs } = meshCache!;
    let bestIdx = 0;
    let bestD2 = Infinity;
    for (let i = 0; i < uvs.length; i++) {
      const du = uvs[i][0] - u;
      const dv = uvs[i][1] - v;
      const d2 = du * du + dv * dv;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestIdx = i;
      }
    }
    return pts[bestIdx];
  }

  /** Snap a client (mouse) position to the closest FRONT-SURFACE 3D vertex on the cached head mesh (never back of head). */
  function snapClientToHeadMesh(clientX: number, clientY: number): { world: Vec3; uv: [number, number] } | null {
    const svg = svgRef.current;
    if (!svg || !meshCache) return null;
    const rect = svg.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const sx = ((clientX - rect.left) / rect.width) * width;
    const sy = ((clientY - rect.top) / rect.height) * height;
    const { pts, uvs } = meshCache;
    // Pass 1: gather candidates within a 22px screen radius and find the front-most depth (min ndcZ)
    const maxR2 = 22 * 22;
    const candidates: { idx: number; d2: number; ndcZ: number }[] = [];
    let minNdcZ = Infinity;
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      const x = p[0] * matrix[0][0] + p[1] * matrix[1][0] + p[2] * matrix[2][0] + matrix[3][0];
      const y = p[0] * matrix[0][1] + p[1] * matrix[1][1] + p[2] * matrix[2][1] + matrix[3][1];
      const z = p[0] * matrix[0][2] + p[1] * matrix[1][2] + p[2] * matrix[2][2] + matrix[3][2];
      const w = p[0] * matrix[0][3] + p[1] * matrix[1][3] + p[2] * matrix[2][3] + matrix[3][3];
      if (!Number.isFinite(w) || w <= 1e-6) continue;
      const ndcZ = z / w;
      if (ndcZ < -1.1 || ndcZ > 1.1) continue;
      const px = ((x / w) * 0.5 + 0.5) * width;
      const py = (0.5 - (y / w) * 0.5) * height;
      const d2 = (px - sx) * (px - sx) + (py - sy) * (py - sy);
      if (d2 <= maxR2) {
        candidates.push({ idx: i, d2, ndcZ });
        if (ndcZ < minNdcZ) minNdcZ = ndcZ;
      }
    }
    if (candidates.length === 0) return null;
    // Pass 2: keep only front-surface vertices near minNdcZ (rejects back-of-head vertices completely)
    const depthTol = 0.0018;
    let bestIdx = -1;
    let bestD2 = Infinity;
    for (const c of candidates) {
      if (c.ndcZ <= minNdcZ + depthTol && c.d2 < bestD2) {
        bestD2 = c.d2;
        bestIdx = c.idx;
      }
    }
    if (bestIdx < 0) return null;
    return { world: pts[bestIdx], uv: uvs[bestIdx] };
  }

  function moveMarker(pairId: string, clientX: number, clientY: number) {
    const snapped = snapClientToHeadMesh(clientX, clientY);
    if (!snapped) return;
    const cur = latestSettingsRef.current;
    const nextPairs: MetahumanWarpPair[] = cur.pairs.map((p) =>
      p.id === pairId
        ? { ...p, mhX: snapped.uv[0], mhY: snapped.uv[1], worldPos: snapped.world }
        : p,
    );
    onChange({ ...cur, pairs: nextPairs });
  }

  return (
    <svg
      ref={svgRef}
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="none"
      style={{
        position: "absolute",
        inset: 0,
        width: "100%",
        height: "100%",
        pointerEvents: dragId ? "auto" : "none",
        zIndex: 60,
      }}
      onPointerMove={(e) => {
        if (!dragId) return;
        e.stopPropagation();
        moveMarker(dragId, e.clientX, e.clientY);
      }}
      onPointerUp={(e) => {
        if (!dragId) return;
        e.stopPropagation();
        setDragId(null);
      }}
    >
      {pairs.map((p, idx) => {
        const color = PAIR_COLORS[idx % PAIR_COLORS.length];
        const world: Vec3 = uvToWorld(p.mhX, p.mhY);
        const scr = projectPoint(world, matrix, width, height);
        const mirScr =
          settings.mirrorPairs && Math.abs(p.mhX - 0.5) > 0.02
            ? projectPoint(uvToWorld(1.0 - p.mhX, p.mhY), matrix, width, height)
            : null;

        return (
          <g key={p.id}>
            {mirScr && mirScr.visible && (
              <circle
                cx={mirScr.x}
                cy={mirScr.y}
                r={5}
                fill={color}
                fillOpacity={0.55}
                stroke="#111"
                strokeWidth={1.2}
                strokeDasharray="2 2"
                pointerEvents="none"
              />
            )}
            {scr.visible && (
              <g
                style={{ pointerEvents: "auto", cursor: dragId === p.id ? "grabbing" : "grab" }}
                onPointerDown={(e) => {
                  if (e.button === 2) return;
                  e.stopPropagation();
                  svgRef.current?.setPointerCapture?.(e.pointerId);
                  setDragId(p.id);
                  moveMarker(p.id, e.clientX, e.clientY);
                }}
                onContextMenu={(e) => {
                  e.preventDefault();
                  e.stopPropagation();
                  const cur = latestSettingsRef.current;
                  onChange({ ...cur, pairs: cur.pairs.filter((item) => item.id !== p.id) });
                }}
              >
                <title>#{idx + 1} — Drag to move on mesh, right-click to delete</title>
                <circle
                  cx={scr.x}
                  cy={scr.y}
                  r={7}
                  fill={color}
                  stroke="#111"
                  strokeWidth={2}
                />
                <text
                  x={scr.x}
                  y={scr.y + 3.5}
                  textAnchor="middle"
                  fill="#111"
                  fontSize={9}
                  fontWeight={700}
                  pointerEvents="none"
                >
                  {idx + 1}
                </text>
              </g>
            )}
          </g>
        );
      })}
    </svg>
  );
}

