import { useEffect, useMemo, useState } from "react";
import type { EyebrowSplinePoint } from "./fileRegistry";

type Vec3 = [number, number, number];

function projectPoint(p: Vec3, matrix: number[][], width: number, height: number): { x: number; y: number; visible: boolean } {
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

export interface EyebrowOverlayConfig {
  nodeId: string;
  label?: string;
  points: EyebrowSplinePoint[];
  mirrorEnabled: boolean;
  mirrorAxis: "x" | "y" | "z";
  editing: boolean;
  onCommitPoints: (points: EyebrowSplinePoint[], prim?: string | null) => void;
}

function pointToSegmentDistSq(px: number, py: number, ax: number, ay: number, bx: number, by: number): number {
  const dx = bx - ax;
  const dy = by - ay;
  const len2 = dx * dx + dy * dy;
  if (len2 < 1e-6) return (px - ax) * (px - ax) + (py - ay) * (py - ay);
  const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / len2));
  const cx = ax + t * dx;
  const cy = ay + t * dy;
  return (px - cx) * (px - cx) + (py - cy) * (py - cy);
}

export function EyebrowViewportOverlay({
  overlay,
  matrix,
  width,
  height,
  pick,
}: {
  overlay: EyebrowOverlayConfig;
  matrix: number[][];
  width: number;
  height: number;
  pick: (clientX: number, clientY: number) => Promise<{ prim?: string | null; point?: [number, number, number] | null } | null>;
}) {
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null);
  const [draggingIdx, setDraggingIdx] = useState<number | null>(null);
  const [dragSvgPos, setDragSvgPos] = useState<{ x: number; y: number } | null>(null);
  const [shiftDown, setShiftDown] = useState(false);

  const points: EyebrowSplinePoint[] = overlay.points || [];

  useEffect(() => {
    if (!overlay.editing) {
      setShiftDown(false);
      return;
    }
    const down = (e: KeyboardEvent) => { if (e.key === "Shift") setShiftDown(true); };
    const up = (e: KeyboardEvent) => { if (e.key === "Shift") setShiftDown(false); };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
    };
  }, [overlay.editing]);

  useEffect(() => {
    if (selectedIdx !== null && selectedIdx >= points.length) {
      setSelectedIdx(points.length ? points.length - 1 : null);
    }
  }, [points.length, selectedIdx]);

  useEffect(() => {
    if (!overlay.editing) return;
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if ((e.key === "Delete" || e.key === "Backspace") && selectedIdx !== null) {
        e.preventDefault();
        overlay.onCommitPoints(points.filter((_, i) => i !== selectedIdx));
        setSelectedIdx(null);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [overlay, selectedIdx, points]);

  const projected = useMemo(
    () =>
      points.map((pt, idx) => {
        if (draggingIdx === idx && dragSvgPos) {
          return { x: dragSvgPos.x, y: dragSvgPos.y, visible: true };
        }
        return projectPoint(pt.worldPos, matrix, width, height);
      }),
    [points, matrix, width, height, draggingIdx, dragSvgPos],
  );

  const mirroredProjected = useMemo(() => {
    if (!overlay.mirrorEnabled) return [];
    const axisIdx = overlay.mirrorAxis === "y" ? 1 : overlay.mirrorAxis === "z" ? 2 : 0;
    return points.map((pt) => {
      const mp: Vec3 = [pt.worldPos[0], pt.worldPos[1], pt.worldPos[2]];
      mp[axisIdx] = -mp[axisIdx];
      return projectPoint(mp, matrix, width, height);
    });
  }, [points, overlay.mirrorEnabled, overlay.mirrorAxis, matrix, width, height]);

  const polylineStr = projected
    .filter((p) => p.visible)
    .map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`)
    .join(" ");

  const mirroredStr = mirroredProjected
    .filter((p) => p.visible)
    .map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`)
    .join(" ");

  if (!overlay.editing) return null;

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="none"
      style={{
        position: "absolute",
        inset: 0,
        width: "100%",
        height: "100%",
        pointerEvents: shiftDown ? "auto" : "none",
        cursor: shiftDown ? "crosshair" : "default",
        zIndex: 18,
      }}
      onPointerDown={async (e) => {
        if (!e.shiftKey || e.button !== 0) return;
        e.stopPropagation();
        e.preventDefault();
        const svg = e.currentTarget;
        const rect = svg.getBoundingClientRect();
        const clickX = rect.width > 0 ? ((e.clientX - rect.left) / rect.width) * width : 0;
        const clickY = rect.height > 0 ? ((e.clientY - rect.top) / rect.height) * height : 0;

        // Check if click is near an existing spline segment -> insert between those two points
        let insertIdx: number | null = null;
        if (projected.length >= 2) {
          let bestDist2 = 18 * 18;
          for (let i = 0; i < projected.length - 1; i++) {
            const a = projected[i];
            const b = projected[i + 1];
            if (!a.visible || !b.visible) continue;
            const d2 = pointToSegmentDistSq(clickX, clickY, a.x, a.y, b.x, b.y);
            if (d2 < bestDist2) {
              bestDist2 = d2;
              insertIdx = i + 1;
            }
          }
        }

        const hit = await pick(e.clientX, e.clientY);
        const primStr = String(hit?.prim || "");
        const validMeshHit =
          Boolean(hit?.point) &&
          Boolean(primStr) &&
          !primStr.includes("_Groom") &&
          !primStr.toLowerCase().includes("light") &&
          !primStr.toLowerCase().includes("hdri");
        if (validMeshHit && hit?.point) {
          const newPt: EyebrowSplinePoint = { worldPos: hit.point, widthScale: 1.0 };
          const next = insertIdx !== null ? [...points.slice(0, insertIdx), newPt, ...points.slice(insertIdx)] : [...points, newPt];
          overlay.onCommitPoints(next, primStr || null);
        }
      }}
    >
      {/* Subtle HUD hint (bottom-center so it never covers the top toolbar) */}
      <g>
        <rect x={Math.max(12, width / 2 - 225)} y={Math.max(56, height - 38)} width={450} height={24} rx={5} fill="rgba(12, 16, 20, 0.82)" stroke="rgba(255, 209, 102, 0.35)" />
        <text x={Math.max(22, width / 2)} y={Math.max(72, height - 22)} textAnchor="middle" fill="#ffd166" fontSize={11} fontFamily="system-ui, sans-serif">
          {overlay.label || "Eyebrow Spline"}: Shift+Click mesh to add / curve to insert • Drag • Del to remove
        </text>
      </g>

      {/* Mirrored spline preview */}
      {mirroredProjected.length >= 2 && (
        <polyline
          points={mirroredStr}
          fill="none"
          stroke="rgba(120, 210, 255, 0.45)"
          strokeWidth={1.5}
          strokeDasharray="4 4"
        />
      )}

      {/* Primary spline */}
      {projected.length >= 2 && (
        <polyline
          points={polylineStr}
          fill="none"
          stroke="#ffd166"
          strokeWidth={2}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      )}

      {/* Draggable control point handles */}
      {projected.map((p, idx) => {
        if (!p.visible) return null;
        const isSelected = idx === selectedIdx || idx === draggingIdx;
        const isHead = idx === 0;
        const isTail = idx === points.length - 1 && points.length > 1;
        const fill = isHead ? "#ffd166" : isTail ? "#4ecdc4" : "#ffffff";
        const r = isSelected ? 7 : 5.5;
        return (
          <g
            key={idx}
            style={{ pointerEvents: "auto", cursor: draggingIdx === idx ? "grabbing" : "grab" }}
            onPointerDown={(e) => {
              e.stopPropagation();
              if (e.button === 2) {
                e.preventDefault();
                overlay.onCommitPoints(points.filter((_, i) => i !== idx));
                return;
              }
              setSelectedIdx(idx);
              setDraggingIdx(idx);
              (e.currentTarget as SVGGElement).setPointerCapture(e.pointerId);
            }}
            onPointerMove={(e) => {
              if (draggingIdx !== idx) return;
              e.stopPropagation();
              const svg = e.currentTarget.ownerSVGElement;
              if (svg) {
                const rect = svg.getBoundingClientRect();
                if (rect.width > 0 && rect.height > 0) {
                  setDragSvgPos({
                    x: ((e.clientX - rect.left) / rect.width) * width,
                    y: ((e.clientY - rect.top) / rect.height) * height,
                  });
                }
              }
            }}
            onPointerUp={async (e) => {
              if (draggingIdx !== idx) return;
              e.stopPropagation();
              setDraggingIdx(null);
              setDragSvgPos(null);
              try {
                (e.currentTarget as SVGGElement).releasePointerCapture(e.pointerId);
              } catch {
                // ignore
              }
              const hit = await pick(e.clientX, e.clientY);
              const primStr = String(hit?.prim || "");
              const validMeshHit =
                Boolean(hit?.point) &&
                Boolean(primStr) &&
                !primStr.includes("_Groom") &&
                !primStr.toLowerCase().includes("light") &&
                !primStr.toLowerCase().includes("hdri");
              if (validMeshHit && hit?.point) {
                const next = points.map((p, i) => (i === idx ? { ...p, worldPos: hit.point!, triIndex: null, barycentric: null } : p));
                overlay.onCommitPoints(next, primStr || null);
              }
            }}
            onWheel={(e) => {
              if (!e.altKey) return;
              e.stopPropagation();
              e.preventDefault();
              const delta = e.deltaY < 0 ? 0.1 : -0.1;
              const next = points.map((p, i) => (i === idx ? { ...p, widthScale: Math.max(0.2, Math.min(2.5, (p.widthScale ?? 1) + delta)) } : p));
              overlay.onCommitPoints(next);
            }}
            onContextMenu={(e) => {
              e.preventDefault();
              e.stopPropagation();
            }}
          >
            <circle
              cx={p.x}
              cy={p.y}
              r={r + 4}
              fill="transparent"
            />
            <circle
              cx={p.x}
              cy={p.y}
              r={r}
              fill={fill}
              stroke={isSelected ? "#ff6b6b" : "#11161c"}
              strokeWidth={isSelected ? 2 : 1.5}
            />
          </g>
        );
      })}
    </svg>
  );
}
