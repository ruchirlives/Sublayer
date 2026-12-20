import { useEffect, useMemo, useRef, useState } from "react";
import type { EyebrowSplinePoint } from "./fileRegistry";

type Vec3 = [number, number, number];
export type SplineMirrorFrame = { origin: Vec3; axes: [Vec3, Vec3, Vec3] };

function projectPointWithDepth(
  p: Vec3,
  matrix: number[][],
  width: number,
  height: number,
): { x: number; y: number; ndcZ: number; visible: boolean } {
  if (!matrix || matrix.length < 4) return { x: 0, y: 0, ndcZ: 0, visible: false };
  const x = p[0] * matrix[0][0] + p[1] * matrix[1][0] + p[2] * matrix[2][0] + matrix[3][0];
  const y = p[0] * matrix[0][1] + p[1] * matrix[1][1] + p[2] * matrix[2][1] + matrix[3][1];
  const z = p[0] * matrix[0][2] + p[1] * matrix[1][2] + p[2] * matrix[2][2] + matrix[3][2];
  const w = p[0] * matrix[0][3] + p[1] * matrix[1][3] + p[2] * matrix[2][3] + matrix[3][3];
  if (!Number.isFinite(w) || Math.abs(w) < 1e-6 || w <= 0) {
    return { x: 0, y: 0, ndcZ: 0, visible: false };
  }
  const ndcX = x / w;
  const ndcY = y / w;
  const ndcZ = z / w;
  return {
    x: (ndcX * 0.5 + 0.5) * width,
    y: (0.5 - ndcY * 0.5) * height,
    ndcZ,
    visible: ndcZ >= -1.2 && ndcZ <= 1.2,
  };
}

function invertMat4(m: number[][]): number[] | null {
  if (!m || m.length < 4) return null;
  const a = [
    m[0][0], m[0][1], m[0][2], m[0][3],
    m[1][0], m[1][1], m[1][2], m[1][3],
    m[2][0], m[2][1], m[2][2], m[2][3],
    m[3][0], m[3][1], m[3][2], m[3][3],
  ];
  const inv = new Array<number>(16);
  inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15] + a[9] * a[7] * a[14] + a[13] * a[6] * a[11] - a[13] * a[7] * a[10];
  inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15] - a[8] * a[7] * a[14] - a[12] * a[6] * a[11] + a[12] * a[7] * a[10];
  inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15] + a[8] * a[7] * a[13] + a[12] * a[5] * a[11] - a[12] * a[7] * a[9];
  inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14] - a[8] * a[6] * a[13] - a[12] * a[5] * a[10] + a[12] * a[6] * a[9];
  inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15] - a[9] * a[3] * a[14] - a[13] * a[2] * a[11] + a[13] * a[3] * a[10];
  inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15] + a[8] * a[3] * a[14] + a[12] * a[2] * a[11] - a[12] * a[3] * a[10];
  inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15] - a[8] * a[3] * a[13] - a[12] * a[1] * a[11] + a[12] * a[3] * a[9];
  inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14] + a[8] * a[2] * a[13] + a[12] * a[1] * a[10] - a[12] * a[2] * a[9];
  inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15] + a[5] * a[3] * a[14] + a[13] * a[2] * a[7] - a[13] * a[3] * a[6];
  inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15] - a[4] * a[3] * a[14] - a[12] * a[2] * a[7] + a[12] * a[3] * a[6];
  inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15] + a[4] * a[3] * a[13] + a[12] * a[1] * a[7] - a[12] * a[3] * a[5];
  inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14] - a[4] * a[2] * a[13] - a[12] * a[1] * a[6] + a[12] * a[2] * a[5];
  inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11] - a[5] * a[3] * a[10] - a[9] * a[2] * a[7] + a[9] * a[3] * a[6];
  inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11] + a[4] * a[3] * a[10] + a[8] * a[2] * a[7] - a[8] * a[3] * a[6];
  inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11] - a[4] * a[3] * a[9] - a[8] * a[1] * a[7] + a[8] * a[3] * a[5];
  inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10] + a[4] * a[2] * a[9] + a[8] * a[1] * a[6] - a[8] * a[2] * a[5];

  const det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
  if (!Number.isFinite(det) || Math.abs(det) < 1e-18) return null;
  const invDet = 1 / det;
  for (let i = 0; i < 16; i++) inv[i] *= invDet;
  return inv;
}

function unprojectAtNdcZ(
  svgX: number,
  svgY: number,
  width: number,
  height: number,
  ndcZ: number,
  matrix: number[][],
): Vec3 | null {
  if (width <= 0 || height <= 0) return null;
  const inv = invertMat4(matrix);
  if (!inv) return null;
  const ndcX = (svgX / width) * 2 - 1;
  const ndcY = 1 - (svgY / height) * 2;
  const rx = ndcX * inv[0] + ndcY * inv[4] + ndcZ * inv[8] + inv[12];
  const ry = ndcX * inv[1] + ndcY * inv[5] + ndcZ * inv[9] + inv[13];
  const rz = ndcX * inv[2] + ndcY * inv[6] + ndcZ * inv[10] + inv[14];
  const rw = ndcX * inv[3] + ndcY * inv[7] + ndcZ * inv[11] + inv[15];
  if (!Number.isFinite(rw) || Math.abs(rw) < 1e-9) return null;
  const wx = rx / rw;
  const wy = ry / rw;
  const wz = rz / rw;
  if (!Number.isFinite(wx) || !Number.isFinite(wy) || !Number.isFinite(wz)) return null;
  return [wx, wy, wz];
}

function isValidMeshHit(
  hit: { prim?: string | null; point?: [number, number, number] | null; mirrorFrame?: SplineMirrorFrame | null } | null,
): hit is { prim: string; point: Vec3; mirrorFrame?: SplineMirrorFrame | null } {
  const primStr = String(hit?.prim || "");
  return (
    Boolean(hit?.point) &&
    Boolean(primStr) &&
    !primStr.includes("_Groom") &&
    !primStr.toLowerCase().includes("light") &&
    !primStr.toLowerCase().includes("hdri")
  );
}

export interface EyebrowOverlayConfig {
  nodeId: string;
  toolKey?: string;
  label?: string;
  targetPrim?: string;
  allowAirDrag?: boolean;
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
  pick: (
    clientX: number,
    clientY: number,
    opts?: { targetPrim?: string },
  ) => Promise<{ prim?: string | null; point?: [number, number, number] | null; mirrorFrame?: SplineMirrorFrame | null } | null>;
}) {
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null);
  const [draggingIdx, setDraggingIdx] = useState<number | null>(null);
  const [dragSvgPos, setDragSvgPos] = useState<{ x: number; y: number } | null>(null);
  const [pendingCommit, setPendingCommit] = useState<{ idx: number; x: number; y: number } | null>(null);
  const [shiftDown, setShiftDown] = useState(false);
  const [draftPoints, setDraftPoints] = useState<EyebrowSplinePoint[] | null>(null);
  const [mirrorFrame, setMirrorFrame] = useState<SplineMirrorFrame | null>(null);
  const [draftPrim, setDraftPrim] = useState<string | null>(null);

  const overlayRef = useRef(overlay);
  overlayRef.current = overlay;
  const matrixRef = useRef(matrix);
  matrixRef.current = matrix;
  const draftPointsRef = useRef<EyebrowSplinePoint[] | null>(null);
  draftPointsRef.current = draftPoints;
  const draftPrimRef = useRef<string | null>(null);
  draftPrimRef.current = draftPrim;
  const draftOwnerRef = useRef<EyebrowOverlayConfig | null>(null);
  const dragRef = useRef<{ idx: number; pointerId: number; startX: number; startY: number; moved: boolean } | null>(null);
  const pickSeqRef = useRef(0);

  const points: EyebrowSplinePoint[] = draftPoints ?? (overlay.points || []);
  const hasDraft = draftPoints !== null;

  const stagePoints = (next: EyebrowSplinePoint[], prim?: string | null) => {
    const owner = overlayRef.current;
    draftOwnerRef.current = owner;
    draftPointsRef.current = next;
    setDraftPoints(next);
    if (prim && (!owner.allowAirDrag || !draftPrimRef.current)) {
      draftPrimRef.current = prim;
      setDraftPrim(prim);
    }
  };

  const commitDraft = () => {
    const staged = draftPointsRef.current;
    if (staged === null) return;
    const prim = draftPrimRef.current;
    const owner = draftOwnerRef.current ?? overlayRef.current;
    discardDraft();
    owner.onCommitPoints(staged, prim);
  };

  const discardDraft = () => {
    draftOwnerRef.current = null;
    draftPointsRef.current = null;
    draftPrimRef.current = null;
    setDraftPoints(null);
    setDraftPrim(null);
  };

  useEffect(() => {
    dragRef.current = null;
    pickSeqRef.current += 1;
    setSelectedIdx(null);
    setDraggingIdx(null);
    setDragSvgPos(null);
    setPendingCommit(null);
    setMirrorFrame(null);
    setDraftPoints(null);
    setDraftPrim(null);
    const toolKey = overlay.toolKey;
    return () => {
      const owner = draftOwnerRef.current;
      if (owner?.allowAirDrag && owner.toolKey === toolKey && draftPointsRef.current !== null) {
        // Keep a drawn lock when the user adds or selects another lock, even
        // if they have not explicitly pressed Apply yet.
        const staged = draftPointsRef.current;
        const prim = draftPrimRef.current;
        draftOwnerRef.current = null;
        draftPointsRef.current = null;
        draftPrimRef.current = null;
        owner.onCommitPoints(staged, prim);
      }
      pickSeqRef.current += 1;
    };
  }, [overlay.toolKey, overlay.editing]);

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
      if (e.key === "Enter" && draftPointsRef.current !== null) {
        e.preventDefault();
        commitDraft();
        return;
      }
      if (e.key === "Escape" && draftPointsRef.current !== null) {
        e.preventDefault();
        discardDraft();
        return;
      }
      if ((e.key === "Delete" || e.key === "Backspace") && selectedIdx !== null) {
        e.preventDefault();
        const cur = overlayRef.current;
        const curPts = draftPointsRef.current ?? (cur.points || []);
        if (selectedIdx < curPts.length) {
          stagePoints(curPts.filter((_, i) => i !== selectedIdx));
        }
        setSelectedIdx(null);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [overlay.editing, selectedIdx]);

  const projected = useMemo(
    () =>
      points.map((pt, idx) => {
        if (draggingIdx === idx && dragSvgPos) {
          return { x: dragSvgPos.x, y: dragSvgPos.y, visible: true };
        }
        if (draggingIdx === null && pendingCommit?.idx === idx) {
          return { x: pendingCommit.x, y: pendingCommit.y, visible: true };
        }
        const p = projectPointWithDepth(pt.worldPos, matrix, width, height);
        return { x: p.x, y: p.y, visible: p.visible };
      }),
    [points, matrix, width, height, draggingIdx, dragSvgPos, pendingCommit],
  );

  const mirroredProjected = useMemo(() => {
    if (!overlay.mirrorEnabled || (overlay.allowAirDrag && !mirrorFrame)) return [];
    const axisIdx = overlay.mirrorAxis === "y" ? 1 : overlay.mirrorAxis === "z" ? 2 : 0;
    return points.map((pt) => {
      const mp: Vec3 = [pt.worldPos[0], pt.worldPos[1], pt.worldPos[2]];
      if (overlay.allowAirDrag && mirrorFrame) {
        const normal = mirrorFrame.axes[axisIdx];
        const distance = normal.reduce((sum, n, i) => sum + n * (mp[i] - mirrorFrame.origin[i]), 0);
        for (let i = 0; i < 3; i++) mp[i] -= 2 * distance * normal[i];
      } else {
        mp[axisIdx] = -mp[axisIdx];
      }
      const p = projectPointWithDepth(mp, matrix, width, height);
      return { x: p.x, y: p.y, visible: p.visible };
    });
  }, [points, overlay.mirrorEnabled, overlay.mirrorAxis, overlay.allowAirDrag, mirrorFrame, matrix, width, height]);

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
        const clientX = e.clientX;
        const clientY = e.clientY;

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

        const seq = ++pickSeqRef.current;
        const toolKey = overlayRef.current.toolKey;
        const hit = await pick(clientX, clientY, { targetPrim: overlayRef.current.targetPrim });
        if (pickSeqRef.current !== seq || overlayRef.current.toolKey !== toolKey) return;
        const cur = overlayRef.current;
        const curPts = draftPointsRef.current ?? (cur.points || []);
        const clampedInsert = insertIdx !== null ? Math.min(insertIdx, curPts.length) : null;

        if (isValidMeshHit(hit)) {
          if (cur.allowAirDrag && hit.mirrorFrame) setMirrorFrame(previous => previous ?? hit.mirrorFrame ?? null);
          const newPt: EyebrowSplinePoint = { worldPos: hit.point, widthScale: 1.0 };
          const next = clampedInsert !== null
            ? [...curPts.slice(0, clampedInsert), newPt, ...curPts.slice(clampedInsert)]
            : [...curPts, newPt];
          stagePoints(next, hit.prim || null);
        } else if (cur.allowAirDrag && curPts.length >= 1) {
          const refPt = clampedInsert !== null && clampedInsert > 0
            ? curPts[clampedInsert - 1]
            : curPts[curPts.length - 1];
          const refProj = projectPointWithDepth(refPt.worldPos, matrixRef.current, width, height);
          if (refProj.visible) {
            const airPos = unprojectAtNdcZ(clickX, clickY, width, height, refProj.ndcZ, matrixRef.current);
            if (airPos) {
              const newPt: EyebrowSplinePoint = { worldPos: airPos, widthScale: 1.0 };
              const next = clampedInsert !== null
                ? [...curPts.slice(0, clampedInsert), newPt, ...curPts.slice(clampedInsert)]
                : [...curPts, newPt];
              stagePoints(next, null);
            }
          }
        }
      }}
    >
      {/* Subtle HUD hint (bottom-center so it never covers the top toolbar) */}
      {hasDraft ? (
        <g style={{ pointerEvents: "auto" }} onPointerDown={(e) => e.stopPropagation()}>
          <rect x={Math.max(12, width / 2 - 210)} y={Math.max(56, height - 42)} width={420} height={30} rx={6} fill="rgba(12, 16, 20, 0.92)" stroke="rgba(160, 223, 181, 0.55)" />
          <text x={Math.max(24, width / 2 - 196)} y={Math.max(75, height - 23)} fill="#ffd166" fontSize={11} fontFamily="system-ui, sans-serif">
            {overlay.label || "Spline"} ({points.length} pts) — unsaved
          </text>
          <g style={{ cursor: "pointer" }} onClick={() => commitDraft()}>
            <rect x={Math.max(12, width / 2 + 12)} y={Math.max(60, height - 38)} width={122} height={22} rx={4} fill="#2e7d52" stroke="#a0dfb5" />
            <text x={Math.max(12, width / 2 + 73)} y={Math.max(75, height - 23)} textAnchor="middle" fill="#ffffff" fontSize={11} fontWeight={600} fontFamily="system-ui, sans-serif">
              Apply (Enter)
            </text>
          </g>
          <g style={{ cursor: "pointer" }} onClick={() => discardDraft()}>
            <rect x={Math.max(12, width / 2 + 140)} y={Math.max(60, height - 38)} width={62} height={22} rx={4} fill="rgba(50, 58, 64, 0.9)" stroke="rgba(255, 255, 255, 0.2)" />
            <text x={Math.max(12, width / 2 + 171)} y={Math.max(75, height - 23)} textAnchor="middle" fill="#d0d8dc" fontSize={11} fontFamily="system-ui, sans-serif">
              Cancel
            </text>
          </g>
        </g>
      ) : (
        <g>
          <rect x={Math.max(12, width / 2 - 240)} y={Math.max(56, height - 38)} width={480} height={24} rx={5} fill="rgba(12, 16, 20, 0.82)" stroke="rgba(255, 209, 102, 0.35)" />
          <text x={Math.max(22, width / 2)} y={Math.max(72, height - 22)} textAnchor="middle" fill="#ffd166" fontSize={11} fontFamily="system-ui, sans-serif">
            {overlay.label || "Eyebrow Spline"}: Shift+Click to add • Drag • Del to remove • Enter to apply
          </text>
        </g>
      )}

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
        const isSelected = idx === selectedIdx || idx === draggingIdx || idx === pendingCommit?.idx;
        const isHead = idx === 0;
        const isTail = idx === points.length - 1 && points.length > 1;
        const fill = isHead ? "#ffd166" : isTail ? "#4ecdc4" : "#ffffff";
        const r = isSelected ? 7 : 5.5;
        const clearDragVisuals = (pointerId: number) => {
          if (dragRef.current?.pointerId !== pointerId) return;
          dragRef.current = null;
          setDraggingIdx(null);
          setDragSvgPos(null);
        };
        return (
          <g
            key={idx}
            style={{ pointerEvents: "auto", cursor: draggingIdx === idx ? "grabbing" : "grab" }}
            onPointerDown={(e) => {
              if (e.button === 2) {
                e.stopPropagation();
                e.preventDefault();
                const cur = overlayRef.current;
                const curPts = draftPointsRef.current ?? (cur.points || []);
                if (idx < curPts.length) {
                  stagePoints(curPts.filter((_, i) => i !== idx));
                }
                return;
              }
              if (e.button !== 0) return;
              e.stopPropagation();
              e.preventDefault();
              setSelectedIdx(idx);
              setDraggingIdx(idx);
              setPendingCommit(null);
              dragRef.current = {
                idx,
                pointerId: e.pointerId,
                startX: e.clientX,
                startY: e.clientY,
                moved: false,
              };
              try {
                (e.currentTarget as SVGGElement).setPointerCapture(e.pointerId);
              } catch {
                // ignore
              }
            }}
            onPointerMove={(e) => {
              const drag = dragRef.current;
              if (!drag || drag.idx !== idx || drag.pointerId !== e.pointerId) return;
              e.stopPropagation();
              if (!drag.moved) {
                if (Math.hypot(e.clientX - drag.startX, e.clientY - drag.startY) < 3) return;
                drag.moved = true;
              }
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
              const drag = dragRef.current;
              if (!drag || drag.idx !== idx || drag.pointerId !== e.pointerId) return;
              e.stopPropagation();
              dragRef.current = null;
              setDraggingIdx(null);
              setDragSvgPos(null);
              try {
                (e.currentTarget as SVGGElement).releasePointerCapture(e.pointerId);
              } catch {
                // ignore
              }
              if (!drag.moved) return;

              const svg = e.currentTarget.ownerSVGElement;
              let dropX = p.x;
              let dropY = p.y;
              if (svg) {
                const rect = svg.getBoundingClientRect();
                if (rect.width > 0 && rect.height > 0) {
                  dropX = ((e.clientX - rect.left) / rect.width) * width;
                  dropY = ((e.clientY - rect.top) / rect.height) * height;
                }
              }
              setPendingCommit({ idx, x: dropX, y: dropY });

              const seq = ++pickSeqRef.current;
              const toolKey = overlayRef.current.toolKey;
              const clientX = e.clientX;
              const clientY = e.clientY;
              try {
                const hit = await pick(clientX, clientY, { targetPrim: overlayRef.current.targetPrim });
                if (pickSeqRef.current !== seq || overlayRef.current.toolKey !== toolKey) return;
                const cur = overlayRef.current;
                const curPts = draftPointsRef.current ?? (cur.points || []);
                if (idx < curPts.length) {
                  if (isValidMeshHit(hit)) {
                    if (cur.allowAirDrag && hit.mirrorFrame) setMirrorFrame(previous => previous ?? hit.mirrorFrame ?? null);
                    const next = curPts.map((pt, i) =>
                      i === idx ? { ...pt, worldPos: hit.point, triIndex: null, barycentric: null } : pt,
                    );
                    stagePoints(next, hit.prim || null);
                  } else if (cur.allowAirDrag && idx > 0) {
                    const origProj = projectPointWithDepth(curPts[idx].worldPos, matrixRef.current, width, height);
                    const ndcZ = origProj.visible ? origProj.ndcZ : 0;
                    const airPos = unprojectAtNdcZ(dropX, dropY, width, height, ndcZ, matrixRef.current);
                    if (airPos) {
                      const next = curPts.map((pt, i) =>
                        i === idx ? { ...pt, worldPos: airPos, triIndex: null, barycentric: null } : pt,
                      );
                      stagePoints(next, null);
                    }
                  }
                }
              } finally {
                setPendingCommit((prev) => (prev && prev.idx === idx && pickSeqRef.current === seq ? null : prev));
              }
            }}
            onPointerCancel={(e) => clearDragVisuals(e.pointerId)}
            onLostPointerCapture={(e) => clearDragVisuals(e.pointerId)}
            onWheel={(e) => {
              if (!e.altKey) return;
              e.stopPropagation();
              e.preventDefault();
              const delta = e.deltaY < 0 ? 0.1 : -0.1;
              const cur = overlayRef.current;
              const curPts = draftPointsRef.current ?? (cur.points || []);
              if (idx < curPts.length) {
                const next = curPts.map((pt, i) =>
                  i === idx ? { ...pt, widthScale: Math.max(0.2, Math.min(2.5, (pt.widthScale ?? 1) + delta)) } : pt,
                );
                stagePoints(next);
              }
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
