import { useRef, useState } from "react";
import {
  projectWorldToScreen,
  type HybridDot,
  type HybridDotWeights,
} from "./hybridCompositor";

interface HybridDotOverlayProps {
  dots: HybridDot[];
  showDots: boolean;
  addDotMode: boolean;
  interactive?: boolean;
  viewProjection?: number[] | number[][];
  onAddDot: (u: number, v: number, clientX: number, clientY: number) => void;
  onMoveDot: (id: string, u: number, v: number, snapClient?: { x: number; y: number }) => void;
  onUpdateWeights: (id: string, weights: HybridDotWeights) => void;
  onDeleteDot: (id: string) => void;
}

// Equilateral triangle vertices in 140x124 SVG coordinates
const V_SHADED = { x: 70, y: 16 };
const V_CLAY = { x: 18, y: 106 };
const V_WIRE = { x: 122, y: 106 };

function weightsToPoint(w: HybridDotWeights) {
  return {
    x: w.beauty * V_SHADED.x + w.clay * V_CLAY.x + w.wireframe * V_WIRE.x,
    y: w.beauty * V_SHADED.y + w.clay * V_CLAY.y + w.wireframe * V_WIRE.y,
  };
}

function pointToWeights(px: number, py: number): HybridDotWeights {
  const denom =
    (V_CLAY.y - V_WIRE.y) * (V_SHADED.x - V_WIRE.x) +
    (V_WIRE.x - V_CLAY.x) * (V_SHADED.y - V_WIRE.y);
  let b =
    ((V_CLAY.y - V_WIRE.y) * (px - V_WIRE.x) +
      (V_WIRE.x - V_CLAY.x) * (py - V_WIRE.y)) /
    denom;
  let c =
    ((V_WIRE.y - V_SHADED.y) * (px - V_WIRE.x) +
      (V_SHADED.x - V_WIRE.x) * (py - V_WIRE.y)) /
    denom;
  let wf = 1 - b - c;
  b = Math.max(0, b);
  c = Math.max(0, c);
  wf = Math.max(0, wf);
  const sum = b + c + wf || 1;
  return { beauty: b / sum, clay: c / sum, wireframe: wf / sum };
}

function dotColor(w: HybridDotWeights): string {
  const r = Math.round(w.beauty * 245 + w.clay * 180 + w.wireframe * 56);
  const g = Math.round(w.beauty * 158 + w.clay * 186 + w.wireframe * 189);
  const b = Math.round(w.beauty * 11 + w.clay * 194 + w.wireframe * 248);
  return `rgb(${r}, ${g}, ${b})`;
}

export function HybridDotOverlay({
  dots,
  showDots,
  addDotMode,
  interactive = true,
  viewProjection,
  onAddDot,
  onMoveDot,
  onUpdateWeights,
  onDeleteDot,
}: HybridDotOverlayProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [draggingId, setDraggingId] = useState<string | null>(null);
  const [blenderDotId, setBlenderDotId] = useState<string | null>(null);
  const [draggingTri, setDraggingTri] = useState(false);

  const clientToUV = (clientX: number, clientY: number): [number, number] => {
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0 || rect.height <= 0) return [0.5, 0.5];
    const u = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    const v = Math.max(0, Math.min(1, (clientY - rect.top) / rect.height));
    return [u, v];
  };

  const activeBlenderDot = dots.find((d) => d.id === blenderDotId) || null;
  const activeBlenderUV = activeBlenderDot
    ? (activeBlenderDot.worldPos
        ? projectWorldToScreen(activeBlenderDot.worldPos, viewProjection)
        : null) || activeBlenderDot.screenPos
    : null;

  return (
    <div
      ref={containerRef}
      style={{
        position: "absolute",
        inset: 0,
        zIndex: interactive ? 18 : 0,
        pointerEvents: interactive && (addDotMode || draggingId) ? "auto" : "none",
        cursor: interactive && addDotMode ? "crosshair" : draggingId ? "grabbing" : "default",
      }}
      onPointerDown={(e) => {
        if (!addDotMode) return;
        e.stopPropagation();
        const [u, v] = clientToUV(e.clientX, e.clientY);
        onAddDot(u, v, e.clientX, e.clientY);
      }}
      onPointerMove={(e) => {
        if (!draggingId) return;
        e.stopPropagation();
        const [u, v] = clientToUV(e.clientX, e.clientY);
        onMoveDot(draggingId, u, v);
      }}
      onPointerUp={(e) => {
        if (!draggingId) return;
        e.stopPropagation();
        const [u, v] = clientToUV(e.clientX, e.clientY);
        onMoveDot(draggingId, u, v, { x: e.clientX, y: e.clientY });
        setDraggingId(null);
      }}
    >
      {showDots &&
        dots.map((dot) => {
          const projected = dot.worldPos
            ? projectWorldToScreen(dot.worldPos, viewProjection)
            : null;
          const [u, v] = projected || dot.screenPos;
          const isOpen = blenderDotId === dot.id;
          return (
            <div
              key={dot.id}
              title="Drag to move · Right-Click for 3-way Shaded / Clay / Wireframe blender"
              style={{
                position: "absolute",
                left: `${u * 100}%`,
                top: `${v * 100}%`,
                transform: "translate(-50%, -50%)",
                width: isOpen ? 18 : 14,
                height: isOpen ? 18 : 14,
                borderRadius: "50%",
                background: dotColor(dot.weights),
                border: isOpen ? "2.5px solid #ffffff" : "2px solid rgba(15, 23, 42, 0.9)",
                boxShadow: "0 0 0 1.5px rgba(255,255,255,0.65), 0 2px 6px rgba(0,0,0,0.6)",
                pointerEvents: interactive ? "auto" : "none",
                opacity: interactive ? 1 : 0.45,
                cursor: draggingId === dot.id ? "grabbing" : "grab",
              }}
              onContextMenu={(e) => {
                e.preventDefault();
                e.stopPropagation();
                setBlenderDotId((cur) => (cur === dot.id ? null : dot.id));
              }}
              onPointerDown={(e) => {
                e.stopPropagation();
                if (e.button === 2) return;
                setDraggingId(dot.id);
              }}
            />
          );
        })}

      {interactive && showDots && activeBlenderDot && activeBlenderUV && (
        <div
          style={{
            position: "absolute",
            left: `clamp(12px, calc(${activeBlenderUV[0] * 100}% + 16px), calc(100% - 178px))`,
            top: `clamp(12px, calc(${activeBlenderUV[1] * 100}% - 70px), calc(100% - 190px))`,
            width: 164,
            background: "rgba(10, 15, 18, 0.94)",
            border: "1px solid rgba(148, 163, 184, 0.35)",
            borderRadius: 8,
            padding: 8,
            color: "#e2e8f0",
            fontSize: 10,
            pointerEvents: "auto",
            boxShadow: "0 8px 24px rgba(0,0,0,0.5)",
            backdropFilter: "blur(6px)",
          }}
          onPointerDown={(e) => e.stopPropagation()}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
            <strong>3-Way Blend</strong>
            <div style={{ display: "flex", gap: 4 }}>
              <button
                type="button"
                style={{ fontSize: 10, padding: "1px 5px" }}
                onClick={() => {
                  onDeleteDot(activeBlenderDot.id);
                  setBlenderDotId(null);
                }}
              >
                Del
              </button>
              <button
                type="button"
                style={{ fontSize: 10, padding: "1px 5px" }}
                onClick={() => setBlenderDotId(null)}
              >
                ×
              </button>
            </div>
          </div>
          <svg
            width={140}
            height={124}
            style={{ display: "block", margin: "0 auto", cursor: "crosshair", userSelect: "none" }}
            onPointerDown={(e) => {
              e.currentTarget.setPointerCapture(e.pointerId);
              setDraggingTri(true);
              const r = e.currentTarget.getBoundingClientRect();
              onUpdateWeights(activeBlenderDot.id, pointToWeights(e.clientX - r.left, e.clientY - r.top));
            }}
            onPointerMove={(e) => {
              if (!draggingTri) return;
              const r = e.currentTarget.getBoundingClientRect();
              onUpdateWeights(activeBlenderDot.id, pointToWeights(e.clientX - r.left, e.clientY - r.top));
            }}
            onPointerUp={() => setDraggingTri(false)}
          >
            <polygon
              points={`${V_SHADED.x},${V_SHADED.y} ${V_CLAY.x},${V_CLAY.y} ${V_WIRE.x},${V_WIRE.y}`}
              fill="rgba(30, 41, 59, 0.75)"
              stroke="rgba(148, 163, 184, 0.55)"
              strokeWidth={1.5}
            />
            <text x={V_SHADED.x} y={10} textAnchor="middle" fill="#f59e0b" fontSize={9}>
              Shaded
            </text>
            <text x={V_CLAY.x} y={119} textAnchor="middle" fill="#cbd5e1" fontSize={9}>
              Clay
            </text>
            <text x={V_WIRE.x} y={119} textAnchor="middle" fill="#38bdf8" fontSize={9}>
              Wire
            </text>
            {(() => {
              const pt = weightsToPoint(activeBlenderDot.weights);
              return (
                <circle
                  cx={pt.x}
                  cy={pt.y}
                  r={6}
                  fill={dotColor(activeBlenderDot.weights)}
                  stroke="#ffffff"
                  strokeWidth={2}
                />
              );
            })()}
          </svg>
          <div style={{ display: "flex", justifyContent: "space-between", marginTop: 4, opacity: 0.85 }}>
            <span>S:{Math.round(activeBlenderDot.weights.beauty * 100)}%</span>
            <span>C:{Math.round(activeBlenderDot.weights.clay * 100)}%</span>
            <span>W:{Math.round(activeBlenderDot.weights.wireframe * 100)}%</span>
          </div>
        </div>
      )}
    </div>
  );
}
