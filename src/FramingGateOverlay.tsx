import { useEffect, useRef, useState } from "react";
import type { OutputSettings } from "./OutputInspector";

export interface FramingGate {
  id: string;
  label: string;
  width: number;
  height: number;
}

interface GraphNodeLike {
  id: string;
  data: {
    label?: string;
    operation?: string;
    outputSettings?: Partial<OutputSettings>;
  };
}

interface GraphEdgeLike {
  source: string;
  target: string;
}

/**
 * Find all Output nodes downstream of `cameraNodeId` (via graph edges) as well
 * as any Output node explicitly overriding `outputSettings.cameraNodeId` to
 * reference `cameraNodeId`.
 */
export function findDownstreamOutputs(
  nodes: GraphNodeLike[],
  edges: GraphEdgeLike[],
  cameraNodeId: string,
): FramingGate[] {
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const outgoing = new Map<string, string[]>();
  for (const e of edges) {
    const list = outgoing.get(e.source);
    if (list) list.push(e.target);
    else outgoing.set(e.source, [e.target]);
  }

  const visited = new Set<string>([cameraNodeId]);
  const queue: string[] = [cameraNodeId];
  const matchedIds = new Set<string>();

  while (queue.length > 0) {
    const cur = queue.shift()!;
    for (const nxt of outgoing.get(cur) ?? []) {
      if (visited.has(nxt)) continue;
      visited.add(nxt);
      const n = byId.get(nxt);
      if (n?.data.operation === "output") {
        matchedIds.add(nxt);
      }
      queue.push(nxt);
    }
  }

  for (const n of nodes) {
    if (n.data.operation !== "output") continue;
    const refId = n.data.outputSettings?.cameraNodeId ?? "";
    if (refId === cameraNodeId || refId.startsWith(`${cameraNodeId}::`)) {
      matchedIds.add(n.id);
    }
  }

  const gates: FramingGate[] = [];
  for (const n of nodes) {
    if (!matchedIds.has(n.id)) continue;
    const w = Math.max(1, Number(n.data.outputSettings?.width) || 1920);
    const h = Math.max(1, Number(n.data.outputSettings?.height) || 1080);
    const name = n.data.outputSettings?.name?.trim();
    const label = n.data.label?.trim() || name || "Output";
    gates.push({ id: n.id, label, width: w, height: h });
  }
  return gates;
}

function formatAspect(w: number, h: number): string {
  const r = w / h;
  if (Math.abs(r - 16 / 9) < 0.02) return "16:9";
  if (Math.abs(r - 9 / 16) < 0.02) return "9:16";
  if (Math.abs(r - 4 / 3) < 0.02) return "4:3";
  if (Math.abs(r - 3 / 2) < 0.02) return "3:2";
  if (Math.abs(r - 1) < 0.02) return "1:1";
  if (Math.abs(r - 2.39) < 0.03) return "2.39:1";
  if (Math.abs(r - 2.35) < 0.03) return "2.35:1";
  if (Math.abs(r - 4 / 5) < 0.02) return "4:5";
  return `${r.toFixed(2)}:1`;
}

function fitGateRect(vpW: number, vpH: number, gateW: number, gateH: number) {
  const aspect = gateW / Math.max(1, gateH);
  let w = vpH * aspect;
  let h = vpH;
  if (w > vpW) {
    w = vpW;
    h = vpW / aspect;
  }
  return {
    x: (vpW - w) * 0.5,
    y: (vpH - h) * 0.5,
    w,
    h,
  };
}

const SECONDARY_COLORS = ["#38bdf8", "#f59e0b", "#a78bfa", "#34d399", "#fb7185"];

interface FramingGateOverlayProps {
  gates: FramingGate[];
  /** `"all"` | `"off"` | specific output node id */
  mode: string;
}

export function FramingGateOverlay({ gates, mode }: FramingGateOverlayProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const [size, setSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const visible = mode !== "off" && gates.length > 0;

  useEffect(() => {
    if (!visible) return;
    const el = hostRef.current;
    if (!el) return;
    const update = () => {
      const rect = el.getBoundingClientRect();
      setSize({ w: rect.width, h: rect.height });
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, [visible]);

  if (!visible) {
    return null;
  }

  const primary =
    mode === "all"
      ? gates[0]
      : gates.find((g) => g.id === mode) ?? gates[0];

  const secondary =
    mode === "all"
      ? gates.filter((g) => g.id !== primary.id)
      : [];

  const { w: vpW, h: vpH } = size;
  const primaryRect = vpW > 0 && vpH > 0 ? fitGateRect(vpW, vpH, primary.width, primary.height) : null;

  return (
    <div
      ref={hostRef}
      style={{
        position: "absolute",
        inset: 0,
        pointerEvents: "none",
        zIndex: 6,
        overflow: "hidden",
      }}
      aria-hidden="true"
    >
      {primaryRect && (
        <svg
          width={vpW}
          height={vpH}
          viewBox={`0 0 ${vpW} ${vpH}`}
          style={{ display: "block", width: "100%", height: "100%" }}
        >
          <defs>
            <mask id="sublayer-framing-passepartout">
              <rect x={0} y={0} width={vpW} height={vpH} fill="white" />
              <rect
                x={primaryRect.x}
                y={primaryRect.y}
                width={primaryRect.w}
                height={primaryRect.h}
                fill="black"
              />
            </mask>
          </defs>

          {/* Dimmed passepartout outside primary gate */}
          <rect
            x={0}
            y={0}
            width={vpW}
            height={vpH}
            fill="rgba(5, 8, 15, 0.52)"
            mask="url(#sublayer-framing-passepartout)"
          />

          {/* Subtle rule-of-thirds guides inside primary gate */}
          <line
            x1={primaryRect.x + primaryRect.w / 3}
            y1={primaryRect.y}
            x2={primaryRect.x + primaryRect.w / 3}
            y2={primaryRect.y + primaryRect.h}
            stroke="rgba(255,255,255,0.12)"
            strokeWidth={1}
          />
          <line
            x1={primaryRect.x + (primaryRect.w * 2) / 3}
            y1={primaryRect.y}
            x2={primaryRect.x + (primaryRect.w * 2) / 3}
            y2={primaryRect.y + primaryRect.h}
            stroke="rgba(255,255,255,0.12)"
            strokeWidth={1}
          />
          <line
            x1={primaryRect.x}
            y1={primaryRect.y + primaryRect.h / 3}
            x2={primaryRect.x + primaryRect.w}
            y2={primaryRect.y + primaryRect.h / 3}
            stroke="rgba(255,255,255,0.12)"
            strokeWidth={1}
          />
          <line
            x1={primaryRect.x}
            y1={primaryRect.y + (primaryRect.h * 2) / 3}
            x2={primaryRect.x + primaryRect.w}
            y2={primaryRect.y + (primaryRect.h * 2) / 3}
            stroke="rgba(255,255,255,0.12)"
            strokeWidth={1}
          />

          {/* Primary gate border */}
          <rect
            x={primaryRect.x + 0.5}
            y={primaryRect.y + 0.5}
            width={Math.max(0, primaryRect.w - 1)}
            height={Math.max(0, primaryRect.h - 1)}
            fill="none"
            stroke="rgba(255,255,255,0.82)"
            strokeWidth={1.25}
          />

          {/* Primary gate label */}
          <g transform={`translate(${primaryRect.x + 8}, ${Math.max(18, primaryRect.y + 18)})`}>
            <rect
              x={-4}
              y={-12}
              width={Math.max(110, `${primary.label} · ${primary.width}×${primary.height} (${formatAspect(primary.width, primary.height)})`.length * 6.5 + 12)}
              height={17}
              rx={3}
              fill="rgba(10, 14, 24, 0.78)"
            />
            <text
              x={2}
              y={0}
              fill="rgba(255,255,255,0.92)"
              fontSize={11}
              fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
            >
              {primary.label} · {primary.width}×{primary.height} ({formatAspect(primary.width, primary.height)})
            </text>
          </g>

          {/* Secondary downstream gates in "all" mode */}
          {secondary.map((g, idx) => {
            const r = fitGateRect(vpW, vpH, g.width, g.height);
            const color = SECONDARY_COLORS[idx % SECONDARY_COLORS.length];
            const tag = `${g.label} · ${g.width}×${g.height} (${formatAspect(g.width, g.height)})`;
            return (
              <g key={g.id}>
                <rect
                  x={r.x + 0.5}
                  y={r.y + 0.5}
                  width={Math.max(0, r.w - 1)}
                  height={Math.max(0, r.h - 1)}
                  fill="none"
                  stroke={color}
                  strokeWidth={1.25}
                  strokeDasharray="6 4"
                />
                <g transform={`translate(${r.x + 8}, ${Math.max(18, r.y + 18 + (idx + 1) * 20)})`}>
                  <rect
                    x={-4}
                    y={-12}
                    width={Math.max(110, tag.length * 6.5 + 12)}
                    height={17}
                    rx={3}
                    fill="rgba(10, 14, 24, 0.82)"
                  />
                  <text
                    x={2}
                    y={0}
                    fill={color}
                    fontSize={11}
                    fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                  >
                    {tag}
                  </text>
                </g>
              </g>
            );
          })}
        </svg>
      )}
    </div>
  );
}
