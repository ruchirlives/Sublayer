import { useEffect, useMemo, useRef, useState } from "react";
import {
  moveAttachmentPrimToGizmo,
  type AttachmentAxis,
  type CharacterClothCache,
  type CharacterHeadGroom,
  type CharacterJointAttachment,
} from "./fileRegistry";

type SkinnedClothingItem = { id: string; primPath: string; meshPattern?: string };
import { NumberInput } from "./NumberInput";

const ATTACHMENT_AXES: AttachmentAxis[] = ["X", "-X", "Y", "-Y", "Z", "-Z"];
const SCALE_PRESETS = [0.01, 1, 100];

type AnchorSide = "left" | "right";

type JointAnchor = {
  /** Normalized X (0..1) on the central character silhouette in front view */
  x: number;
  /** Normalized Y (0..1) from top (0) to bottom (1) */
  y: number;
  side: AnchorSide;
};

/**
 * Estimate where a joint sits on a front-facing upright humanoid character.
 * Coordinates are normalized within the viewport overlay area.
 */
function estimateJointAnchor(jointName: string, index: number, total: number): JointAnchor {
  const j = jointName.toLowerCase();

  // Left vs Right detection (viewer's perspective in front view: character's right is viewer's left)
  const isCharRight = /(^|[_.\-\s])(r|right)([_.\-\s]|$)|_r$|\.r$|-r$/i.test(jointName);
  const isCharLeft = /(^|[_.\-\s])(l|left)([_.\-\s]|$)|_l$|\.l$|-l$/i.test(jointName);
  let side: AnchorSide = isCharRight ? "left" : isCharLeft ? "right" : index % 2 === 0 ? "left" : "right";

  let y = 0.45;
  let x = 0.5;

  if (/head|skull|cranium|face|jaw|chin|eye|ear|brow|nose|mouth|lip|hair|scalp/.test(j)) {
    y = 0.16;
    x = isCharRight ? 0.48 : isCharLeft ? 0.52 : 0.5;
  } else if (/neck|cerv/.test(j)) {
    y = 0.24;
    x = 0.5;
  } else if (/clav|collar|shoulder/.test(j)) {
    y = 0.29;
    x = isCharRight ? 0.43 : isCharLeft ? 0.57 : 0.5;
  } else if (/upperarm|upper_arm|arm_up|bicep/.test(j)) {
    y = 0.36;
    x = isCharRight ? 0.40 : isCharLeft ? 0.60 : side === "left" ? 0.40 : 0.60;
  } else if (/elbow|forearm|lowerarm|lower_arm/.test(j)) {
    y = 0.44;
    x = isCharRight ? 0.38 : isCharLeft ? 0.62 : side === "left" ? 0.38 : 0.62;
  } else if (/wrist|hand|palm|finger|thumb|index|middle|ring|pinky/.test(j)) {
    y = 0.52;
    x = isCharRight ? 0.36 : isCharLeft ? 0.64 : side === "left" ? 0.36 : 0.64;
  } else if (/chest|thorax|rib|spine_?0?[3-9]|spine2|upper_spine/.test(j)) {
    y = 0.34;
    x = 0.5;
  } else if (/spine|waist|abdomen|belly|torso/.test(j)) {
    y = 0.42;
    x = 0.5;
  } else if (/pelvis|hip|root|cog|center/.test(j)) {
    y = 0.50;
    x = 0.5;
  } else if (/thigh|upperleg|upper_leg|femur/.test(j)) {
    y = 0.61;
    x = isCharRight ? 0.46 : isCharLeft ? 0.54 : side === "left" ? 0.46 : 0.54;
  } else if (/knee|calf|shin|lowerleg|lower_leg/.test(j)) {
    y = 0.72;
    x = isCharRight ? 0.46 : isCharLeft ? 0.54 : side === "left" ? 0.46 : 0.54;
  } else if (/ankle|foot|heel|toe|ball/.test(j)) {
    y = 0.85;
    x = isCharRight ? 0.46 : isCharLeft ? 0.54 : side === "left" ? 0.46 : 0.54;
  } else {
    // Spread unknown joints evenly along the torso height
    const t = total > 1 ? index / (total - 1) : 0.5;
    y = 0.22 + t * 0.56;
    x = 0.5;
  }

  return { x, y, side };
}

function parallelAxes(a: AttachmentAxis, b: AttachmentAxis): boolean {
  return a.slice(-1) === b.slice(-1);
}

function shortJointLabel(jointName: string): string {
  const trimmed = jointName.trim();
  if (!trimmed) return "unassigned";
  const parts = trimmed.split("/").filter(Boolean);
  return parts.length ? parts[parts.length - 1] : trimmed;
}

function shortTargetLabel(targetQuery: string, index: number): string {
  const trimmed = targetQuery.trim();
  if (!trimmed) return `Element ${index + 1}`;
  const first = trimmed.split(",")[0]?.trim() || trimmed;
  const parts = first.split("/").filter(Boolean);
  if (parts.length >= 2 && (parts[parts.length - 1] === "GLTF" || parts[parts.length - 1] === "Node_0")) {
    return parts[parts.length - 2].replace(/^Branch_/, "Asset ");
  }
  return parts.length ? parts[parts.length - 1] : first;
}

type PlacedCard = {
  rule: CharacterJointAttachment;
  index: number;
  anchor: JointAnchor;
  cardY: number; // 0..1 vertical center of the floating card
};

function layoutSide(
  items: Array<{ rule: CharacterJointAttachment; index: number; anchor: JointAnchor }>,
  viewportHeight: number,
): PlacedCard[] {
  if (items.length === 0) return [];
  const sorted = [...items].sort((a, b) => a.anchor.y - b.anchor.y);
  const minY = Math.max(0.30, 210 / Math.max(400, viewportHeight));
  const maxY = 0.84;
  const minGap = Math.max(0.26, 224 / Math.max(400, viewportHeight));

  const ys = sorted.map((it) => Math.max(minY, Math.min(maxY, it.anchor.y)));
  // Forward pass to push overlapping cards down
  for (let i = 1; i < ys.length; i++) {
    if (ys[i] - ys[i - 1] < minGap) {
      ys[i] = ys[i - 1] + minGap;
    }
  }
  // Backward pass to keep bottom card inside viewport
  if (ys[ys.length - 1] > maxY) {
    ys[ys.length - 1] = maxY;
    for (let i = ys.length - 2; i >= 0; i--) {
      if (ys[i + 1] - ys[i] < minGap) {
        ys[i] = Math.max(minY, ys[i + 1] - minGap);
      }
    }
  }

  return sorted.map((it, i) => ({
    ...it,
    cardY: ys[i],
  }));
}

export type ExplodedAnchorInfo = {
  ruleId: string;
  jointWorld: [number, number, number];
  explodedWorld?: [number, number, number] | null;
};

export type ExplodedJointInfo = {
  name: string;
  world: [number, number, number];
};

function projectPoint(
  p: [number, number, number],
  matrix: number[][] | undefined,
  width: number,
  height: number,
): { x: number; y: number; visible: boolean } | null {
  if (!matrix || matrix.length < 4 || width <= 0 || height <= 0) return null;
  const x = p[0] * matrix[0][0] + p[1] * matrix[1][0] + p[2] * matrix[2][0] + matrix[3][0];
  const y = p[0] * matrix[0][1] + p[1] * matrix[1][1] + p[2] * matrix[2][1] + matrix[3][1];
  const z = p[0] * matrix[0][2] + p[1] * matrix[1][2] + p[2] * matrix[2][2] + matrix[3][2];
  const w = p[0] * matrix[0][3] + p[1] * matrix[1][3] + p[2] * matrix[2][3] + matrix[3][3];
  if (!Number.isFinite(w) || Math.abs(w) < 1e-6 || w <= 0) return null;
  const ndcX = x / w;
  const ndcY = y / w;
  const ndcZ = z / w;
  return {
    x: (ndcX * 0.5 + 0.5) * width,
    y: (0.5 - ndcY * 0.5) * height,
    visible: ndcZ >= -1.2 && ndcZ <= 1.2,
  };
}

export function CharacterExplodedOverlay({
  nodeLabel,
  attachments,
  headGrooms = [],
  skinnedClothing = [],
  clothCaches = [],
  activeJointGizmoId,
  viewProjection,
  explodedAnchors,
  explodedJoints = [],
  onUpdateAttachment,
  onToggleHeadGroom,
  onToggleClothCache,
  onToggleJointGizmo,
  onReframeView,
  onClose,
}: {
  nodeLabel: string;
  attachments: CharacterJointAttachment[];
  headGrooms?: CharacterHeadGroom[];
  skinnedClothing?: SkinnedClothingItem[];
  clothCaches?: CharacterClothCache[];
  activeJointGizmoId?: string | null;
  viewProjection?: number[][];
  explodedAnchors?: ExplodedAnchorInfo[];
  explodedJoints?: ExplodedJointInfo[];
  onUpdateAttachment: (ruleId: string, patch: Partial<CharacterJointAttachment>) => void;
  onToggleHeadGroom?: (id: string, enabled: boolean) => void;
  onToggleClothCache?: (id: string, enabled: boolean) => void;
  onToggleJointGizmo?: (ruleId: string) => void;
  onReframeView: (preset: "front" | "right" | "back") => void;
  onClose: () => void;
}) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [size, setSize] = useState({ width: 1280, height: 720 });
  const [hoveredRuleId, setHoveredRuleId] = useState<string | null>(null);
  const [activeView, setActiveView] = useState<"front" | "right" | "back">("front");
  const [dragJoint, setDragJoint] = useState<{ ruleId: string; x: number; y: number } | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const update = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        setSize({ width: rect.width, height: rect.height });
      }
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const { leftCards, rightCards } = useMemo(() => {
    const left: Array<{ rule: CharacterJointAttachment; index: number; anchor: JointAnchor }> = [];
    const right: Array<{ rule: CharacterJointAttachment; index: number; anchor: JointAnchor }> = [];
    attachments.forEach((rule, index) => {
      const anchor = estimateJointAnchor(rule.jointName, index, attachments.length);
      const liveAnchor = explodedAnchors?.find((a) => a.ruleId === rule.id);
      const projectedExploded = liveAnchor?.explodedWorld
        ? projectPoint(liveAnchor.explodedWorld, viewProjection, size.width, size.height)
        : null;
      const side: AnchorSide = projectedExploded?.visible
        ? projectedExploded.x < size.width * 0.5
          ? "left"
          : "right"
        : anchor.side;
      const resolvedAnchor: JointAnchor = {
        ...anchor,
        side,
        y: projectedExploded?.visible ? Math.max(0.22, Math.min(0.82, projectedExploded.y / size.height)) : anchor.y,
      };
      if (side === "left") left.push({ rule, index, anchor: resolvedAnchor });
      else right.push({ rule, index, anchor: resolvedAnchor });
    });
    return {
      leftCards: layoutSide(left, size.height),
      rightCards: layoutSide(right, size.height),
    };
  }, [attachments, explodedAnchors, viewProjection, size.width, size.height]);

  const allCards = [...leftCards, ...rightCards];

  const projectedJoints = useMemo(() => {
    if (!dragJoint || !viewProjection || explodedJoints.length === 0) return [];
    const out: Array<{ name: string; label: string; x: number; y: number }> = [];
    for (const j of explodedJoints) {
      const p = projectPoint(j.world, viewProjection, size.width, size.height);
      if (p?.visible) {
        out.push({ name: j.name, label: shortJointLabel(j.name), x: p.x, y: p.y });
      }
    }
    return out;
  }, [dragJoint, explodedJoints, viewProjection, size.width, size.height]);

  const snappedJoint = useMemo(() => {
    if (!dragJoint || projectedJoints.length === 0) return null;
    let best: { name: string; label: string; x: number; y: number; dist: number } | null = null;
    for (const j of projectedJoints) {
      const d = Math.hypot(j.x - dragJoint.x, j.y - dragJoint.y);
      if (d <= 32 && (!best || d < best.dist)) {
        best = { ...j, dist: d };
      }
    }
    return best;
  }, [dragJoint, projectedJoints]);

  useEffect(() => {
    if (!dragJoint) return;
    const onMove = (e: PointerEvent) => {
      const rect = containerRef.current?.getBoundingClientRect();
      if (!rect) return;
      setDragJoint((cur) => (cur ? { ...cur, x: e.clientX - rect.left, y: e.clientY - rect.top } : null));
    };
    const onUp = () => {
      if (snappedJoint) {
        onUpdateAttachment(dragJoint.ruleId, { jointName: snappedJoint.name });
      }
      setDragJoint(null);
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
  }, [dragJoint, snappedJoint, onUpdateAttachment]);

  const renderCard = (card: PlacedCard, side: AnchorSide) => {
    const { rule, index, cardY } = card;
    const forward = rule.forwardAxis ?? "Z";
    const up = rule.upAxis ?? "Y";
    const uniformScale = rule.offsetScale.every((v) => Math.abs(v - rule.offsetScale[0]) < 1e-6);
    const gizmoActive = activeJointGizmoId === rule.id;
    const canGizmo = rule.enabled && !!rule.targetQuery.trim() && !!rule.jointName.trim();
    const label = shortTargetLabel(rule.targetQuery, index);

    const isHovered = hoveredRuleId === rule.id;
    const isDimmed = hoveredRuleId !== null && hoveredRuleId !== rule.id;

    return (
      <div
        key={rule.id}
        className={`character-exploded-card is-${side} ${rule.enabled ? "" : "is-disabled"} ${isHovered ? "is-hovered" : ""} ${isDimmed ? "is-dimmed" : ""}`}
        style={{ top: `${Math.max(210, cardY * size.height).toFixed(0)}px` }}
        onMouseEnter={() => setHoveredRuleId(rule.id)}
        onMouseLeave={() => setHoveredRuleId((cur) => (cur === rule.id ? null : cur))}
      >
        <div className="character-exploded-card-head">
          <label className="character-exploded-toggle" title={rule.enabled ? "Disable attachment" : "Enable attachment"}>
            <input
              type="checkbox"
              aria-label={`Enable ${label}`}
              checked={rule.enabled}
              onChange={(e) => onUpdateAttachment(rule.id, { enabled: e.target.checked })}
            />
            <span className="character-exploded-dot" />
          </label>
          <span className="character-exploded-card-title" title={rule.targetQuery || label}>
            {label}
          </span>
          <span className="character-exploded-card-joint" title={rule.jointName || "No joint selected"}>
            {shortJointLabel(rule.jointName)}
          </span>
        </div>

        <div className="character-exploded-card-row">
          <label title="Attachment-local axis that points along the joint's +Z">
            Front
            <select
              value={forward}
              onChange={(e) => {
                const axis = e.target.value as AttachmentAxis;
                onUpdateAttachment(rule.id, {
                  forwardAxis: axis,
                  upAxis: parallelAxes(axis, up) ? forward : up,
                });
              }}
            >
              {ATTACHMENT_AXES.map((axis) => (
                <option key={axis} value={axis}>
                  {axis.startsWith("-") ? axis : `+${axis}`}
                </option>
              ))}
            </select>
          </label>
          <label title="Attachment-local axis that points along the joint's +Y">
            Up
            <select
              value={up}
              onChange={(e) => {
                const axis = e.target.value as AttachmentAxis;
                onUpdateAttachment(rule.id, {
                  upAxis: axis,
                  forwardAxis: parallelAxes(axis, forward) ? up : forward,
                });
              }}
            >
              {ATTACHMENT_AXES.map((axis) => (
                <option key={axis} value={axis}>
                  {axis.startsWith("-") ? axis : `+${axis}`}
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className="character-exploded-card-row character-exploded-scale-row">
          <label title="Uniform scale for this attachment">
            Scale
            <NumberInput
              aria-label={`Scale for ${label}`}
              value={uniformScale ? rule.offsetScale[0] : ""}
              placeholder="Mix"
              step={0.05}
              onChange={(e) => {
                const scale = Number(e.target.value);
                if (Number.isFinite(scale) && scale !== 0) {
                  onUpdateAttachment(rule.id, { offsetScale: [scale, scale, scale] });
                }
              }}
            />
          </label>
          <div className="character-exploded-presets">
            {SCALE_PRESETS.map((scale) => (
              <button
                key={scale}
                type="button"
                aria-pressed={uniformScale && Math.abs(rule.offsetScale[0] - scale) < 1e-6}
                onClick={() => onUpdateAttachment(rule.id, { offsetScale: [scale, scale, scale] })}
              >
                ×{scale}
              </button>
            ))}
          </div>
          {onToggleJointGizmo && (
            <button
              type="button"
              className={`character-exploded-gizmo-btn ${gizmoActive ? "is-active" : ""}`}
              disabled={!canGizmo}
              title="Toggle 3D gizmo for this attachment"
              onClick={() => onToggleJointGizmo(rule.id)}
            >
              {gizmoActive ? "Gizmo On" : "Gizmo"}
            </button>
          )}
        </div>

        <div className="character-exploded-card-row character-exploded-footer-row">
          <label className="character-exploded-mirror" title="Add a reflected copy on the opposite joint">
            <input
              type="checkbox"
              checked={rule.mirror ?? false}
              disabled={!rule.jointName && !rule.mirror}
              onChange={(e) => onUpdateAttachment(rule.id, { mirror: e.target.checked })}
            />
            Mirror
          </label>
          <div className="character-exploded-footer-actions">
            <button
              type="button"
              className="character-exploded-snap-btn"
              disabled={!canGizmo}
              title="Move the attached prim's origin to the current gizmo position, preserving rotation and scale"
              onClick={() => onUpdateAttachment(rule.id, moveAttachmentPrimToGizmo(rule))}
            >
              Prim → Gizmo
            </button>
            <button
              type="button"
              className="character-exploded-snap-btn"
              disabled={!canGizmo}
              title="Snap this attachment to the joint's location and rotation"
              onClick={() => {
                const [x, y, z] = rule.offsetPivot ?? [0, 0, 0];
                const round = (v: number) => Math.round(-v * 100000) / 100000;
                onUpdateAttachment(rule.id, {
                  offsetTranslation: [round(x), round(y), round(z)],
                  offsetRotation: [0, 0, 0],
                });
              }}
            >
              Snap → Joint
            </button>
          </div>
        </div>
      </div>
    );
  };

  return (
    <div ref={containerRef} className="character-exploded-overlay" role="region" aria-label="Character exploded front view">
      <div className="character-exploded-toolbar">
        <strong>{nodeLabel}</strong>
        <span>Exploded View (Ortho)</span>
        <span className="character-exploded-count">
          {attachments.length} attachment{attachments.length === 1 ? "" : "s"}
        </span>
        <div className="character-exploded-view-switcher" role="group" aria-label="Orthographic view">
          {(["front", "right", "back"] as const).map((preset) => (
            <button
              key={preset}
              type="button"
              className={activeView === preset ? "is-active" : undefined}
              onClick={() => {
                setActiveView(preset);
                onReframeView(preset);
              }}
            >
              {preset === "front" ? "Front" : preset === "right" ? "Side" : "Back"}
            </button>
          ))}
        </div>
        <button type="button" onClick={onClose}>
          Close
        </button>
      </div>

      <svg
        className="character-exploded-lines"
        viewBox={`0 0 ${size.width} ${size.height}`}
        aria-hidden="true"
      >
        {allCards.map((card) => {
          const isLeft = card.anchor.side === "left";
          const cardWidth = Math.min(260, Math.max(196, size.width * 0.22));
          const cardEdgeX = isLeft ? 12 + cardWidth : size.width - 12 - cardWidth;
          const elbowX = isLeft ? cardEdgeX + 40 : cardEdgeX - 40;
          const startY = Math.max(210, card.cardY * size.height);
          const liveAnchor = explodedAnchors?.find((a) => a.ruleId === card.rule.id);
          const projectedJoint = liveAnchor
            ? projectPoint(liveAnchor.jointWorld, viewProjection, size.width, size.height)
            : null;
          const projectedExploded = liveAnchor?.explodedWorld
            ? projectPoint(liveAnchor.explodedWorld, viewProjection, size.width, size.height)
            : null;
          const endX = projectedJoint?.visible ? projectedJoint.x : card.anchor.x * size.width;
          const endY = projectedJoint?.visible ? projectedJoint.y : card.anchor.y * size.height;
          const midX = projectedExploded?.visible ? projectedExploded.x : elbowX;
          const midY = projectedExploded?.visible ? projectedExploded.y : startY;
          const isDraggingThis = dragJoint?.ruleId === card.rule.id;
          const activeEndX = isDraggingThis ? (snappedJoint ? snappedJoint.x : dragJoint.x) : endX;
          const activeEndY = isDraggingThis ? (snappedJoint ? snappedJoint.y : dragJoint.y) : endY;
          const isHovered = hoveredRuleId === card.rule.id || isDraggingThis;
          const isDimmed = (hoveredRuleId !== null && hoveredRuleId !== card.rule.id) || (dragJoint !== null && !isDraggingThis);
          const stroke = isHovered
            ? "#38bdf8"
            : isDimmed
              ? "rgba(148, 163, 184, 0.25)"
              : card.rule.enabled
                ? "rgba(110, 198, 255, 0.9)"
                : "rgba(160, 174, 192, 0.45)";
          const dotFill = isHovered ? "#7dd3fc" : isDimmed ? "#64748b" : card.rule.enabled ? "#6ec6ff" : "#94a3b8";
          return (
            <g key={card.rule.id}>
              <polyline
                points={`${cardEdgeX},${startY} ${midX},${midY} ${activeEndX},${activeEndY}`}
                fill="none"
                stroke={stroke}
                strokeWidth={isHovered ? 2.75 : 1.75}
                strokeLinejoin="round"
                strokeDasharray={isDraggingThis ? "5 4" : card.rule.enabled ? undefined : "6 4"}
              />
              {projectedExploded?.visible && (
                <circle cx={midX} cy={midY} r={isHovered ? 4.5 : 3.5} fill="rgba(15, 23, 42, 0.9)" stroke={dotFill} strokeWidth={isHovered ? 2 : 1.5} />
              )}
              <circle
                cx={activeEndX}
                cy={activeEndY}
                r={isHovered ? 7 : 5.5}
                fill={dotFill}
                stroke="rgba(10, 14, 22, 0.95)"
                strokeWidth={isHovered ? 2 : 1.75}
                style={{ pointerEvents: "auto", cursor: isDraggingThis ? "grabbing" : "grab" }}
                onPointerDown={(e) => {
                  e.stopPropagation();
                  const rect = containerRef.current?.getBoundingClientRect();
                  if (!rect) return;
                  setDragJoint({ ruleId: card.rule.id, x: e.clientX - rect.left, y: e.clientY - rect.top });
                }}
              >
                <title>Drag onto another skeleton joint to reassign ({shortJointLabel(card.rule.jointName)})</title>
              </circle>
            </g>
          );
        })}
        {dragJoint && projectedJoints.map((j) => {
          const isSnapped = snappedJoint?.name === j.name;
          return (
            <g key={j.name}>
              <circle
                cx={j.x}
                cy={j.y}
                r={isSnapped ? 7 : 3.5}
                fill={isSnapped ? "#38bdf8" : "rgba(226, 232, 240, 0.65)"}
                stroke={isSnapped ? "#ffffff" : "rgba(15, 23, 42, 0.9)"}
                strokeWidth={isSnapped ? 2 : 1}
              />
              {isSnapped && (
                <text
                  x={j.x + 11}
                  y={j.y + 4}
                  fill="#f8fafc"
                  fontSize="11"
                  fontWeight="600"
                  style={{ paintOrder: "stroke", stroke: "rgba(10, 14, 22, 0.92)", strokeWidth: 3 }}
                >
                  {j.label}
                </text>
              )}
            </g>
          );
        })}
      </svg>

      {attachments.length === 0 ? (
        <div className="character-exploded-empty">
          No joint attachments yet. Add attachments in the Character inspector to configure them here.
        </div>
      ) : (
        <>
          {leftCards.map((card) => renderCard(card, "left"))}
          {rightCards.map((card) => renderCard(card, "right"))}
        </>
      )}

      {(headGrooms.length > 0 || skinnedClothing.length > 0 || clothCaches.length > 0) && (
        <div className="character-exploded-assembly" role="region" aria-label="Character assembly elements">
          <span className="character-exploded-assembly-label">Assembly</span>
          {headGrooms.map((g, idx) => (
            <button
              key={g.id}
              type="button"
              className={`character-exploded-chip ${g.enabled ? "is-on" : ""}`}
              title={`Head groom: ${g.targetQuery || "groom"}`}
              onClick={() => onToggleHeadGroom?.(g.id, !g.enabled)}
            >
              <span className="character-exploded-chip-dot" />
              Groom: {shortTargetLabel(g.targetQuery || "", idx)}
            </button>
          ))}
          {skinnedClothing.map((c, idx) => (
            <span
              key={c.id}
              className="character-exploded-chip is-on is-static"
              title={`Skinned clothing: ${c.primPath || c.meshPattern || "garment"}`}
            >
              <span className="character-exploded-chip-dot" />
              Cloth: {shortTargetLabel(c.primPath || c.meshPattern || "", idx)}
            </span>
          ))}
          {clothCaches.map((cc, idx) => (
            <button
              key={cc.id}
              type="button"
              className={`character-exploded-chip ${cc.enabled ? "is-on" : ""}`}
              title={`Cloth cache: ${cc.dependencyId || "cache"}`}
              onClick={() => onToggleClothCache?.(cc.id, !cc.enabled)}
            >
              <span className="character-exploded-chip-dot" />
              Cache #{idx + 1}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
