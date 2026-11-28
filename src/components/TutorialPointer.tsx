import { useEffect, useState } from "react";

interface MinimalProjectNode {
  id: string;
  position: { x: number; y: number };
  [key: string]: unknown;
}

interface MinimalProject {
  nodes: MinimalProjectNode[];
  [key: string]: unknown;
}

export interface TutorialPointerState {
  visible: boolean;
  x: number;
  y: number;
  pressing: boolean;
  badge: string;
  rippleKey: number;
  rippleX: number;
  rippleY: number;
}

export interface TutorialActionHelpers<P extends MinimalProject = MinimalProject> {
  getProject: () => P;
  applyProject: (next: P, label: string, selectedOverride?: string | null, recordHistory?: boolean) => void;
  select: (nodeId: string) => void;
}

type Listener = (state: TutorialPointerState) => void;

const state: TutorialPointerState = {
  visible: false,
  x: 320,
  y: 220,
  pressing: false,
  badge: "",
  rippleKey: 0,
  rippleX: 320,
  rippleY: 220,
};

const listeners = new Set<Listener>();

function emit() {
  const snapshot = { ...state };
  for (const fn of listeners) fn(snapshot);
}

function sleep(ms: number) {
  return new Promise<void>((resolve) => setTimeout(resolve, ms));
}

function easeInOutCubic(t: number): number {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

async function animateTo(targetX: number, targetY: number, durationMs = 550) {
  state.visible = true;
  const startX = state.x;
  const startY = state.y;
  const duration = Math.max(80, durationMs);
  const start = performance.now();

  await new Promise<void>((resolve) => {
    function step(now: number) {
      const p = Math.min(1, (now - start) / duration);
      const e = easeInOutCubic(p);
      state.x = startX + (targetX - startX) * e;
      state.y = startY + (targetY - startY) * e;
      emit();
      if (p < 1) {
        requestAnimationFrame(step);
      } else {
        resolve();
      }
    }
    requestAnimationFrame(step);
  });
}

function findTargetElement(args: Record<string, unknown>): HTMLElement | null {
  if (typeof args.nodeId === "string" && args.nodeId) {
    const el = document.querySelector(`.react-flow__node[data-id="${CSS.escape(args.nodeId)}"]`);
    if (el instanceof HTMLElement) return el;
  }
  if (typeof args.selector === "string" && args.selector) {
    const el = document.querySelector(args.selector);
    if (el instanceof HTMLElement) return el;
  }
  if (typeof args.text === "string" && args.text.trim()) {
    const needle = args.text.trim().toLowerCase();
    const candidates = Array.from(document.querySelectorAll("button, [role='button'], a, label"));
    const exact = candidates.find(
      (el) => el instanceof HTMLElement && el.offsetParent !== null && (el.textContent || "").trim().toLowerCase() === needle,
    );
    if (exact instanceof HTMLElement) return exact;
    const partial = candidates.find(
      (el) => el instanceof HTMLElement && el.offsetParent !== null && (el.textContent || "").trim().toLowerCase().includes(needle),
    );
    if (partial instanceof HTMLElement) return partial;
    const selects = Array.from(document.querySelectorAll("select"));
    const matchingSelect = selects.find((sel) => {
      if (!(sel instanceof HTMLSelectElement) || sel.offsetParent === null) return false;
      const selectedLabel = sel.options[sel.selectedIndex]?.textContent || "";
      return selectedLabel.toLowerCase().includes(needle) || Array.from(sel.options).some((o) => (o.textContent || "").toLowerCase().includes(needle));
    });
    if (matchingSelect) return matchingSelect;
  }
  return null;
}

function centerOf(el: HTMLElement): { x: number; y: number } {
  const r = el.getBoundingClientRect();
  return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
}

export async function runTutorialAction<P extends MinimalProject>(
  args: Record<string, unknown>,
  helpers: TutorialActionHelpers<P>,
): Promise<Record<string, unknown>> {
  const kind = String(args.kind ?? "");
  const durationMs = typeof args.durationMs === "number" ? args.durationMs : 550;

  if (kind === "show") {
    if (typeof args.x === "number") state.x = args.x;
    if (typeof args.y === "number") state.y = args.y;
    state.visible = true;
    emit();
    return { visible: true, x: state.x, y: state.y };
  }

  if (kind === "hide") {
    state.visible = false;
    state.pressing = false;
    state.badge = "";
    emit();
    return { visible: false };
  }

  if (kind === "move_to") {
    const el = findTargetElement(args);
    const pt = el
      ? centerOf(el)
      : {
          x: typeof args.x === "number" ? args.x : state.x,
          y: typeof args.y === "number" ? args.y : state.y,
        };
    await animateTo(pt.x, pt.y, durationMs);
    return { moved: true, x: Math.round(pt.x), y: Math.round(pt.y) };
  }

  if (kind === "click") {
    const el = findTargetElement(args);
    if (!el) {
      throw new Error(`Tutorial target not found (nodeId=${String(args.nodeId ?? "")}, text=${String(args.text ?? "")}, selector=${String(args.selector ?? "")})`);
    }
    const pt = centerOf(el);
    await animateTo(pt.x, pt.y, durationMs);
    state.pressing = true;
    state.rippleKey += 1;
    state.rippleX = pt.x;
    state.rippleY = pt.y;
    emit();
    await sleep(160);
    if (typeof args.nodeId === "string" && args.nodeId) {
      helpers.select(args.nodeId);
    } else {
      el.click();
    }
    await sleep(120);
    state.pressing = false;
    emit();
    return { clicked: true, x: Math.round(pt.x), y: Math.round(pt.y) };
  }

  if (kind === "drag_node") {
    const nodeId = String(args.nodeId ?? "");
    const project = helpers.getProject();
    const node = project.nodes.find((n) => n.id === nodeId);
    if (!node) throw new Error(`Node not found for drag: ${nodeId}`);

    const el = findTargetElement({ nodeId });
    const startPt = el ? centerOf(el) : { x: state.x, y: state.y };
    await animateTo(startPt.x, startPt.y, Math.min(450, durationMs));

    const startNodeX = node.position.x;
    const startNodeY = node.position.y;
    const targetNodeX =
      typeof args.x === "number" ? args.x : startNodeX + (typeof args.dx === "number" ? args.dx : 0);
    const targetNodeY =
      typeof args.y === "number" ? args.y : startNodeY + (typeof args.dy === "number" ? args.dy : 0);

    state.pressing = true;
    state.rippleKey += 1;
    state.rippleX = startPt.x;
    state.rippleY = startPt.y;
    emit();
    helpers.select(nodeId);
    await sleep(120);

    const dragDuration = Math.max(250, durationMs);
    const startTime = performance.now();
    await new Promise<void>((resolve) => {
      function step(now: number) {
        const p = Math.min(1, (now - startTime) / dragDuration);
        const e = easeInOutCubic(p);
        const curX = startNodeX + (targetNodeX - startNodeX) * e;
        const curY = startNodeY + (targetNodeY - startNodeY) * e;
        const cur = helpers.getProject();
        const updated = {
          ...cur,
          nodes: cur.nodes.map((n) => (n.id === nodeId ? { ...n, position: { x: curX, y: curY } } : n)),
        } as P;
        helpers.applyProject(updated, `Drag ${nodeId}`, nodeId, p >= 1);
        const movedEl = findTargetElement({ nodeId });
        if (movedEl) {
          const c = centerOf(movedEl);
          state.x = c.x;
          state.y = c.y;
          emit();
        }
        if (p < 1) {
          requestAnimationFrame(step);
        } else {
          resolve();
        }
      }
      requestAnimationFrame(step);
    });

    await sleep(100);
    state.pressing = false;
    emit();
    return { dragged: true, nodeId, x: targetNodeX, y: targetNodeY };
  }

  if (kind === "drag_viewport") {
    const vp = (typeof args.selector === "string" && args.selector
      ? document.querySelector(args.selector)
      : document.querySelector(".scene-input, .native-viewport, .viewport-canvas, .viewport")) as HTMLElement | null;
    if (!vp) throw new Error("Viewport element not found");
    const r = vp.getBoundingClientRect();
    const startX = typeof args.x === "number" ? args.x : r.left + r.width * 0.5;
    const startY = typeof args.y === "number" ? args.y : r.top + r.height * 0.55;
    const dx = typeof args.dx === "number" ? args.dx : 140;
    const dy = typeof args.dy === "number" ? args.dy : -40;
    const button = typeof args.button === "number" ? args.button : 0;
    const badge = typeof args.badge === "string" ? args.badge : "";
    const isPan = button === 1 || button === 2 || Boolean(args.shiftKey);

    await animateTo(startX, startY, Math.min(450, durationMs));
    state.pressing = true;
    state.badge = badge;
    state.rippleKey += 1;
    state.rippleX = startX;
    state.rippleY = startY;
    emit();

    const cur0 = helpers.getProject() as Record<string, unknown>;
    const vp0 = (cur0.viewport as Record<string, unknown> | undefined) || {};
    const cam0 = (vp0.camera as Record<string, number | string> | undefined) || {
      yaw: 35,
      pitch: 20,
      zoom: 1,
      panX: 0,
      panY: 0,
      projection: "perspective",
    };
    const startYaw = Number(cam0.yaw ?? 35);
    const startPitch = Number(cam0.pitch ?? 20);
    const startPanX = Number(cam0.panX ?? 0);
    const startPanY = Number(cam0.panY ?? 0);
    const startZoom = Number(cam0.zoom ?? 1);

    const dragDuration = Math.max(300, durationMs);
    const t0 = performance.now();
    let lastCamApply = 0;
    await new Promise<void>((resolve) => {
      function step(now: number) {
        const p = Math.min(1, (now - t0) / dragDuration);
        const e = easeInOutCubic(p);
        const cx = startX + dx * e;
        const cy = startY + dy * e;
        state.x = cx;
        state.y = cy;
        emit();
        if (p >= 1 || now - lastCamApply >= 65) {
          lastCamApply = now;
          const cur = helpers.getProject() as Record<string, unknown>;
          const curVp = (cur.viewport as Record<string, unknown> | undefined) || {};
          const nextCam = isPan
            ? { ...cam0, panX: startPanX - ((dx * e) / 250) * startZoom, panY: startPanY + ((dy * e) / 250) * startZoom }
            : { ...cam0, yaw: startYaw - dx * e * 0.4, pitch: Math.max(-90, Math.min(90, startPitch + dy * e * 0.4)) };
          helpers.applyProject({ ...cur, viewport: { ...curVp, camera: nextCam } } as unknown as P, "Tutorial camera drag", null, false);
        }
        if (p < 1) requestAnimationFrame(step);
        else resolve();
      }
      requestAnimationFrame(step);
    });
    await sleep(160);
    state.pressing = false;
    state.badge = "";
    emit();
    return { draggedViewport: true, dx, dy };
  }

  if (kind === "wheel_viewport") {
    const vp = (typeof args.selector === "string" && args.selector
      ? document.querySelector(args.selector)
      : document.querySelector(".scene-input, .native-viewport, .viewport-canvas, .viewport")) as HTMLElement | null;
    if (!vp) throw new Error("Viewport element not found");
    const r = vp.getBoundingClientRect();
    const cx = typeof args.x === "number" ? args.x : r.left + r.width * 0.5;
    const cy = typeof args.y === "number" ? args.y : r.top + r.height * 0.55;
    const totalDelta = typeof args.dy === "number" ? args.dy : -360;
    const steps = 8;
    const badge = typeof args.badge === "string" ? args.badge : "Scroll (Zoom)";

    await animateTo(cx, cy, 400);
    state.badge = badge;
    emit();

    const cur0 = helpers.getProject() as Record<string, unknown>;
    const vp0 = (cur0.viewport as Record<string, unknown> | undefined) || {};
    const cam0 = (vp0.camera as Record<string, number | string> | undefined) || {
      yaw: 35,
      pitch: 20,
      zoom: 1,
      panX: 0,
      panY: 0,
      projection: "perspective",
    };
    const startZoom = Number(cam0.zoom ?? 1);
    const factor = totalDelta < 0 ? 0.7 : 1.45;
    const targetZoom = Math.max(0.002, Math.min(100, startZoom * factor));

    for (let i = 1; i <= steps; i++) {
      const e = easeInOutCubic(i / steps);
      const cur = helpers.getProject() as Record<string, unknown>;
      const curVp = (cur.viewport as Record<string, unknown> | undefined) || {};
      const nextCam = { ...cam0, zoom: startZoom + (targetZoom - startZoom) * e };
      helpers.applyProject({ ...cur, viewport: { ...curVp, camera: nextCam } } as unknown as P, "Tutorial camera zoom", null, false);
      await sleep(80);
    }
    await sleep(160);
    state.badge = "";
    emit();
    return { wheeledViewport: true, dy: totalDelta };
  }

  if (kind === "select_option") {
    const el = findTargetElement(args);
    if (!(el instanceof HTMLSelectElement)) {
      throw new Error(`Select element not found (text=${String(args.text ?? "")}, selector=${String(args.selector ?? "")})`);
    }
    const optionQuery = String(args.option ?? args.value ?? "").trim().toLowerCase();
    const targetOpt = Array.from(el.options).find(
      (o) => o.value.toLowerCase() === optionQuery || (o.textContent || "").trim().toLowerCase().includes(optionQuery),
    );
    if (!targetOpt) {
      throw new Error(`Option not found: ${optionQuery}`);
    }
    const pt = centerOf(el);
    await animateTo(pt.x, pt.y, durationMs);
    state.pressing = true;
    state.rippleKey += 1;
    state.rippleX = pt.x;
    state.rippleY = pt.y;
    state.badge = (targetOpt.textContent || targetOpt.value).trim();
    emit();
    el.focus();
    await sleep(320);
    const setter = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, "value")?.set;
    if (setter) setter.call(el, targetOpt.value);
    else el.value = targetOpt.value;
    el.dispatchEvent(new Event("input", { bubbles: true }));
    el.dispatchEvent(new Event("change", { bubbles: true }));
    await sleep(320);
    state.pressing = false;
    state.badge = "";
    emit();
    return { selected: targetOpt.value, label: (targetOpt.textContent || "").trim() };
  }

  throw new Error(`Unknown tutorial action kind: ${kind}`);
}

export function TutorialPointer() {
  const [snap, setSnap] = useState<TutorialPointerState>(() => ({ ...state }));

  useEffect(() => {
    listeners.add(setSnap);
    return () => {
      listeners.delete(setSnap);
    };
  }, []);

  if (!snap.visible) return null;

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        pointerEvents: "none",
        zIndex: 99999,
        overflow: "hidden",
      }}
    >
      <style>{`
        @keyframes sublayer-tutorial-ripple {
          0% { transform: translate(-50%, -50%) scale(0.35); opacity: 0.95; }
          100% { transform: translate(-50%, -50%) scale(2.1); opacity: 0; }
        }
      `}</style>
      {snap.rippleKey > 0 && (
        <div
          key={snap.rippleKey}
          style={{
            position: "fixed",
            left: snap.rippleX,
            top: snap.rippleY,
            width: 34,
            height: 34,
            borderRadius: "50%",
            border: "3px solid #a78bfa",
            background: "rgba(167, 139, 250, 0.28)",
            animation: "sublayer-tutorial-ripple 480ms ease-out forwards",
          }}
        />
      )}
      <div
        style={{
          position: "fixed",
          left: snap.x,
          top: snap.y,
          transform: snap.pressing ? "scale(0.88)" : "scale(1)",
          transformOrigin: "0 0",
          transition: "transform 100ms ease-out",
          filter: "drop-shadow(0 3px 6px rgba(0,0,0,0.55))",
        }}
      >
        <svg width="30" height="30" viewBox="0 0 28 28" fill="none">
          <path
            d="M3 2.5L23.5 13.2L14.2 15.6L10.3 24.5L3 2.5Z"
            fill="#ffffff"
            stroke="#18181b"
            strokeWidth="2.2"
            strokeLinejoin="round"
          />
        </svg>
        {snap.badge && (
          <div
            style={{
              position: "absolute",
              left: 26,
              top: 20,
              whiteSpace: "nowrap",
              padding: "4px 10px",
              borderRadius: 6,
              background: "rgba(24, 24, 27, 0.92)",
              border: "1px solid rgba(167, 139, 250, 0.75)",
              color: "#f4f4f5",
              fontSize: 13,
              fontWeight: 600,
              fontFamily: "Segoe UI, system-ui, sans-serif",
              boxShadow: "0 4px 12px rgba(0,0,0,0.45)",
            }}
          >
            {snap.badge}
          </div>
        )}
      </div>
    </div>
  );
}
