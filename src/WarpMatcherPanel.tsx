import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { invoke, isTauri } from "@tauri-apps/api/core";
import type { MetahumanWarpSettings } from "./fileRegistry";

export type WarpPair = {
  id: string;
  /** Normalized [0..1] coordinates on the MetaHuman Head UV map (left pane) */
  mhX: number;
  mhY: number;
  /** Normalized [0..1] coordinates on the Imported Portrait (right pane) */
  ptX: number;
  ptY: number;
};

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

type Vec2 = { x: number; y: number };

/** Solve dense linear system A * x = b using Gaussian elimination with partial pivoting. */
function solveLinearSystem(A: Float64Array[], b: Float64Array): Float64Array | null {
  const n = b.length;
  const M = A.map((row, i) => {
    const r = new Float64Array(n + 1);
    r.set(row);
    r[n] = b[i];
    return r;
  });
  for (let col = 0; col < n; col++) {
    let pivot = col;
    let maxVal = Math.abs(M[col][col]);
    for (let row = col + 1; row < n; row++) {
      const v = Math.abs(M[row][col]);
      if (v > maxVal) {
        maxVal = v;
        pivot = row;
      }
    }
    if (maxVal < 1e-10) return null;
    if (pivot !== col) {
      const tmp = M[col];
      M[col] = M[pivot];
      M[pivot] = tmp;
    }
    const diag = M[col][col];
    for (let j = col; j <= n; j++) M[col][j] /= diag;
    for (let row = 0; row < n; row++) {
      if (row === col) continue;
      const factor = M[row][col];
      if (factor === 0) continue;
      for (let j = col; j <= n; j++) M[row][j] -= factor * M[col][j];
    }
  }
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = M[i][n];
  return out;
}

function tpsBasis(r2: number): number {
  return r2 > 1e-12 ? 0.5 * r2 * Math.log(r2) : 0;
}

type TpsModel = {
  src: Vec2[];
  wx: Float64Array;
  wy: Float64Array;
};

/** Fit a 2D Thin-Plate Spline mapping src (MetaHuman UV) -> dst (Portrait UV). */
function fitTps(src: Vec2[], dst: Vec2[], reg = 1e-4): TpsModel | null {
  const n = src.length;
  if (n < 3) return null;
  const m = n + 3;
  const A: Float64Array[] = Array.from({ length: m }, () => new Float64Array(m));
  const bx = new Float64Array(m);
  const by = new Float64Array(m);

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (i === j) {
        A[i][j] = reg;
      } else {
        const dx = src[i].x - src[j].x;
        const dy = src[i].y - src[j].y;
        A[i][j] = tpsBasis(dx * dx + dy * dy);
      }
    }
    A[i][n] = 1;
    A[i][n + 1] = src[i].x;
    A[i][n + 2] = src[i].y;
    A[n][i] = 1;
    A[n + 1][i] = src[i].x;
    A[n + 2][i] = src[i].y;
    bx[i] = dst[i].x;
    by[i] = dst[i].y;
  }

  const wx = solveLinearSystem(A, bx);
  const wy = solveLinearSystem(A, by);
  if (!wx || !wy) return null;
  return { src, wx, wy };
}

function evalTps(model: TpsModel, x: number, y: number): Vec2 {
  const n = model.src.length;
  let ox = model.wx[n] + model.wx[n + 1] * x + model.wx[n + 2] * y;
  let oy = model.wy[n] + model.wy[n + 1] * x + model.wy[n + 2] * y;
  for (let i = 0; i < n; i++) {
    const dx = x - model.src[i].x;
    const dy = y - model.src[i].y;
    const u = tpsBasis(dx * dx + dy * dy);
    ox += model.wx[i] * u;
    oy += model.wy[i] * u;
  }
  return { x: ox, y: oy };
}

/** Bake warped unwrapped MetaHuman UV texture onto an offscreen canvas. */
function bakeWarpedUv(
  mhImg: HTMLImageElement | null,
  ptImg: HTMLImageElement,
  pairs: { mh: Vec2; pt: Vec2 }[],
  size: number,
  feather: number,
  flipPortrait: boolean,
): HTMLCanvasElement | null {
  if (pairs.length < 3) return null;
  const model = fitTps(
    pairs.map((p) => p.mh),
    pairs.map((p) => p.pt),
    2e-4,
  );
  if (!model) return null;

  // Prepare portrait pixel buffer
  const ptCanvas = document.createElement("canvas");
  ptCanvas.width = ptImg.naturalWidth || ptImg.width;
  ptCanvas.height = ptImg.naturalHeight || ptImg.height;
  const ptCtx = ptCanvas.getContext("2d");
  if (!ptCtx) return null;
  if (flipPortrait) {
    ptCtx.translate(ptCanvas.width, 0);
    ptCtx.scale(-1, 1);
  }
  ptCtx.drawImage(ptImg, 0, 0);
  const ptData = ptCtx.getImageData(0, 0, ptCanvas.width, ptCanvas.height);
  const ptPx = ptData.data;
  const ptW = ptCanvas.width;
  const ptH = ptCanvas.height;

  // Prepare base output canvas (starts from MetaHuman UV reference or neutral skin)
  const outCanvas = document.createElement("canvas");
  outCanvas.width = size;
  outCanvas.height = size;
  const outCtx = outCanvas.getContext("2d");
  if (!outCtx) return null;
  if (mhImg) {
    outCtx.drawImage(mhImg, 0, 0, size, size);
  } else {
    outCtx.fillStyle = "#c89b84";
    outCtx.fillRect(0, 0, size, size);
  }
  const outData = outCtx.getImageData(0, 0, size, size);
  const outPx = outData.data;

  // Estimate portrait studio background color from top-left and top-right corners
  // so grey/flat backdrop pixels under the jaw or behind the ear blend back into the original UV skin.
  const samplePt = (u: number, v: number): [number, number, number] => {
    const sx = Math.min(ptW - 1, Math.max(0, Math.round(u * (ptW - 1))));
    const sy = Math.min(ptH - 1, Math.max(0, Math.round(v * (ptH - 1))));
    const idx = (sy * ptW + sx) * 4;
    return [ptPx[idx], ptPx[idx + 1], ptPx[idx + 2]];
  };
  const cTL = samplePt(0.03, 0.03);
  const cTR = samplePt(0.97, 0.03);
  const bgR = (cTL[0] + cTR[0]) * 0.5;
  const bgG = (cTL[1] + cTR[1]) * 0.5;
  const bgB = (cTL[2] + cTR[2]) * 0.5;
  const bgConsistent =
    Math.abs(cTL[0] - cTR[0]) + Math.abs(cTL[1] - cTR[1]) + Math.abs(cTL[2] - cTR[2]) < 45;

  // Color-match the underlying MetaHuman UV skin tone to the portrait's face skin tone
  // so feathered borders around the jaw, ears, and neck blend seamlessly into the original UV.
  if (mhImg && pairs.length >= 3) {
    let sumPtR = 0, sumPtG = 0, sumPtB = 0;
    let sumMhR = 0, sumMhG = 0, sumMhB = 0;
    for (const p of pairs) {
      const [pr, pg, pb] = samplePt(p.pt.x, p.pt.y);
      sumPtR += pr; sumPtG += pg; sumPtB += pb;
      const mx = Math.min(size - 1, Math.max(0, Math.round(p.mh.x * (size - 1))));
      const my = Math.min(size - 1, Math.max(0, Math.round(p.mh.y * (size - 1))));
      const mi = (my * size + mx) * 4;
      sumMhR += outPx[mi]; sumMhG += outPx[mi + 1]; sumMhB += outPx[mi + 2];
    }
    const gR = Math.min(1.35, Math.max(0.7, (sumPtR + 1) / (sumMhR + 1)));
    const gG = Math.min(1.35, Math.max(0.7, (sumPtG + 1) / (sumMhG + 1)));
    const gB = Math.min(1.35, Math.max(0.7, (sumPtB + 1) / (sumMhB + 1)));
    for (let i = 0; i < outPx.length; i += 4) {
      outPx[i] = Math.min(255, Math.max(0, Math.round(outPx[i] * gR)));
      outPx[i + 1] = Math.min(255, Math.max(0, Math.round(outPx[i + 1] * gG)));
      outPx[i + 2] = Math.min(255, Math.max(0, Math.round(outPx[i + 2] * gB)));
    }
  }

  // Compute bounding ellipse of matched MetaHuman UV control points for smooth edge feathering
  let minU = 1, maxU = 0, minV = 1, maxV = 0;
  for (const p of pairs) {
    if (p.mh.x < minU) minU = p.mh.x;
    if (p.mh.x > maxU) maxU = p.mh.x;
    if (p.mh.y < minV) minV = p.mh.y;
    if (p.mh.y > maxV) maxV = p.mh.y;
  }
  const cx = (minU + maxU) * 0.5;
  const cy = (minV + maxV) * 0.5;
  const rx = Math.max(0.08, (maxU - minU) * 0.5 + 0.05);
  const ry = Math.max(0.08, (maxV - minV) * 0.5 + 0.05);
  const featherWidth = Math.max(0.04, feather * 0.45);

  // Pass 1: compute warped portrait RGB + raw alpha mask (ellipse feather + studio background rejection)
  const warpR = new Float32Array(size * size);
  const warpG = new Float32Array(size * size);
  const warpB = new Float32Array(size * size);
  const alphaBuf = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    const v = y / (size - 1);
    const dy = (v - cy) / ry;
    for (let x = 0; x < size; x++) {
      const u = x / (size - 1);
      const dx = (u - cx) / rx;
      const dist = Math.sqrt(dx * dx + dy * dy);
      if (dist > 1.0 + featherWidth) continue;

      const mapped = evalTps(model, u, v);
      if (mapped.x < 0 || mapped.x > 1 || mapped.y < 0 || mapped.y > 1) continue;

      // Bilinear sample from portrait
      const sx = mapped.x * (ptW - 1);
      const sy = mapped.y * (ptH - 1);
      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      const x1 = Math.min(ptW - 1, x0 + 1);
      const y1 = Math.min(ptH - 1, y0 + 1);
      const fx = sx - x0;
      const fy = sy - y0;

      const i00 = (y0 * ptW + x0) * 4;
      const i10 = (y0 * ptW + x1) * 4;
      const i01 = (y1 * ptW + x0) * 4;
      const i11 = (y1 * ptW + x1) * 4;

      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;

      const r = ptPx[i00] * w00 + ptPx[i10] * w10 + ptPx[i01] * w01 + ptPx[i11] * w11;
      const g = ptPx[i00 + 1] * w00 + ptPx[i10 + 1] * w10 + ptPx[i01 + 1] * w01 + ptPx[i11 + 1] * w11;
      const b = ptPx[i00 + 2] * w00 + ptPx[i10 + 2] * w10 + ptPx[i01 + 2] * w01 + ptPx[i11 + 2] * w11;

      let alpha = 1.0;
      if (dist > 1.0 - featherWidth) {
        const t = Math.min(1, Math.max(0, (dist - (1.0 - featherWidth)) / (2 * featherWidth)));
        alpha = 1.0 - t * t * (3 - 2 * t);
      }
      // Reject portrait studio background pixels so they blend back into the original UV skin
      if (bgConsistent) {
        const bgDist = Math.sqrt((r - bgR) ** 2 + (g - bgG) ** 2 + (b - bgB) ** 2);
        if (bgDist < 44) {
          const bgAlpha = Math.max(0, Math.min(1, (bgDist - 18) / 26));
          alpha *= bgAlpha * bgAlpha;
        }
      }

      const idx = y * size + x;
      warpR[idx] = r;
      warpG[idx] = g;
      warpB[idx] = b;
      alphaBuf[idx] = alpha;
    }
  }

  // Pass 2: fast separable box-blur on alphaBuf so background-cutout edges (jaw/ear) feather smoothly
  const blurRad = Math.max(3, Math.round(feather * size * 0.022));
  const tmpAlpha = new Float32Array(size * size);
  const win = blurRad * 2 + 1;
  // Horizontal pass
  for (let y = 0; y < size; y++) {
    const row = y * size;
    let sum = 0;
    for (let k = -blurRad; k <= blurRad; k++) {
      sum += alphaBuf[row + Math.min(size - 1, Math.max(0, k))];
    }
    for (let x = 0; x < size; x++) {
      tmpAlpha[row + x] = sum / win;
      const subX = Math.max(0, x - blurRad);
      const addX = Math.min(size - 1, x + blurRad + 1);
      sum += alphaBuf[row + addX] - alphaBuf[row + subX];
    }
  }
  // Vertical pass + composite onto color-matched MetaHuman UV
  for (let x = 0; x < size; x++) {
    let sum = 0;
    for (let k = -blurRad; k <= blurRad; k++) {
      sum += tmpAlpha[Math.min(size - 1, Math.max(0, k)) * size + x];
    }
    for (let y = 0; y < size; y++) {
      const idx = y * size + x;
      // Multiply blurred alpha with raw alpha > 0 guard so we never pull black from unmapped pixels
      const blurred = sum / win;
      const a = alphaBuf[idx] > 0.001 ? Math.min(alphaBuf[idx], blurred) : 0;
      if (a > 0.001) {
        const oi = idx * 4;
        outPx[oi] = Math.round(outPx[oi] * (1 - a) + warpR[idx] * a);
        outPx[oi + 1] = Math.round(outPx[oi + 1] * (1 - a) + warpG[idx] * a);
        outPx[oi + 2] = Math.round(outPx[oi + 2] * (1 - a) + warpB[idx] * a);
        outPx[oi + 3] = 255;
      }
      const subY = Math.max(0, y - blurRad);
      const addY = Math.min(size - 1, y + blurRad + 1);
      sum += tmpAlpha[addY * size + x] - tmpAlpha[subY * size + x];
    }
  }

  outCtx.putImageData(outData, 0, 0);
  return outCanvas;
}

const PANE_SIZE = 340;
const PANE_GAP = 36;
const STAGE_W = PANE_SIZE * 2 + PANE_GAP;
const STAGE_H = PANE_SIZE;

let lastWindowPos = { x: 140, y: 70 };
let lastWindowWidth = STAGE_W + 28;
const MIN_WINDOW_WIDTH = 520;

export function WarpMatcherPanel({
  headDnaPath,
  portraitPath,
  initialSettings,
  onSettingsChange,
  onPortraitChange,
  onApplyTexture,
  onStatus,
  onClose,
}: {
  headDnaPath: string;
  portraitPath: string;
  initialSettings: MetahumanWarpSettings | undefined;
  onSettingsChange: (settings: MetahumanWarpSettings) => void;
  onPortraitChange: (path: string) => void;
  onApplyTexture: (savedPath: string) => void;
  onStatus: (message: string) => void;
  onClose: () => void;
}) {
  const [pos, setPosState] = useState(lastWindowPos);
  const setPos = (p: { x: number; y: number }) => {
    lastWindowPos = p;
    setPosState(p);
  };
  const dragWindowRef = useRef<{ startX: number; startY: number; origX: number; origY: number } | null>(null);
  const [winW, setWinWState] = useState(lastWindowWidth);
  const resizeRef = useRef<{ startX: number; origW: number } | null>(null);
  const setWinW = (w: number) => {
    const clamped = Math.max(MIN_WINDOW_WIDTH, Math.min(w, window.innerWidth - 16));
    lastWindowWidth = clamped;
    setWinWState(clamped);
  };

  const [mhRefUrl, setMhRefUrl] = useState<string | null>(null);
  const [mhRefLabel, setMhRefLabel] = useState<string>("MetaHuman Head UV");
  const [portraitUrl, setPortraitUrl] = useState<string | null>(null);
  const [portraitLabel, setPortraitLabel] = useState<string>("No portrait loaded");

  const [pairs, setPairs] = useState<WarpPair[]>(initialSettings?.pairs ?? []);
  const [mirrorPairs, setMirrorPairs] = useState(initialSettings?.mirrorPairs ?? true);
  const [flipPortrait, setFlipPortrait] = useState(initialSettings?.flipPortrait ?? false);
  const [portraitCenterX, setPortraitCenterX] = useState(initialSettings?.portraitCenterX ?? 0.5);
  const [feather, setFeather] = useState(initialSettings?.feather ?? 0.35);
  const [showPreview, setShowPreview] = useState(false);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [baking, setBaking] = useState(false);

  const mhImgRef = useRef<HTMLImageElement | null>(null);
  const ptImgRef = useRef<HTMLImageElement | null>(null);
  const [mhAspect, setMhAspect] = useState(1);
  const [ptAspect, setPtAspect] = useState(1);
  const svgRef = useRef<SVGSVGElement | null>(null);

  // Active drag state: dragging a new line from MH -> Portrait, or dragging an existing endpoint, or dragging symmetry axis
  const [draftLine, setDraftLine] = useState<{ mhX: number; mhY: number; curX: number; curY: number } | null>(null);
  const [dragHandle, setDragHandle] = useState<{ id: string; side: "mh" | "pt" } | null>(null);
  const [draggingAxis, setDraggingAxis] = useState(false);

  // Synchronized zoom with independent per-pane pan (normalized [0..1] viewport top-left)
  const [zoom, setZoom] = useState(1);
  const [mhPan, setMhPan] = useState<Vec2>({ x: 0, y: 0 });
  const [ptPan, setPtPan] = useState<Vec2>({ x: 0, y: 0 });
  const panDragRef = useRef<{ side: "mh" | "pt"; startX: number; startY: number; origPan: Vec2 } | null>(null);
  const zoomStateRef = useRef({ zoom: 1, mhPan: { x: 0, y: 0 }, ptPan: { x: 0, y: 0 } });
  zoomStateRef.current = { zoom, mhPan, ptPan };

  const rightOffset = PANE_SIZE + PANE_GAP;

  const fitBox = (aspect: number) => {
    const a = aspect > 0.05 && Number.isFinite(aspect) ? aspect : 1;
    if (a >= 1) {
      const w = PANE_SIZE;
      const h = PANE_SIZE / a;
      return { ox: 0, oy: (PANE_SIZE - h) * 0.5, w, h };
    }
    const h = PANE_SIZE;
    const w = PANE_SIZE * a;
    return { ox: (PANE_SIZE - w) * 0.5, oy: 0, w, h };
  };
  const mhBox = fitBox(mhAspect);
  const ptBox = fitBox(ptAspect);

  const uvToLeftStage = (u: number, v: number): Vec2 => ({
    x: ((mhBox.ox + u * mhBox.w) / PANE_SIZE - mhPan.x) * zoom * PANE_SIZE,
    y: ((mhBox.oy + v * mhBox.h) / PANE_SIZE - mhPan.y) * zoom * PANE_SIZE,
  });
  const uvToRightStage = (u: number, v: number): Vec2 => ({
    x: rightOffset + ((ptBox.ox + u * ptBox.w) / PANE_SIZE - ptPan.x) * zoom * PANE_SIZE,
    y: ((ptBox.oy + v * ptBox.h) / PANE_SIZE - ptPan.y) * zoom * PANE_SIZE,
  });
  const leftStageToUv = (sx: number, sy: number): Vec2 => {
    const px = (mhPan.x + (sx / PANE_SIZE) / zoom) * PANE_SIZE;
    const py = (mhPan.y + (sy / PANE_SIZE) / zoom) * PANE_SIZE;
    return {
      x: Math.min(1, Math.max(0, (px - mhBox.ox) / mhBox.w)),
      y: Math.min(1, Math.max(0, (py - mhBox.oy) / mhBox.h)),
    };
  };
  const rightStageToUv = (sx: number, sy: number): Vec2 => {
    const px = (ptPan.x + ((sx - rightOffset) / PANE_SIZE) / zoom) * PANE_SIZE;
    const py = (ptPan.y + (sy / PANE_SIZE) / zoom) * PANE_SIZE;
    return {
      x: Math.min(1, Math.max(0, (px - ptBox.ox) / ptBox.w)),
      y: Math.min(1, Math.max(0, (py - ptBox.oy) / ptBox.h)),
    };
  };

  // Non-passive wheel listener so mouse-scroll zooms both panes at the cursor without scrolling the window
  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      e.stopPropagation();
      const rect = svg.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const sx = ((e.clientX - rect.left) / rect.width) * STAGE_W;
      const sy = ((e.clientY - rect.top) / rect.height) * STAGE_H;

      let relX = 0.5;
      if (sx >= 0 && sx <= PANE_SIZE) {
        relX = sx / PANE_SIZE;
      } else if (sx >= rightOffset && sx <= STAGE_W) {
        relX = (sx - rightOffset) / PANE_SIZE;
      }
      const relY = Math.min(1, Math.max(0, sy / PANE_SIZE));

      const { zoom: curZoom, mhPan: curMhPan, ptPan: curPtPan } = zoomStateRef.current;
      const factor = e.deltaY < 0 ? 1.2 : 1 / 1.2;
      const nextZoom = Math.min(12, Math.max(1, curZoom * factor));
      if (nextZoom <= 1.001) {
        setZoom(1);
        setMhPan({ x: 0, y: 0 });
        setPtPan({ x: 0, y: 0 });
        return;
      }
      const maxPan = 1 - 1 / nextZoom;
      const nextMhX = Math.min(maxPan, Math.max(0, curMhPan.x + relX / curZoom - relX / nextZoom));
      const nextMhY = Math.min(maxPan, Math.max(0, curMhPan.y + relY / curZoom - relY / nextZoom));
      const nextPtX = Math.min(maxPan, Math.max(0, curPtPan.x + relX / curZoom - relX / nextZoom));
      const nextPtY = Math.min(maxPan, Math.max(0, curPtPan.y + relY / curZoom - relY / nextZoom));
      setZoom(nextZoom);
      setMhPan({ x: nextMhX, y: nextMhY });
      setPtPan({ x: nextPtX, y: nextPtY });
    };
    svg.addEventListener("wheel", onWheel, { passive: false });
    return () => svg.removeEventListener("wheel", onWheel);
  }, [rightOffset]);

  const loadImageAsDataUrl = useCallback(async (filePath: string): Promise<string | null> => {
    if (!filePath.trim() || !isTauri()) return null;
    try {
      return await invoke<string>("read_image_data_url", { path: filePath });
    } catch {
      return null;
    }
  }, []);

  const onSettingsChangeRef = useRef(onSettingsChange);
  onSettingsChangeRef.current = onSettingsChange;
  const lastPersistedRef = useRef(JSON.stringify(initialSettings ?? null));
  const dragging = Boolean(draftLine || dragHandle || draggingAxis);

  // Sync incoming settings changes (e.g. from dragging 3D markers on the mesh in the main canvas)
  useEffect(() => {
    if (!initialSettings || dragging) return;
    const incoming = JSON.stringify(initialSettings);
    if (incoming === lastPersistedRef.current) return;
    lastPersistedRef.current = incoming;
    setPairs(initialSettings.pairs ?? []);
    setMirrorPairs(initialSettings.mirrorPairs ?? true);
    setFlipPortrait(initialSettings.flipPortrait ?? false);
    setPortraitCenterX(initialSettings.portraitCenterX ?? 0.5);
    setFeather(initialSettings.feather ?? 0.35);
  }, [initialSettings, dragging]);

  // Persist mappings/settings into the node whenever they change (not mid-drag), so closing
  // and reopening restores every editable edge, mirror option and slider.
  useEffect(() => {
    if (dragging) return;
    const settings: MetahumanWarpSettings = { pairs, mirrorPairs, flipPortrait, portraitCenterX, feather };
    const serialized = JSON.stringify(settings);
    if (serialized === lastPersistedRef.current) return;
    lastPersistedRef.current = serialized;
    onSettingsChangeRef.current(settings);
  }, [dragging, pairs, mirrorPairs, flipPortrait, portraitCenterX, feather]);

  // Restore the linked portrait when the window (re)opens.
  useEffect(() => {
    let cancelled = false;
    (async () => {
      if (!portraitPath.trim()) return;
      const url = await loadImageAsDataUrl(portraitPath);
      if (url && !cancelled) {
        setPortraitUrl(url);
        setPortraitLabel(portraitPath.split(/[\\/]/).pop() || portraitPath);
      }
    })();
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [portraitPath]);

  // Auto-load the ORIGINAL MetaHuman Head UV reference (never the warped override texture).
  useEffect(() => {
    let cancelled = false;
    (async () => {
      let target = "";
      if (headDnaPath.trim() && isTauri()) {
        try {
          const found = await invoke<string | null>("find_metahuman_head_basecolor", {
            dnaPath: headDnaPath,
          });
          if (found) target = found;
        } catch {
          // Best-effort lookup
        }
      }
      if (!target || cancelled) return;
      const url = await loadImageAsDataUrl(target);
      if (url && !cancelled) {
        setMhRefUrl(url);
        setMhRefLabel(target.split(/[\\/]/).pop() || "Head_Basecolor.png");
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [headDnaPath, loadImageAsDataUrl]);

  // Keep HTMLImageElement refs synced for baking
  useEffect(() => {
    if (!mhRefUrl) {
      mhImgRef.current = null;
      return;
    }
    const img = new Image();
    img.onload = () => {
      mhImgRef.current = img;
      if (img.naturalWidth > 0 && img.naturalHeight > 0) {
        setMhAspect(img.naturalWidth / img.naturalHeight);
      }
    };
    img.src = mhRefUrl;
  }, [mhRefUrl]);

  useEffect(() => {
    if (!portraitUrl) {
      ptImgRef.current = null;
      return;
    }
    const img = new Image();
    img.onload = () => {
      ptImgRef.current = img;
      if (img.naturalWidth > 0 && img.naturalHeight > 0) {
        setPtAspect(img.naturalWidth / img.naturalHeight);
      }
    };
    img.src = portraitUrl;
  }, [portraitUrl]);

  // Expand user pairs with automatic mirrored twins when mirrorPairs is enabled
  const effectivePairs = useMemo(() => {
    const out: { mh: Vec2; pt: Vec2; mirrored: boolean; id: string; color: string }[] = [];
    pairs.forEach((p, idx) => {
      const color = PAIR_COLORS[idx % PAIR_COLORS.length];
      out.push({
        mh: { x: p.mhX, y: p.mhY },
        pt: { x: p.ptX, y: p.ptY },
        mirrored: false,
        id: p.id,
        color,
      });
      if (mirrorPairs && Math.abs(p.mhX - 0.5) > 0.02) {
        const mirMhX = Math.min(1, Math.max(0, 1.0 - p.mhX));
        const mirPtX = Math.min(1, Math.max(0, 2.0 * portraitCenterX - p.ptX));
        out.push({
          mh: { x: mirMhX, y: p.mhY },
          pt: { x: mirPtX, y: p.ptY },
          mirrored: true,
          id: `${p.id}_m`,
          color,
        });
      }
    });
    return out;
  }, [pairs, mirrorPairs, portraitCenterX]);

  // Update 512x512 live preview when toggled on
  useEffect(() => {
    if (!showPreview || !ptImgRef.current || effectivePairs.length < 3) {
      setPreviewUrl(null);
      return;
    }
    const canvas = bakeWarpedUv(
      mhImgRef.current,
      ptImgRef.current,
      effectivePairs,
      512,
      feather,
      flipPortrait,
    );
    setPreviewUrl(canvas ? canvas.toDataURL("image/png") : null);
  }, [showPreview, effectivePairs, feather, flipPortrait]);

  async function importPortrait() {
    if (!isTauri()) return;
    try {
      const { open } = await import("@tauri-apps/plugin-dialog");
      const file = await open({
        multiple: false,
        filters: [{ name: "Portrait Image", extensions: ["png", "jpg", "jpeg", "webp"] }],
      });
      if (typeof file !== "string") return;
      const url = await loadImageAsDataUrl(file);
      if (url) {
        setPortraitUrl(url);
        onPortraitChange(file);
        setPortraitLabel(file.split(/[\\/]/).pop() || file);
      }
    } catch (error) {
      onStatus(`Portrait import failed: ${String(error)}`);
    }
  }

  async function loadUvReference() {
    if (!isTauri()) return;
    try {
      const { open } = await import("@tauri-apps/plugin-dialog");
      const file = await open({
        multiple: false,
        filters: [{ name: "MetaHuman Head UV", extensions: ["png", "jpg", "jpeg", "webp"] }],
      });
      if (typeof file !== "string") return;
      const url = await loadImageAsDataUrl(file);
      if (url) {
        setMhRefUrl(url);
        setMhRefLabel(file.split(/[\\/]/).pop() || file);
      }
    } catch (error) {
      onStatus(`UV reference load failed: ${String(error)}`);
    }
  }

  async function saveAndApply() {
    if (!ptImgRef.current) {
      onStatus("Import a portrait image first.");
      return;
    }
    if (effectivePairs.length < 3) {
      onStatus("Drag at least 3 correspondence lines from the MetaHuman Head UV to the portrait.");
      return;
    }
    if (!isTauri()) return;
    try {
      const { save } = await import("@tauri-apps/plugin-dialog");
      const dest = await save({
        defaultPath: "Head_Basecolor_Warped.png",
        filters: [{ name: "PNG Texture", extensions: ["png"] }],
      });
      if (typeof dest !== "string" || !dest.trim()) return;
      setBaking(true);
      await new Promise((r) => setTimeout(r, 20));
      const canvas = bakeWarpedUv(
        mhImgRef.current,
        ptImgRef.current,
        effectivePairs,
        2048,
        feather,
        flipPortrait,
      );
      if (!canvas) {
        onStatus("Warp solver failed — try spreading correspondence lines across eyes, nose, and lips.");
        setBaking(false);
        return;
      }
      const dataUrl = canvas.toDataURL("image/png");
      await invoke("save_base64_png", { path: dest, dataBase64: dataUrl });
      onApplyTexture(dest);
      onStatus(`Saved 2048×2048 warped MetaHuman UV texture to ${dest} and applied to MetaHuman.`);
    } catch (error) {
      onStatus(`Warp bake/save failed: ${String(error)}`);
    } finally {
      setBaking(false);
    }
  }

  function svgPoint(e: React.PointerEvent<SVGSVGElement>): Vec2 {
    const rect = svgRef.current!.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * STAGE_W;
    const y = ((e.clientY - rect.top) / rect.height) * STAGE_H;
    return { x, y };
  }

  function onStagePointerDown(e: React.PointerEvent<SVGSVGElement>) {
    const pt = svgPoint(e);
    // Middle-click or Alt+drag pans the hovered pane individually
    if (zoom > 1 && (e.button === 1 || e.altKey)) {
      e.preventDefault();
      const side: "mh" | "pt" = pt.x >= rightOffset ? "pt" : "mh";
      e.currentTarget.setPointerCapture(e.pointerId);
      panDragRef.current = {
        side,
        startX: pt.x,
        startY: pt.y,
        origPan: side === "mh" ? { ...mhPan } : { ...ptPan },
      };
      return;
    }
    // Start dragging a new line if clicked inside the Left (MetaHuman UV) pane
    if (pt.x >= 0 && pt.x <= PANE_SIZE && pt.y >= 0 && pt.y <= PANE_SIZE) {
      e.currentTarget.setPointerCapture(e.pointerId);
      const uv = leftStageToUv(pt.x, pt.y);
      setDraftLine({
        mhX: uv.x,
        mhY: uv.y,
        curX: pt.x,
        curY: pt.y,
      });
    }
  }

  function onStagePointerMove(e: React.PointerEvent<SVGSVGElement>) {
    const pt = svgPoint(e);
    if (panDragRef.current) {
      const dx = (pt.x - panDragRef.current.startX) / (PANE_SIZE * zoom);
      const dy = (pt.y - panDragRef.current.startY) / (PANE_SIZE * zoom);
      const maxPan = 1 - 1 / zoom;
      const next = {
        x: Math.min(maxPan, Math.max(0, panDragRef.current.origPan.x - dx)),
        y: Math.min(maxPan, Math.max(0, panDragRef.current.origPan.y - dy)),
      };
      if (panDragRef.current.side === "mh") {
        setMhPan(next);
      } else {
        setPtPan(next);
      }
      return;
    }
    if (draggingAxis) {
      const uv = rightStageToUv(pt.x, pt.y);
      setPortraitCenterX(Math.min(0.9, Math.max(0.1, uv.x)));
      return;
    }
    if (dragHandle) {
      setPairs((prev) =>
        prev.map((p) => {
          if (p.id !== dragHandle.id) return p;
          if (dragHandle.side === "mh") {
            const uv = leftStageToUv(pt.x, pt.y);
            return { ...p, mhX: uv.x, mhY: uv.y };
          }
          const uv = rightStageToUv(pt.x, pt.y);
          return { ...p, ptX: uv.x, ptY: uv.y };
        }),
      );
      return;
    }
    if (draftLine) {
      setDraftLine({ ...draftLine, curX: pt.x, curY: pt.y });
    }
  }

  function onStagePointerUp(e: React.PointerEvent<SVGSVGElement>) {
    if (panDragRef.current) {
      panDragRef.current = null;
      return;
    }
    if (draggingAxis) {
      setDraggingAxis(false);
      return;
    }
    if (dragHandle) {
      setDragHandle(null);
      return;
    }
    if (draftLine) {
      const pt = svgPoint(e);
      if (pt.x >= rightOffset && pt.x <= STAGE_W && pt.y >= 0 && pt.y <= PANE_SIZE) {
        const uv = rightStageToUv(pt.x, pt.y);
        setPairs((prev) => [
          ...prev,
          {
            id: `wp_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
            mhX: draftLine.mhX,
            mhY: draftLine.mhY,
            ptX: uv.x,
            ptY: uv.y,
          },
        ]);
      }
      setDraftLine(null);
    }
  }

  return (
    <div
      style={{
        position: "fixed",
        maxHeight: "calc(100vh - 16px)",
        overflow: "auto",
        left: pos.x,
        top: pos.y,
        zIndex: 1200,
        width: winW,
        background: "#1c1f26",
        border: "1px solid #3a4150",
        borderRadius: 8,
        boxShadow: "0 14px 36px rgba(0,0,0,0.55)",
        color: "#e6eaf2",
        fontSize: 12,
        userSelect: "none",
      }}
    >
      {/* Draggable Title Bar */}
      <div
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          dragWindowRef.current = {
            startX: e.clientX,
            startY: e.clientY,
            origX: pos.x,
            origY: pos.y,
          };
        }}
        onPointerMove={(e) => {
          if (!dragWindowRef.current) return;
          setPos({
            x: dragWindowRef.current.origX + (e.clientX - dragWindowRef.current.startX),
            y: Math.max(8, dragWindowRef.current.origY + (e.clientY - dragWindowRef.current.startY)),
          });
        }}
        onPointerUp={() => {
          dragWindowRef.current = null;
        }}
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          padding: "8px 12px",
          background: "#252a34",
          borderBottom: "1px solid #343b48",
          borderRadius: "8px 8px 0 0",
          cursor: "grab",
        }}
      >
        <strong style={{ fontSize: 13 }}>MetaHuman Portrait Warp Matcher</strong>
        <button
          type="button"
          onPointerDown={(e) => e.stopPropagation()}
          onClick={(e) => {
            e.stopPropagation();
            onClose();
          }}
          style={{ padding: "2px 8px", fontSize: 12, cursor: "pointer" }}
          title="Close Warp Matcher"
        >
          ×
        </button>
      </div>

      {/* Toolbar */}
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          gap: 8,
          alignItems: "center",
          padding: "8px 12px",
          borderBottom: "1px solid #2d3340",
        }}
      >
        <button type="button" disabled={!isTauri()} onClick={() => void loadUvReference()}>
          UV Ref…
        </button>
        <button type="button" disabled={!isTauri()} onClick={() => void importPortrait()}>
          Import Portrait…
        </button>
        <label style={{ display: "inline-flex", alignItems: "center", gap: 4, margin: 0 }}>
          <input
            type="checkbox"
            checked={mirrorPairs}
            onChange={(e) => setMirrorPairs(e.target.checked)}
          />
          Mirror Pairs (L ↔ R)
        </label>
        <label style={{ display: "inline-flex", alignItems: "center", gap: 4, margin: 0 }}>
          <input
            type="checkbox"
            checked={flipPortrait}
            onChange={(e) => setFlipPortrait(e.target.checked)}
          />
          Flip Portrait
        </label>
        <button
          type="button"
          disabled={pairs.length === 0}
          onClick={() =>
            setPairs((prev) =>
              prev.map((p) => ({
                ...p,
                mhX: Math.min(1, Math.max(0, 1.0 - p.mhX)),
                ptX: Math.min(1, Math.max(0, 2.0 * portraitCenterX - p.ptX)),
              })),
            )
          }
          title="Flip all markers horizontally (L ↔ R) across the symmetry axes"
        >
          Flip Markers (L ↔ R)
        </button>
        <label style={{ display: "inline-flex", alignItems: "center", gap: 4, margin: 0 }}>
          Feather
          <input
            type="range"
            min={0.05}
            max={0.9}
            step={0.05}
            value={feather}
            onChange={(e) => setFeather(Number(e.target.value))}
            style={{ width: 64 }}
          />
        </label>
        {zoom > 1.01 && (
          <button
            type="button"
            onClick={() => {
              setZoom(1);
              setMhPan({ x: 0, y: 0 });
              setPtPan({ x: 0, y: 0 });
            }}
            title="Reset zoom & pan to 1× (Scroll to zoom, Middle/Alt+drag either pane to pan it individually)"
          >
            {zoom.toFixed(1)}× Reset
          </button>
        )}
      </div>

      {/* Interactive Dual-Pane Line-Dragging Stage */}
      <div style={{ padding: "10px 14px" }}>
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            marginBottom: 4,
            color: "#9aa5b8",
            fontSize: 11,
          }}
        >
          <span>1. MetaHuman Head UV ({mhRefLabel}) — drag from here</span>
          <span>2. Portrait ({portraitLabel}) — drop here</span>
        </div>

        <svg
          ref={svgRef}
          viewBox={`0 0 ${STAGE_W} ${STAGE_H}`}
          preserveAspectRatio="xMidYMid meet"
          onPointerDown={onStagePointerDown}
          onPointerMove={onStagePointerMove}
          onPointerUp={onStagePointerUp}
          style={{
            display: "block",
            width: "100%",
            height: "auto",
            aspectRatio: `${STAGE_W} / ${STAGE_H}`,
            background: "#12151b",
            border: "1px solid #343b48",
            borderRadius: 4,
            cursor: draftLine ? "crosshair" : "default",
          }}
        >
          <defs>
            <clipPath id="warp-mh-clip">
              <rect x={0} y={0} width={PANE_SIZE} height={PANE_SIZE} />
            </clipPath>
            <clipPath id="warp-pt-clip">
              <rect x={rightOffset} y={0} width={PANE_SIZE} height={PANE_SIZE} />
            </clipPath>
          </defs>

          {/* Left Pane: MetaHuman Head UV */}
          <rect x={0} y={0} width={PANE_SIZE} height={PANE_SIZE} fill="#181c24" />
          <g clipPath="url(#warp-mh-clip)">
            {mhRefUrl ? (
              <image
                href={mhRefUrl}
                x={(mhBox.ox - mhPan.x * PANE_SIZE) * zoom}
                y={(mhBox.oy - mhPan.y * PANE_SIZE) * zoom}
                width={mhBox.w * zoom}
                height={mhBox.h * zoom}
                preserveAspectRatio="none"
              />
            ) : (
              <text
                x={PANE_SIZE / 2}
                y={PANE_SIZE / 2}
                textAnchor="middle"
                fill="#6c788e"
                fontSize={12}
              >
                Load MetaHuman Head UV (or link Head DNA)
              </text>
            )}
            {/* MetaHuman UV center symmetry line */}
            {mirrorPairs && (
              <line
                x1={uvToLeftStage(0.5, 0).x}
                y1={0}
                x2={uvToLeftStage(0.5, 1).x}
                y2={PANE_SIZE}
                stroke="rgba(120,210,255,0.45)"
                strokeDasharray="4 4"
                strokeWidth={1}
              />
            )}
          </g>

          {/* Right Pane: Imported Portrait */}
          <rect x={rightOffset} y={0} width={PANE_SIZE} height={PANE_SIZE} fill="#181c24" />
          <g clipPath="url(#warp-pt-clip)">
            {portraitUrl ? (
              <g
                transform={
                  flipPortrait
                    ? (() => {
                        const x0 = rightOffset + (ptBox.ox - ptPan.x * PANE_SIZE) * zoom;
                        const w0 = ptBox.w * zoom;
                        return `translate(${2 * x0 + w0}, 0) scale(-1, 1)`;
                      })()
                    : undefined
                }
              >
                <image
                  href={portraitUrl}
                  x={rightOffset + (ptBox.ox - ptPan.x * PANE_SIZE) * zoom}
                  y={(ptBox.oy - ptPan.y * PANE_SIZE) * zoom}
                  width={ptBox.w * zoom}
                  height={ptBox.h * zoom}
                  preserveAspectRatio="none"
                />
              </g>
            ) : (
              <text
                x={rightOffset + PANE_SIZE / 2}
                y={PANE_SIZE / 2}
                textAnchor="middle"
                fill="#6c788e"
                fontSize={12}
              >
                Click “Import Portrait…”
              </text>
            )}

            {/* Draggable Portrait symmetry axis */}
            {mirrorPairs && (
              <line
                x1={uvToRightStage(portraitCenterX, 0).x}
                y1={0}
                x2={uvToRightStage(portraitCenterX, 1).x}
                y2={PANE_SIZE}
                stroke="rgba(120,210,255,0.75)"
                strokeDasharray="4 4"
                strokeWidth={2}
                style={{ cursor: "ew-resize" }}
                onPointerDown={(e) => {
                  e.stopPropagation();
                  svgRef.current?.setPointerCapture(e.pointerId);
                  setDraggingAxis(true);
                }}
              />
            )}
          </g>

          {/* Mirrored Correspondence Lines (dashed) */}
          {effectivePairs
            .filter((p) => p.mirrored)
            .map((p) => {
              const p1 = uvToLeftStage(p.mh.x, p.mh.y);
              const p2 = uvToRightStage(p.pt.x, p.pt.y);
              return (
                <g key={p.id} opacity={0.65} pointerEvents="none">
                  <line
                    x1={p1.x}
                    y1={p1.y}
                    x2={p2.x}
                    y2={p2.y}
                    stroke={p.color}
                    strokeWidth={1.2}
                    strokeDasharray="4 3"
                  />
                  <circle cx={p1.x} cy={p1.y} r={3.5} fill={p.color} />
                  <circle cx={p2.x} cy={p2.y} r={3.5} fill={p.color} />
                </g>
              );
            })}

          {/* User Correspondence Lines & Draggable Endpoints */}
          {pairs.map((p, idx) => {
            const color = PAIR_COLORS[idx % PAIR_COLORS.length];
            const p1 = uvToLeftStage(p.mhX, p.mhY);
            const p2 = uvToRightStage(p.ptX, p.ptY);
            return (
              <g key={p.id}>
                <line
                  x1={p1.x}
                  y1={p1.y}
                  x2={p2.x}
                  y2={p2.y}
                  stroke={color}
                  strokeWidth={1.8}
                  pointerEvents="none"
                />
                <circle
                  cx={p1.x}
                  cy={p1.y}
                  r={5}
                  fill={color}
                  stroke="#111"
                  strokeWidth={1.5}
                  style={{ cursor: "move" }}
                  onPointerDown={(e) => {
                    if (e.button === 2) return;
                    e.stopPropagation();
                    svgRef.current?.setPointerCapture(e.pointerId);
                    setDragHandle({ id: p.id, side: "mh" });
                  }}
                  onContextMenu={(e) => {
                    e.preventDefault();
                    e.stopPropagation();
                    setPairs((prev) => prev.filter((item) => item.id !== p.id));
                  }}
                >
                  <title>#{idx + 1} — Drag to move, right-click to delete</title>
                </circle>
                <circle
                  cx={p2.x}
                  cy={p2.y}
                  r={5}
                  fill={color}
                  stroke="#111"
                  strokeWidth={1.5}
                  style={{ cursor: "move" }}
                  onPointerDown={(e) => {
                    if (e.button === 2) return;
                    e.stopPropagation();
                    svgRef.current?.setPointerCapture(e.pointerId);
                    setDragHandle({ id: p.id, side: "pt" });
                  }}
                  onContextMenu={(e) => {
                    e.preventDefault();
                    e.stopPropagation();
                    setPairs((prev) => prev.filter((item) => item.id !== p.id));
                  }}
                >
                  <title>#{idx + 1} — Drag to move, right-click to delete</title>
                </circle>
              </g>
            );
          })}

          {/* Active Draft Line */}
          {draftLine && (() => {
            const p1 = uvToLeftStage(draftLine.mhX, draftLine.mhY);
            return (
              <g pointerEvents="none">
                <line
                  x1={p1.x}
                  y1={p1.y}
                  x2={draftLine.curX}
                  y2={draftLine.curY}
                  stroke="#ffffff"
                  strokeWidth={2}
                  strokeDasharray="5 3"
                />
                <circle cx={p1.x} cy={p1.y} r={5} fill="#ffffff" />
              </g>
            );
          })()}
        </svg>

        {/* Optional Live Unwrapped UV Preview */}
        {showPreview && previewUrl && (
          <div style={{ marginTop: 10, textAlign: "center" }}>
            <div style={{ fontSize: 11, color: "#9aa5b8", marginBottom: 4 }}>
              Live Unwrapped MetaHuman UV Preview (512×512)
            </div>
            <img
              src={previewUrl}
              alt="Warped MetaHuman UV Preview"
              style={{
                width: 240,
                height: 240,
                borderRadius: 4,
                border: "1px solid #3a4150",
              }}
            />
          </div>
        )}
      </div>

      {/* Footer Actions */}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 8,
          padding: "8px 12px",
          borderTop: "1px solid #2d3340",
          background: "#222731",
          borderRadius: "0 0 8px 8px",
        }}
      >
        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          <span style={{ color: "#9aa5b8" }}>
            {pairs.length} lines ({effectivePairs.length} total)
          </span>
          <button
            type="button"
            disabled={pairs.length === 0}
            onClick={() => setPairs((prev) => prev.slice(0, -1))}
          >
            Undo
          </button>
          <button
            type="button"
            disabled={pairs.length === 0}
            onClick={() => setPairs([])}
          >
            Clear
          </button>
        </div>

        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          <button
            type="button"
            disabled={!portraitUrl || effectivePairs.length < 3}
            onClick={() => setShowPreview((v) => !v)}
          >
            {showPreview ? "Hide Preview" : "Preview UV"}
          </button>
          <button
            type="button"
            disabled={baking || !portraitUrl || effectivePairs.length < 3}
            onClick={() => void saveAndApply()}
            style={{ background: "#2f6feb", color: "#fff", borderColor: "#3b82f6" }}
          >
            {baking ? "Baking 2K…" : "Save & Apply to MetaHuman…"}
          </button>
        </div>
      </div>

      {/* Resize handle (bottom-right): scales the whole stage so UV and portrait detail are larger */}
      <div
        title="Drag to resize"
        onPointerDown={(e) => {
          e.preventDefault();
          e.stopPropagation();
          e.currentTarget.setPointerCapture(e.pointerId);
          resizeRef.current = { startX: e.clientX, origW: winW };
        }}
        onPointerMove={(e) => {
          if (!resizeRef.current) return;
          setWinW(resizeRef.current.origW + (e.clientX - resizeRef.current.startX));
        }}
        onPointerUp={() => {
          resizeRef.current = null;
        }}
        style={{
          position: "absolute",
          right: 0,
          bottom: 0,
          width: 18,
          height: 18,
          cursor: "nwse-resize",
          background:
            "linear-gradient(135deg, transparent 0%, transparent 50%, #7a88a3 50%, #7a88a3 58%, transparent 58%, transparent 70%, #7a88a3 70%, #7a88a3 78%, transparent 78%)",
          borderBottomRightRadius: 8,
        }}
      />
    </div>
  );
}
