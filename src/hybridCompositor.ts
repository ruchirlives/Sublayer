export type HybridWireframePlacement = "all" | "clay" | "transition";

export interface HybridDotWeights {
  beauty: number;
  clay: number;
  wireframe: number;
}

export interface HybridDot {
  id: string;
  worldPos: [number, number, number] | null;
  screenPos: [number, number]; // normalized 0..1
  weights: HybridDotWeights;
}

export interface HybridSettings {
  enabled: boolean;
  wipePos: number; // 0..1
  wipeAngle: number; // degrees 0..360
  feather: number; // 0..0.4
  wireframeOpacity: number; // 0..1
  wireframePlacement: HybridWireframePlacement;
  wireframeCull: boolean;
  wireframeFadeStart: number; // multiplier of camera distance
  wireframeFadeEnd: number; // multiplier of camera distance
  playing: boolean;
  showDots: boolean;
  addDotMode: boolean;
}

export const DEFAULT_HYBRID_SETTINGS: HybridSettings = {
  enabled: false,
  wipePos: 0.5,
  wipeAngle: 0,
  feather: 0.08,
  wireframeOpacity: 0.85,
  wireframePlacement: "all",
  wireframeCull: true,
  wireframeFadeStart: 0.85,
  wireframeFadeEnd: 2.4,
  playing: false,
  showDots: true,
  addDotMode: false,
};

export interface HybridPassCache {
  beauty: HTMLImageElement | HTMLCanvasElement | ImageBitmap | null;
  clay: HTMLImageElement | HTMLCanvasElement | ImageBitmap | null;
  wireframe: HTMLImageElement | HTMLCanvasElement | ImageBitmap | null;
}

/**
 * Project a 3D world point using a row-major 4x4 USD/Gf viewProjection matrix
 * into normalized viewport coordinates [u, v] in 0..1 (top-left origin).
 */
export function projectWorldToScreen(
  worldPos: [number, number, number],
  viewProjection: number[] | number[][] | undefined,
): [number, number] | null {
  if (!viewProjection) return null;
  const m = Array.isArray(viewProjection[0])
    ? (viewProjection as number[][]).flat()
    : (viewProjection as number[]);
  if (m.length !== 16) return null;
  const [x, y, z] = worldPos;
  // GfMatrix4d uses row-vector multiplication: v * M
  const cx = x * m[0] + y * m[4] + z * m[8] + m[12];
  const cy = x * m[1] + y * m[5] + z * m[9] + m[13];
  const cw = x * m[3] + y * m[7] + z * m[11] + m[15];
  if (Math.abs(cw) < 1e-6 || cw < 0) return null;
  const ndcX = cx / cw;
  const ndcY = cy / cw;
  return [(ndcX + 1) * 0.5, (1 - ndcY) * 0.5];
}

function createMaskGradient(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  wipePos: number,
  angleDeg: number,
  feather: number,
  mode: "clay" | "transition",
): CanvasGradient {
  const rad = (angleDeg * Math.PI) / 180;
  const dx = Math.cos(rad);
  const dy = Math.sin(rad);
  const cx = w * 0.5;
  const cy = h * 0.5;
  const halfSpan = Math.abs(dx * cx) + Math.abs(dy * cy);
  const x0 = cx - dx * halfSpan;
  const y0 = cy - dy * halfSpan;
  const x1 = cx + dx * halfSpan;
  const y1 = cy + dy * halfSpan;
  const grad = ctx.createLinearGradient(x0, y0, x1, y1);
  const p = Math.max(0, Math.min(1, wipePos));
  const f = Math.max(0.001, Math.min(0.45, feather));
  if (mode === "clay") {
    const a = Math.max(0, p - f * 0.5);
    const b = Math.min(1, p + f * 0.5);
    grad.addColorStop(0, "rgba(255,255,255,1)");
    grad.addColorStop(a, "rgba(255,255,255,1)");
    grad.addColorStop(b, "rgba(255,255,255,0)");
    grad.addColorStop(1, "rgba(255,255,255,0)");
  } else {
    const band = Math.max(0.06, f * 1.4);
    const a = Math.max(0, p - band);
    const b = Math.min(1, p + band);
    grad.addColorStop(0, "rgba(255,255,255,0)");
    grad.addColorStop(a, "rgba(255,255,255,0)");
    grad.addColorStop(p, "rgba(255,255,255,1)");
    grad.addColorStop(b, "rgba(255,255,255,0)");
    grad.addColorStop(1, "rgba(255,255,255,0)");
  }
  return grad;
}

function buildDotWeightMasks(
  dots: Array<{ u: number; v: number; weights: HybridDotWeights }>,
  aspect: number,
  feather: number,
): { clayMask: HTMLCanvasElement; wireMask: HTMLCanvasElement } {
  const gw = 128;
  const gh = Math.max(32, Math.round(gw / Math.max(0.25, aspect)));
  const clayCanvas = document.createElement("canvas");
  clayCanvas.width = gw;
  clayCanvas.height = gh;
  const wireCanvas = document.createElement("canvas");
  wireCanvas.width = gw;
  wireCanvas.height = gh;
  const cCtx = clayCanvas.getContext("2d")!;
  const wCtx = wireCanvas.getContext("2d")!;
  const cImg = cCtx.createImageData(gw, gh);
  const wImg = wCtx.createImageData(gw, gh);
  const cData = cImg.data;
  const wData = wImg.data;
  const eps = 1e-4;
  // Blend slider (0..0.4): low = crisp transition (power 6), high = very soft blend (power 1.4)
  const tSoft = Math.max(0, Math.min(1, feather / 0.4));
  const power = 6.0 - tSoft * 4.6;

  for (let y = 0; y < gh; y++) {
    const v = (y + 0.5) / gh;
    for (let x = 0; x < gw; x++) {
      const u = (x + 0.5) / gw;
      let sumW = 0;
      let bAcc = 0;
      let cAcc = 0;
      let wfAcc = 0;
      for (let i = 0; i < dots.length; i++) {
        const d = dots[i];
        const dx = (u - d.u) * aspect;
        const dy = v - d.v;
        const dist = Math.sqrt(dx * dx + dy * dy + eps);
        const inv = 1 / Math.pow(dist, power);
        sumW += inv;
        bAcc += inv * d.weights.beauty;
        cAcc += inv * d.weights.clay;
        wfAcc += inv * d.weights.wireframe;
      }
      const b = bAcc / sumW;
      const c = cAcc / sumW;
      const wf = wfAcc / sumW;
      // Clay blend over beauty: when beauty+clay > 0, clayRatio = c / (b + c)
      const baseSum = b + c;
      const clayAlpha = baseSum > 1e-4 ? Math.max(0, Math.min(1, c / baseSum)) : 0;
      const wireAlpha = Math.max(0, Math.min(1, wf));
      const idx = (y * gw + x) * 4;
      cData[idx] = 255;
      cData[idx + 1] = 255;
      cData[idx + 2] = 255;
      cData[idx + 3] = Math.round(clayAlpha * 255);
      wData[idx] = 255;
      wData[idx + 1] = 255;
      wData[idx + 2] = 255;
      wData[idx + 3] = Math.round(wireAlpha * 255);
    }
  }
  cCtx.putImageData(cImg, 0, 0);
  wCtx.putImageData(wImg, 0, 0);
  return { clayMask: clayCanvas, wireMask: wireCanvas };
}

export function compositeHybridPasses(
  target: HTMLCanvasElement,
  passes: HybridPassCache,
  settings: HybridSettings,
  dots?: HybridDot[],
  viewProjection?: number[] | number[][],
): boolean {
  const base = passes.beauty || passes.clay || passes.wireframe;
  if (!base) return false;
  const w = "naturalWidth" in base ? base.naturalWidth : base.width;
  const h = "naturalHeight" in base ? base.naturalHeight : base.height;
  if (!w || !h) return false;

  if (target.width !== w || target.height !== h) {
    target.width = w;
    target.height = h;
  }
  const ctx = target.getContext("2d");
  if (!ctx) return false;

  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.clearRect(0, 0, w, h);

  // 1. Draw Beauty pass (full frame)
  if (passes.beauty) {
    ctx.drawImage(passes.beauty, 0, 0, w, h);
  }

  // Resolve 2D screen positions for any surface-attached dots
  const activeDots =
    dots && dots.length > 0
      ? dots.map((d) => {
          const projected = d.worldPos ? projectWorldToScreen(d.worldPos, viewProjection) : null;
          const [u, v] = projected || d.screenPos;
          return { u, v, weights: d.weights };
        })
      : [];

  if (activeDots.length > 0) {
    const { clayMask, wireMask } = buildDotWeightMasks(activeDots, w / h, settings.feather);
    if (passes.clay) {
      const off = document.createElement("canvas");
      off.width = w;
      off.height = h;
      const octx = off.getContext("2d");
      if (octx) {
        octx.drawImage(passes.clay, 0, 0, w, h);
        octx.globalCompositeOperation = "destination-in";
        octx.imageSmoothingEnabled = true;
        octx.drawImage(clayMask, 0, 0, w, h);
        ctx.drawImage(off, 0, 0, w, h);
      }
    }
    if (passes.wireframe && settings.wireframeOpacity > 0.001) {
      const off = document.createElement("canvas");
      off.width = w;
      off.height = h;
      const octx = off.getContext("2d");
      if (octx) {
        octx.drawImage(passes.wireframe, 0, 0, w, h);
        octx.globalCompositeOperation = "destination-in";
        octx.imageSmoothingEnabled = true;
        octx.drawImage(wireMask, 0, 0, w, h);
        ctx.save();
        ctx.globalAlpha = Math.max(0, Math.min(1, settings.wireframeOpacity));
        ctx.drawImage(off, 0, 0, w, h);
        ctx.restore();
      }
    }
    return true;
  }

  // Fallback: linear screen-space wipe when no dots are placed
  if (passes.clay) {
    const off = document.createElement("canvas");
    off.width = w;
    off.height = h;
    const octx = off.getContext("2d");
    if (octx) {
      octx.drawImage(passes.clay, 0, 0, w, h);
      octx.globalCompositeOperation = "destination-in";
      octx.fillStyle = createMaskGradient(
        octx,
        w,
        h,
        settings.wipePos,
        settings.wipeAngle,
        settings.feather,
        "clay",
      );
      octx.fillRect(0, 0, w, h);
      ctx.drawImage(off, 0, 0, w, h);
    }
  }

  if (passes.wireframe && settings.wireframeOpacity > 0.001) {
    ctx.save();
    ctx.globalAlpha = Math.max(0, Math.min(1, settings.wireframeOpacity));
    if (settings.wireframePlacement === "all") {
      ctx.drawImage(passes.wireframe, 0, 0, w, h);
    } else {
      const off = document.createElement("canvas");
      off.width = w;
      off.height = h;
      const octx = off.getContext("2d");
      if (octx) {
        octx.drawImage(passes.wireframe, 0, 0, w, h);
        octx.globalCompositeOperation = "destination-in";
        octx.fillStyle = createMaskGradient(
          octx,
          w,
          h,
          settings.wipePos,
          settings.wipeAngle,
          settings.feather,
          settings.wireframePlacement === "clay" ? "clay" : "transition",
        );
        octx.fillRect(0, 0, w, h);
        ctx.drawImage(off, 0, 0, w, h);
      }
    }
    ctx.restore();
  }

  return true;
}
