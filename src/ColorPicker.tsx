import { useEffect, useId, useRef, useState, type PointerEvent } from "react";
import { createPortal } from "react-dom";

type Hsv = { h: number; s: number; v: number };
type EyeDropperConstructor = new () => { open(options: { signal: AbortSignal }): Promise<{ sRGBHex: string }> };
const validHex = /^#[0-9a-f]{6}$/i;
const unit = (value: number) => Math.max(0, Math.min(1, value));

function fromHex(hex: string): Hsv {
  const channels = [1, 3, 5].map(index => parseInt(hex.slice(index, index + 2), 16) / 255);
  const [r, g, b] = channels;
  const v = Math.max(r, g, b);
  const difference = v - Math.min(r, g, b);
  if (!difference) return { h: 0, s: 0, v };
  const sector = v === r ? (g - b) / difference : v === g ? 2 + (b - r) / difference : 4 + (r - g) / difference;
  return { h: ((sector + 6) % 6) * 60, s: difference / v, v };
}

function toHex({ h, s, v }: Hsv) {
  const channels = [5, 3, 1].map(offset => {
    const k = (offset + h / 60) % 6;
    return Math.round(255 * (v - v * s * Math.max(0, Math.min(k, 4 - k, 1))));
  });
  return "#" + channels.map(channel => channel.toString(16).padStart(2, "0")).join("");
}

export function ColorPicker({ value, onChange, disabled, label, title }: {
  value: string;
  onChange: (hex: string) => void;
  disabled?: boolean;
  label: string;
  title?: string;
}) {
  const id = useId();
  const trigger = useRef<HTMLButtonElement>(null);
  const popup = useRef<HTMLDivElement>(null);
  const sampler = useRef<AbortController | null>(null);
  const [position, setPosition] = useState<{ left: number; top: number } | null>(null);
  const [hsv, setHsv] = useState<Hsv>(() => fromHex(value));
  const [hex, setHex] = useState(value);
  const [sampling, setSampling] = useState(false);
  const [sampleError, setSampleError] = useState("");
  const EyeDropper = (window as Window & { EyeDropper?: EyeDropperConstructor }).EyeDropper;

  function update(next: Hsv) {
    setHsv(next);
    setHex(toHex(next));
  }

  function selectHex(next: string) {
    setHex(next);
    if (validHex.test(next)) setHsv(fromHex(next));
  }

  function close(restoreFocus = true) {
    sampler.current?.abort();
    setPosition(null);
    if (restoreFocus) trigger.current?.focus();
  }

  useEffect(() => {
    if (!position) return;
    const pointer = (event: globalThis.PointerEvent) => {
      if (sampler.current) return;
      const target = event.target as Node;
      if (!popup.current?.contains(target) && !trigger.current?.contains(target)) close(false);
    };
    window.addEventListener("pointerdown", pointer, true);
    return () => {
      window.removeEventListener("pointerdown", pointer, true);
      sampler.current?.abort();
    };
  }, [position]);

  function selectPoint(event: PointerEvent<HTMLDivElement>) {
    const rect = event.currentTarget.getBoundingClientRect();
    update({ ...hsv, s: unit((event.clientX - rect.left) / rect.width), v: 1 - unit((event.clientY - rect.top) / rect.height) });
  }

  return <>
    <button ref={trigger} type="button" className="color-picker-swatch" aria-label={`${label}, ${value}`}
      aria-haspopup="dialog" aria-expanded={!!position} aria-controls={position ? id : undefined}
      disabled={disabled} title={title ?? `${label} ${value}`} onClick={() => {
        if (position) { close(); return; }
        const rect = trigger.current!.getBoundingClientRect();
        setHsv(fromHex(value));
        setHex(value);
        setSampleError("");
        setPosition({ left: Math.max(8, Math.min(rect.left, window.innerWidth - 268)),
          top: Math.max(8, Math.min(rect.bottom + 6, window.innerHeight - 365)) });
      }}><span style={{ backgroundColor: value }} /></button>
    {position && createPortal(
      <div ref={popup} className="color-picker-popup" id={id} role="dialog" aria-label={label} style={position}
        onClick={event => event.stopPropagation()} onKeyDown={event => {
          if (event.key === "Escape" && !sampling) { event.stopPropagation(); close(); }
          if (event.key === "Enter" && event.target instanceof HTMLInputElement &&
              event.target.type === "text" && validHex.test(hex) && !disabled) {
            event.preventDefault();
            onChange(hex);
            close();
          }
        }}>
        <div className="color-picker-plane" aria-hidden="true" style={{ backgroundColor: `hsl(${hsv.h} 100% 50%)` }}
          onPointerDown={event => {
            event.currentTarget.setPointerCapture(event.pointerId);
            selectPoint(event);
          }} onPointerMove={event => {
            if (event.currentTarget.hasPointerCapture(event.pointerId)) selectPoint(event);
          }}>
          <i style={{ left: `${hsv.s * 100}%`, top: `${(1 - hsv.v) * 100}%` }} />
        </div>
        <label>Hue <input autoFocus type="range" min={0} max={359} value={Math.floor(hsv.h)}
          onChange={event => update({ ...hsv, h: event.target.valueAsNumber })} /></label>
        <label>Saturation <input type="range" min={0} max={100} value={Math.round(hsv.s * 100)}
          onChange={event => update({ ...hsv, s: event.target.valueAsNumber / 100 })} /></label>
        <label>Brightness <input type="range" min={0} max={100} value={Math.round(hsv.v * 100)}
          onChange={event => update({ ...hsv, v: event.target.valueAsNumber / 100 })} /></label>
        <label>Hex <input type="text" value={hex} maxLength={7} spellCheck={false}
          onChange={event => selectHex(event.target.value)} aria-invalid={!validHex.test(hex)} /></label>
        {sampleError && <small role="status">{sampleError}</small>}
        <div className="color-picker-actions">
          {EyeDropper && <button type="button" disabled={sampling} onClick={async () => {
            const controller = new AbortController();
            sampler.current = controller;
            setSampling(true);
            setSampleError("");
            try {
              const result = await new EyeDropper().open({ signal: controller.signal });
              if (!controller.signal.aborted) selectHex(result.sRGBHex);
            } catch (error) {
              if (!(error instanceof DOMException && error.name === "AbortError")) {
                setSampleError("Screen sampling is unavailable. Use the colour controls or enter a hex value.");
              }
            } finally {
              if (sampler.current === controller) {
                sampler.current = null;
                setSampling(false);
              }
            }
          }}>Pick from screen</button>}
          <button type="button" onClick={() => close()}>Cancel</button>
          <button type="button" className="primary" disabled={disabled || sampling || !validHex.test(hex)}
            onClick={() => { onChange(hex); close(); }}>Apply</button>
        </div>
      </div>, document.body)}
  </>;
}
