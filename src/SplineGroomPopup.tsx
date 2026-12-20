import { useEffect, useState } from "react";
import {
  createHairLockEntry,
  defaultEyelashSettings,
  defaultHairSettings,
  type EyelashSettings,
  type HairLockEntry,
  type HairSettings,
} from "./fileRegistry";
import { EyebrowInspector } from "./EyebrowInspector";
import type { HairSplineTool } from "./HairInspector";
import { NumberInput } from "./NumberInput";
import { useFloatingWindow } from "./useFloatingWindow";

export type SplineGroomTab = "eyebrow" | "eyelash" | "draw_lock";

export function SplineGroomPopup({
  initialTab,
  value,
  activeSplineTool,
  onSetActiveSplineTool,
  onChange,
  onClose,
}: {
  initialTab: SplineGroomTab;
  value?: HairSettings;
  activeSplineTool: HairSplineTool;
  onSetActiveSplineTool: (tool: HairSplineTool) => void;
  onChange: (next: HairSettings) => void;
  onClose: () => void;
}) {
  const settings: HairSettings = { ...defaultHairSettings, ...(value || {}) };
  const [tab, setTab] = useState<SplineGroomTab>(initialTab);
  const [selectedLockId, setSelectedLockId] = useState<string>(() => settings.hairLocks?.[0]?.id || "");
  const { windowRef, style, headerDrag } = useFloatingWindow(() => ({
    x: Math.max(24, window.innerWidth - 390),
    y: 72,
  }));

  useEffect(() => {
    setTab(initialTab);
  }, [initialTab]);

  // Activate the right viewport spline tool whenever tab changes
  useEffect(() => {
    if (tab === "eyebrow") {
      onSetActiveSplineTool("eyebrow");
    } else if (tab === "eyelash") {
      if (activeSplineTool !== "eyelash_upper" && activeSplineTool !== "eyelash_lower") {
        onSetActiveSplineTool("eyelash_upper");
      }
    } else if (tab === "draw_lock") {
      const locks = settings.hairLocks || [];
      if (locks.length === 0) {
        setSelectedLockId("");
        onSetActiveSplineTool(null);
      } else {
        const target = locks.find((l) => l.id === selectedLockId) || locks[0];
        setSelectedLockId(target.id);
        onSetActiveSplineTool(`hair_lock:${target.id}`);
      }
    }
  }, [tab]);

  const update = (patch: Partial<HairSettings>) => onChange({ ...(value || {}), ...patch } as HairSettings);

  return (
    <section
      ref={windowRef}
      style={{
        position: "fixed",
        ...style,
        width: 348,
        maxHeight: "calc(100vh - 100px)",
        display: "flex",
        flexDirection: "column",
        background: "rgba(18, 24, 30, 0.96)",
        border: "1px solid rgba(255, 255, 255, 0.14)",
        borderRadius: 10,
        boxShadow: "0 14px 40px rgba(0, 0, 0, 0.55)",
        zIndex: 60,
        overflow: "hidden",
        color: "#e6edf3",
      }}
    >
      {/* Draggable Title Bar */}
      <header
        {...headerDrag}
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          padding: "8px 12px",
          background: "rgba(255, 255, 255, 0.04)",
          borderBottom: "1px solid rgba(255, 255, 255, 0.1)",
          cursor: "grab",
          userSelect: "none",
        }}
      >
        <strong style={{ fontSize: 13 }}>Spline Groom</strong>
        <button
          type="button"
          className="secondary-btn"
          style={{ padding: "2px 8px", fontSize: 11 }}
          onClick={() => {
            onSetActiveSplineTool(null);
            onClose();
          }}
        >
          Close
        </button>
      </header>

      {/* Mode Tabs */}
      <div style={{ display: "flex", gap: 4, padding: "8px 10px 6px", borderBottom: "1px solid rgba(255, 255, 255, 0.08)" }}>
        <button
          type="button"
          className={tab === "eyebrow" ? "primary-btn" : "secondary-btn"}
          style={{ flex: 1, fontSize: 11 }}
          onClick={() => setTab("eyebrow")}
        >
          Eyebrow{settings.eyebrow?.points?.length ? ` (${settings.eyebrow.points.length})` : ""}
        </button>
        <button
          type="button"
          className={tab === "eyelash" ? "primary-btn" : "secondary-btn"}
          style={{ flex: 1, fontSize: 11 }}
          onClick={() => setTab("eyelash")}
        >
          Eyelash{(settings.eyelash?.upperPoints?.length || 0) + (settings.eyelash?.lowerPoints?.length || 0) > 0 ? ` (${(settings.eyelash?.upperPoints?.length || 0) + (settings.eyelash?.lowerPoints?.length || 0)})` : ""}
        </button>
        <button
          type="button"
          className={tab === "draw_lock" ? "primary-btn" : "secondary-btn"}
          style={{ flex: 1, fontSize: 11 }}
          onClick={() => setTab("draw_lock")}
        >
          Draw Lock{(settings.hairLocks?.length || 0) > 0 ? ` (${settings.hairLocks?.length})` : ""}
        </button>
      </div>

      {/* Scrollable Body */}
      <div style={{ padding: "10px 12px", overflowY: "auto", flex: 1 }}>
        {tab === "eyebrow" && (
          <EyebrowInspector
            value={settings.eyebrow}
            editingSpline={activeSplineTool === "eyebrow"}
            onToggleEditSpline={(next) => onSetActiveSplineTool(next ? "eyebrow" : null)}
            onChange={(eyebrow) => update({ eyebrow })}
            onChangeImmediate={(eyebrow) => update({ eyebrow })}
          />
        )}

        {tab === "eyelash" && (() => {
          const lash: EyelashSettings = { ...defaultEyelashSettings, ...(settings.eyelash || {}) };
          const patchLash = (p: Partial<EyelashSettings>) => update({ eyelash: { ...lash, ...p } });
          return (
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <div style={{ display: "flex", gap: 6 }}>
                <button
                  type="button"
                  className={activeSplineTool === "eyelash_upper" ? "primary-btn" : "secondary-btn"}
                  style={{ flex: 1, fontSize: 11 }}
                  onClick={() => onSetActiveSplineTool(activeSplineTool === "eyelash_upper" ? null : "eyelash_upper")}
                >
                  {activeSplineTool === "eyelash_upper" ? "Editing Upper" : `Edit Upper (${lash.upperPoints.length})`}
                </button>
                <button
                  type="button"
                  className={activeSplineTool === "eyelash_lower" ? "primary-btn" : "secondary-btn"}
                  style={{ flex: 1, fontSize: 11 }}
                  onClick={() => onSetActiveSplineTool(activeSplineTool === "eyelash_lower" ? null : "eyelash_lower")}
                >
                  {activeSplineTool === "eyelash_lower" ? "Editing Lower" : `Edit Lower (${lash.lowerPoints.length})`}
                </button>
              </div>
              <div style={{ display: "flex", gap: 10, fontSize: 12, flexWrap: "wrap" }}>
                <label style={{ display: "flex", alignItems: "center", gap: 4 }}>
                  <input type="checkbox" checked={lash.upperEnabled} onChange={(e) => patchLash({ upperEnabled: e.target.checked })} />
                  Upper
                </label>
                <label style={{ display: "flex", alignItems: "center", gap: 4 }}>
                  <input type="checkbox" checked={lash.lowerEnabled} onChange={(e) => patchLash({ lowerEnabled: e.target.checked })} />
                  Lower
                </label>
                <label style={{ display: "flex", alignItems: "center", gap: 4 }}>
                  <input type="checkbox" checked={lash.mirrorEnabled} onChange={(e) => patchLash({ mirrorEnabled: e.target.checked })} />
                  Mirror
                </label>
                {lash.mirrorEnabled && (
                  <label style={{ display: "flex", alignItems: "center", gap: 4 }}>
                    <input type="checkbox" checked={lash.mirrorBeforeRandom} onChange={(e) => patchLash({ mirrorBeforeRandom: e.target.checked })} />
                    Natural Asymmetry
                  </label>
                )}
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
                <label>
                  <span className="field-label">Upper Count</span>
                  <NumberInput min={10} max={400} step={5} value={lash.upperCount} onChange={(e) => patchLash({ upperCount: Math.max(10, Math.round(Number(e.target.value) || 120)) })} />
                </label>
                <label>
                  <span className="field-label">Lower Count</span>
                  <NumberInput min={10} max={300} step={5} value={lash.lowerCount} onChange={(e) => patchLash({ lowerCount: Math.max(10, Math.round(Number(e.target.value) || 75)) })} />
                </label>
                <label>
                  <span className="field-label">Upper Length</span>
                  <NumberInput min={0.001} max={0.03} step={0.0005} value={lash.upperLength} onChange={(e) => patchLash({ upperLength: Math.max(0.001, Number(e.target.value) || 0.0085) })} />
                </label>
                <label>
                  <span className="field-label">Lower Length</span>
                  <NumberInput min={0.001} max={0.02} step={0.0005} value={lash.lowerLength} onChange={(e) => patchLash({ lowerLength: Math.max(0.001, Number(e.target.value) || 0.0045) })} />
                </label>
                <label>
                  <span className="field-label">Upper Curl</span>
                  <NumberInput min={0} max={1.5} step={0.05} value={lash.upperCurl} onChange={(e) => patchLash({ upperCurl: Math.max(0, Number(e.target.value) || 0) })} />
                </label>
                <label>
                  <span className="field-label">Lower Curl</span>
                  <NumberInput min={0} max={1.5} step={0.05} value={lash.lowerCurl} onChange={(e) => patchLash({ lowerCurl: Math.max(0, Number(e.target.value) || 0) })} />
                </label>
                <label>
                  <span className="field-label">Flare (L ↔ R)</span>
                  <NumberInput min={-2.5} max={3} step={0.1} value={lash.flare ?? 1.0} onChange={(e) => patchLash({ flare: Math.max(-2.5, Math.min(3, Number(e.target.value))) })} />
                </label>
                <label>
                  <span className="field-label">Clump (0-1)</span>
                  <NumberInput min={0} max={1} step={0.05} value={lash.clump} onChange={(e) => patchLash({ clump: Math.max(0, Math.min(1, Number(e.target.value) || 0)) })} />
                </label>
                <label>
                  <span className="field-label">Clump Wisps</span>
                  <NumberInput min={4} max={36} step={1} value={lash.clumpCount ?? 14} onChange={(e) => patchLash({ clumpCount: Math.max(4, Math.min(36, Math.round(Number(e.target.value) || 14))) })} />
                </label>
                <label>
                  <span className="field-label">Length Var (0-1)</span>
                  <NumberInput min={0} max={1} step={0.05} value={lash.lengthVariation ?? 0.55} onChange={(e) => { const v = Number(e.target.value); patchLash({ lengthVariation: Math.max(0, Math.min(1, Number.isFinite(v) ? v : 0.55)) }); }} />
                </label>
                <label>
                  <span className="field-label">Crisscross (0-1)</span>
                  <NumberInput min={0} max={1} step={0.05} value={lash.tiltNoise ?? 0.22} onChange={(e) => { const v = Number(e.target.value); patchLash({ tiltNoise: Math.max(0, Math.min(1, Number.isFinite(v) ? v : 0.22)) }); }} />
                </label>
                <label>
                  <span className="field-label">Peak Pos</span>
                  <NumberInput min={0.2} max={0.85} step={0.02} value={lash.lengthPeak ?? 0.66} onChange={(e) => patchLash({ lengthPeak: Math.max(0.2, Math.min(0.85, Number(e.target.value) || 0.66)) })} />
                </label>
                <label>
                  <span className="field-label">Children / Guide</span>
                  <NumberInput min={1} max={5} step={1} value={lash.childrenCount} onChange={(e) => patchLash({ childrenCount: Math.max(1, Math.min(5, Math.round(Number(e.target.value) || 2))) })} />
                </label>
                <label>
                  <span className="field-label">Hair Width Scale</span>
                  <NumberInput min={0.1} max={5} step={0.1} value={lash.widthScale ?? 1} onChange={(e) => patchLash({ widthScale: Math.max(0.1, Math.min(5, Number(e.target.value) || 1)) })} />
                </label>
              </div>
              <div style={{ display: "flex", gap: 6, justifyContent: "flex-end" }}>
                <button type="button" className="secondary-btn" disabled={lash.upperPoints.length === 0} onClick={() => patchLash({ upperPoints: [] })}>
                  Clear Upper
                </button>
                <button type="button" className="secondary-btn" disabled={lash.lowerPoints.length === 0} onClick={() => patchLash({ lowerPoints: [] })}>
                  Clear Lower
                </button>
              </div>
            </div>
          );
        })()}

        {tab === "draw_lock" && (() => {
          const locks: HairLockEntry[] = settings.hairLocks || [];
          const activeLock = locks.find((l) => l.id === selectedLockId) || locks[0] || null;
          const patchLock = (p: Partial<HairLockEntry>) => {
            if (!activeLock) return;
            update({ hairLocks: locks.map((l) => (l.id === activeLock.id ? { ...l, ...p } : l)) });
          };
          return (
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                <select
                  style={{ flex: 1 }}
                  value={activeLock?.id || ""}
                  onChange={(e) => {
                    const id = e.target.value;
                    setSelectedLockId(id);
                    if (id) onSetActiveSplineTool(`hair_lock:${id}`);
                  }}
                >
                  {locks.map((l) => (
                    <option key={l.id} value={l.id}>
                      {l.name} ({l.points.length} pts)
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  className="secondary-btn"
                  onClick={() => {
                    const base = createHairLockEntry(locks.length + 1);
                    const next: HairLockEntry = activeLock
                      ? { ...activeLock, id: base.id, name: base.name, enabled: true, points: [], targetPrim: undefined, seed: locks.length + 1 }
                      : base;
                    update({ hairLocks: [...locks, next] });
                    setSelectedLockId(next.id);
                    onSetActiveSplineTool(`hair_lock:${next.id}`);
                  }}
                >
                  + Lock
                </button>
                {activeLock && (
                  <button
                    type="button"
                    className="secondary-btn"
                    onClick={() => {
                      const remaining = locks.filter((l) => l.id !== activeLock.id);
                      update({ hairLocks: remaining });
                      const nextSel = remaining[0]?.id || "";
                      setSelectedLockId(nextSel);
                      onSetActiveSplineTool(nextSel ? `hair_lock:${nextSel}` : null);
                    }}
                  >
                    Del
                  </button>
                )}
              </div>

              {activeLock && (
                <>
                  <div style={{ display: "flex", gap: 6 }}>
                    <button
                      type="button"
                      className={activeSplineTool === `hair_lock:${activeLock.id}` ? "primary-btn" : "secondary-btn"}
                      style={{ flex: 1, fontSize: 11 }}
                      onClick={() =>
                        onSetActiveSplineTool(
                          activeSplineTool === `hair_lock:${activeLock.id}` ? null : `hair_lock:${activeLock.id}`,
                        )
                      }
                    >
                      {activeSplineTool === `hair_lock:${activeLock.id}` ? "Done Editing Lock" : "Edit Lock Spline"}
                    </button>
                    <button
                      type="button"
                      className="secondary-btn"
                      disabled={activeLock.points.length < 2}
                      onClick={() => patchLock({ points: [...activeLock.points].reverse() })}
                    >
                      Reverse
                    </button>
                    <button
                      type="button"
                      className="secondary-btn"
                      disabled={activeLock.points.length === 0}
                      onClick={() => patchLock({ points: [] })}
                    >
                      Clear
                    </button>
                  </div>
                  <div style={{ display: "flex", gap: 12, fontSize: 12 }}>
                    <label style={{ display: "flex", alignItems: "center", gap: 4 }}>
                      <input type="checkbox" checked={activeLock.enabled} onChange={(e) => patchLock({ enabled: e.target.checked })} />
                      Enabled
                    </label>
                    <label style={{ display: "flex", alignItems: "center", gap: 4 }}>
                      <input type="checkbox" checked={activeLock.mirrorEnabled} onChange={(e) => patchLock({ mirrorEnabled: e.target.checked })} />
                      Mirror
                    </label>
                    <label style={{ display: "flex", alignItems: "center", gap: 4 }}>
                      <input type="checkbox" checked={Boolean(activeLock.braidEnabled)} onChange={(e) => patchLock({ braidEnabled: e.target.checked })} />
                      Braid
                    </label>
                  </div>
                  <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
                    <label>
                      <span className="field-label">Strands</span>
                      <NumberInput min={4} max={1000} step={10} value={activeLock.strandCount} onChange={(e) => patchLock({ strandCount: Math.max(4, Math.round(Number(e.target.value) || 80)) })} />
                    </label>
                    <label>
                      <span className="field-label">Lock Radius</span>
                      <NumberInput min={0.001} max={0.1} step={0.001} value={activeLock.lockRadius} onChange={(e) => patchLock({ lockRadius: Math.max(0.001, Number(e.target.value) || 0.012) })} />
                    </label>
                    <label>
                      <span className="field-label">Root Jitter</span>
                      <NumberInput min={0} max={1.5} step={0.05} value={activeLock.rootJitter ?? 0.35} onChange={(e) => patchLock({ rootJitter: Math.max(0, Math.min(1.5, Number(e.target.value) || 0)) })} />
                    </label>
                    <label>
                      <span className="field-label">Tip Taper</span>
                      <NumberInput min={0.02} max={1.5} step={0.05} value={activeLock.tipTaper} onChange={(e) => patchLock({ tipTaper: Math.max(0.02, Number(e.target.value) || 0.25) })} />
                    </label>
                    <label>
                      <span className="field-label">Clump (0-1)</span>
                      <NumberInput min={0} max={1} step={0.05} value={activeLock.clump} onChange={(e) => patchLock({ clump: Math.max(0, Math.min(1, Number(e.target.value) || 0)) })} />
                    </label>
                    <label>
                      <span className="field-label">Curl Amp</span>
                      <NumberInput min={0} max={0.02} step={0.0005} value={activeLock.curlAmplitude} onChange={(e) => patchLock({ curlAmplitude: Math.max(0, Number(e.target.value) || 0) })} />
                    </label>
                    <label>
                      <span className="field-label">Hair Width Scale</span>
                      <NumberInput min={0.1} max={5} step={0.1} value={activeLock.widthScale ?? 1} onChange={(e) => patchLock({ widthScale: Math.max(0.1, Math.min(5, Number(e.target.value) || 1)) })} />
                    </label>
                    {activeLock.braidEnabled && (
                      <label>
                        <span className="field-label">Braid Twists</span>
                        <NumberInput min={1} max={24} step={0.5} value={activeLock.braidTwists ?? 6} onChange={(e) => patchLock({ braidTwists: Math.max(1, Math.min(24, Number(e.target.value) || 6)) })} />
                      </label>
                    )}
                  </div>
                </>
              )}
            </div>
          );
        })()}
      </div>
    </section>
  );
}
