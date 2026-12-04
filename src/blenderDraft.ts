import type { BlenderObjectInfo } from "./fileRegistry.ts";

export type BlenderMaterialMode = "off" | "auto" | "octane" | "cycles";

export const SUBLAYER_GN_INPUT_SENTINEL = "__SUBLAYER_INPUT__";

export interface BlenderImportSettings {
  blenderScene: string | null;
  blenderSelections: string[];
  blenderMaterialMode: BlenderMaterialMode;
  blenderConvertProcedurals: boolean;
  blenderExportSkeletons: boolean;
  blenderGeometryNodeObject: string | null;
  blenderGeometryNodeParams: Record<string, Record<string, unknown>>;
}

export function normalizeBlenderScene(scene?: string | null): string | null {
  if (!scene || !scene.trim()) return null;
  return scene;
}

export function normalizeBlenderGeometryNodeObject(name?: string | null): string | null {
  if (!name || !name.trim()) return null;
  return name;
}

export function normalizeBlenderSelections(selections?: string[] | null): string[] {
  return Array.from(new Set(selections ?? []));
}

export function normalizeGeometryNodeParams(
  params?: Record<string, Record<string, unknown>> | null
): Record<string, Record<string, unknown>> {
  if (!params || typeof params !== "object") return {};
  const out: Record<string, Record<string, unknown>> = {};
  for (const modName of Object.keys(params).sort()) {
    const modMap = params[modName];
    if (!modMap || typeof modMap !== "object") continue;
    const keys = Object.keys(modMap).sort();
    if (keys.length === 0) continue;
    const cleanMod: Record<string, unknown> = {};
    for (const k of keys) {
      cleanMod[k] = modMap[k];
    }
    out[modName] = cleanMod;
  }
  return out;
}

function normalizeMaterialMode(mode?: string | null): BlenderMaterialMode {
  if (mode === "auto" || mode === "octane" || mode === "cycles") return mode;
  return "off";
}

export function extractCommittedBlenderSettings(
  data?: Partial<BlenderImportSettings> | null
): BlenderImportSettings {
  return {
    blenderScene: normalizeBlenderScene(data?.blenderScene),
    blenderSelections: normalizeBlenderSelections(data?.blenderSelections),
    blenderMaterialMode: normalizeMaterialMode(data?.blenderMaterialMode),
    blenderConvertProcedurals: Boolean(data?.blenderConvertProcedurals),
    blenderExportSkeletons: Boolean(data?.blenderExportSkeletons),
    blenderGeometryNodeObject: normalizeBlenderGeometryNodeObject(data?.blenderGeometryNodeObject),
    blenderGeometryNodeParams: normalizeGeometryNodeParams(data?.blenderGeometryNodeParams),
  };
}

export function blenderSettingsSignature(settings: BlenderImportSettings): string {
  return JSON.stringify({
    blenderScene: normalizeBlenderScene(settings.blenderScene),
    blenderSelections: normalizeBlenderSelections(settings.blenderSelections).sort(),
    blenderMaterialMode: normalizeMaterialMode(settings.blenderMaterialMode),
    blenderConvertProcedurals: Boolean(settings.blenderConvertProcedurals),
    blenderExportSkeletons: Boolean(settings.blenderExportSkeletons),
    blenderGeometryNodeObject: normalizeBlenderGeometryNodeObject(settings.blenderGeometryNodeObject),
    blenderGeometryNodeParams: normalizeGeometryNodeParams(settings.blenderGeometryNodeParams),
  });
}

export function hasBlenderDraftChanges(
  draft: BlenderImportSettings,
  committed: BlenderImportSettings
): boolean {
  return blenderSettingsSignature(draft) !== blenderSettingsSignature(committed);
}

export function getDefaultSceneVisibleSelections(objs: BlenderObjectInfo[]): string[] {
  const hasActiveFlag = objs.some((o) => o.activeScene === true);
  const pool = hasActiveFlag ? objs.filter((o) => o.activeScene === true) : objs;
  const visible = pool.filter((o) => o.sceneVisible !== false).map((o) => o.name);
  return visible.length > 0
    ? Array.from(new Set(visible))
    : Array.from(new Set(pool.map((o) => o.name)));
}

export function getPreferredSceneName(objs: BlenderObjectInfo[]): string | null {
  const active = objs.find((o) => o.activeScene === true && o.scene);
  if (active?.scene) return active.scene;
  const first = objs.find((o) => o.scene);
  return first?.scene ?? null;
}

export function getGeometryNodeObjects(
  objs: BlenderObjectInfo[],
  sceneFilter?: string | null
): BlenderObjectInfo[] {
  return objs.filter((o) => {
    if (!o.geometryNodes || o.geometryNodes.length === 0) return false;
    if (sceneFilter) {
      const sName = o.scene || "Scene";
      if (sName !== sceneFilter) return false;
    }
    return true;
  });
}

export function buildDefaultGeometryNodeParams(
  obj?: BlenderObjectInfo | null,
  existing?: Record<string, Record<string, unknown>> | null
): Record<string, Record<string, unknown>> {
  const next: Record<string, Record<string, unknown>> = {};
  if (!obj?.geometryNodes) return next;
  for (const mod of obj.geometryNodes) {
    const modValues: Record<string, unknown> = {};
    const prevMod = existing?.[mod.name];
    for (const input of mod.inputs ?? []) {
      if (prevMod && Object.prototype.hasOwnProperty.call(prevMod, input.identifier)) {
        modValues[input.identifier] = prevMod[input.identifier];
      } else if (input.value !== undefined) {
        modValues[input.identifier] = input.value;
      } else if (input.defaultValue !== undefined) {
        modValues[input.identifier] = input.defaultValue;
      }
    }
    if (Object.keys(modValues).length > 0) {
      next[mod.name] = modValues;
    }
  }
  return normalizeGeometryNodeParams(next);
}

export function filterBlenderObjects(
  objs: BlenderObjectInfo[],
  sceneFilter: string | null,
  collectionFilter: string | null,
  searchQuery = ""
): BlenderObjectInfo[] {
  const q = searchQuery.trim().toLowerCase();
  return objs
    .filter((o) => {
      const sName = o.scene || "Scene";
      if (sceneFilter && sName !== sceneFilter) return false;
      if (collectionFilter) {
        const cols = o.collections && o.collections.length > 0 ? o.collections : ["Scene Collection"];
        if (!cols.includes(collectionFilter)) return false;
      }
      if (q) {
        const nameMatch = o.name.toLowerCase().includes(q);
        const typeMatch = (o.type || "").toLowerCase().includes(q);
        if (!nameMatch && !typeMatch) return false;
      }
      return true;
    })
    .sort((a, b) => {
      const aVis = a.sceneVisible !== false;
      const bVis = b.sceneVisible !== false;
      if (aVis !== bVis) return aVis ? -1 : 1;
      return a.name.localeCompare(b.name);
    });
}

export function toggleBlenderObjectSelection(
  selections: string[],
  objectName: string
): string[] {
  const next = new Set(selections);
  if (next.has(objectName)) next.delete(objectName);
  else next.add(objectName);
  return Array.from(next);
}

export function reconcileBlenderDraftAfterRescan(
  draft: BlenderImportSettings,
  discovered: BlenderObjectInfo[],
  resetToSceneVisible = false
): { nextDraft: BlenderImportSettings; missingScene: boolean; missingGeometryNodeObject: boolean } {
  const chosenScene = normalizeBlenderScene(draft.blenderScene);
  const missingScene = Boolean(
    chosenScene && !discovered.some((o) => (o.scene || "Scene") === chosenScene)
  );
  const preferredScene = chosenScene || getPreferredSceneName(discovered);
  const sceneObjects = discovered.filter(
    (o) => !preferredScene || (o.scene || "Scene") === preferredScene
  );
  const existingSet = new Set(normalizeBlenderSelections(draft.blenderSelections));
  const validExisting = sceneObjects
    .filter((o) => existingSet.has(o.name))
    .map((o) => o.name);

  let nextSelections: string[];
  if (missingScene) {
    nextSelections = normalizeBlenderSelections(draft.blenderSelections);
  } else if (!resetToSceneVisible && validExisting.length > 0) {
    nextSelections = Array.from(new Set(validExisting));
  } else {
    nextSelections = getDefaultSceneVisibleSelections(sceneObjects);
  }

  const gnName = normalizeBlenderGeometryNodeObject(draft.blenderGeometryNodeObject);
  let missingGeometryNodeObject = false;
  let nextGnParams = normalizeGeometryNodeParams(draft.blenderGeometryNodeParams);
  if (gnName) {
    const matchingGn =
      sceneObjects.find((o) => o.name === gnName && (o.geometryNodes?.length ?? 0) > 0) ||
      discovered.find((o) => o.name === gnName && (o.geometryNodes?.length ?? 0) > 0);
    if (!matchingGn) {
      missingGeometryNodeObject = true;
    } else {
      nextGnParams = buildDefaultGeometryNodeParams(matchingGn, nextGnParams);
    }
  }

  return {
    nextDraft: {
      ...draft,
      blenderScene: preferredScene,
      blenderSelections: nextSelections,
      blenderGeometryNodeObject: gnName,
      blenderGeometryNodeParams: nextGnParams,
    },
    missingScene,
    missingGeometryNodeObject,
  };
}
