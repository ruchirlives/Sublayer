import { useEffect, useMemo, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import {
  registerFiles,
  type BlenderGeometryNodeInput,
  type BlenderGeometryNodeModifier,
  type BlenderObjectInfo,
  type StoredProject,
} from "./fileRegistry";
import {
  SUBLAYER_GN_INPUT_SENTINEL,
  blenderSettingsSignature,
  buildDefaultGeometryNodeParams,
  extractCommittedBlenderSettings,
  filterBlenderObjects,
  getDefaultSceneVisibleSelections,
  getGeometryNodeObjects,
  getPreferredSceneName,
  hasBlenderDraftChanges,
  normalizeBlenderGeometryNodeObject,
  normalizeBlenderScene,
  normalizeBlenderSelections,
  normalizeGeometryNodeParams,
  reconcileBlenderDraftAfterRescan,
  toggleBlenderObjectSelection,
  type BlenderImportSettings,
  type BlenderMaterialMode,
} from "./blenderDraft";
import { NumberInput } from "./NumberInput";

interface BlenderInspectorProps {
  project: StoredProject;
  nodeId: string;
  onProjectChange: (project: StoredProject) => void;
  onRequestReload?: () => void;
  onStatus: (message: string) => void;
}

interface SceneStatRow {
  name: string;
  isActiveScene: boolean;
  totalCols: number;
  visibleCols: number;
  selectedCols: number;
  allNames: string[];
  visibleNames: string[];
  selectedCount: number;
  totalCount: number;
}

interface CollectionStatRow {
  key: string;
  scene: string;
  name: string;
  sceneVisible: boolean;
  totalObjects: number;
  selectedObjects: number;
  vertices: number;
  polygons: number;
  objectNames: string[];
  visibleObjectNames: string[];
}

interface DraftCacheEntry {
  blendPath: string;
  baseSignature: string;
  draft: BlenderImportSettings;
}

const draftCache = new Map<string, DraftCacheEntry>();

function resolveInitialDraft(
  nodeId: string,
  blendPath: string,
  committed: BlenderImportSettings,
  committedSignature: string
): BlenderImportSettings {
  const cached = draftCache.get(nodeId);
  if (
    cached &&
    cached.blendPath === blendPath &&
    cached.baseSignature === committedSignature
  ) {
    return cached.draft;
  }
  return committed;
}

function rgbToHex(rgb: number[]): string {
  const toHex = (v: number) =>
    Math.max(0, Math.min(255, Math.round((Number.isFinite(v) ? v : 0) * 255)))
      .toString(16)
      .padStart(2, "0");
  return `#${toHex(rgb[0] ?? 0)}${toHex(rgb[1] ?? 0)}${toHex(rgb[2] ?? 0)}`;
}

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace(/^#/, "");
  if (clean.length !== 6) return [0.8, 0.8, 0.8];
  const r = parseInt(clean.slice(0, 2), 16) / 255;
  const g = parseInt(clean.slice(2, 4), 16) / 255;
  const b = parseInt(clean.slice(4, 6), 16) / 255;
  return [
    Number.isFinite(r) ? r : 0.8,
    Number.isFinite(g) ? g : 0.8,
    Number.isFinite(b) ? b : 0.8,
  ];
}

export function BlenderInspector({
  project,
  nodeId,
  onProjectChange,
  onRequestReload,
  onStatus,
}: BlenderInspectorProps) {
  const node = project.nodes.find((n) => n.id === nodeId);
  const objects: BlenderObjectInfo[] = node?.data.blenderObjects || [];

  const blendDep = project.dependencies.find(
    (d) => d.id === node?.data.nativeProjectDependencyId
  );
  const blendPath = blendDep?.path || "";

  const committed = useMemo(
    () => extractCommittedBlenderSettings(node?.data),
    [
      node?.data.blenderScene,
      node?.data.blenderSelections,
      node?.data.blenderMaterialMode,
      node?.data.blenderConvertProcedurals,
      node?.data.blenderExportSkeletons,
      node?.data.blenderGeometryNodeObject,
      node?.data.blenderGeometryNodeParams,
    ]
  );
  const committedSignature = useMemo(
    () => blenderSettingsSignature(committed),
    [committed]
  );

  const [loading, setLoading] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [customUsdPath, setCustomUsdPath] = useState("");
  const [searchQuery, setSearchQuery] = useState("");
  const [objectSearchQuery, setObjectSearchQuery] = useState("");
  const [draft, setDraft] = useState<BlenderImportSettings>(() =>
    resolveInitialDraft(nodeId, blendPath, committed, committedSignature)
  );
  const [sceneFilter, setSceneFilter] = useState<string | null>(() =>
    draft.blenderScene || getPreferredSceneName(objects)
  );
  const [collectionFilter, setCollectionFilter] = useState<string | null>(null);

  const projectRef = useRef(project);
  projectRef.current = project;
  const onProjectChangeRef = useRef(onProjectChange);
  onProjectChangeRef.current = onProjectChange;
  const nodeIdRef = useRef(nodeId);
  const blendPathRef = useRef(blendPath);
  const committedSigRef = useRef(committedSignature);
  const draftRef = useRef(draft);
  draftRef.current = draft;
  const autoUpgradedNodesRef = useRef(new Set<string>());

  useEffect(() => {
    const nodeChanged = nodeIdRef.current !== nodeId;
    const pathChanged = blendPathRef.current !== blendPath;
    const committedChanged = committedSigRef.current !== committedSignature;
    if (nodeChanged || pathChanged || committedChanged) {
      nodeIdRef.current = nodeId;
      blendPathRef.current = blendPath;
      committedSigRef.current = committedSignature;
      const next = resolveInitialDraft(
        nodeId,
        blendPath,
        committed,
        committedSignature
      );
      draftRef.current = next;
      setDraft(next);
      setSceneFilter(next.blenderScene || getPreferredSceneName(objects));
      if (nodeChanged || pathChanged) {
        setLoading(false);
        setCollectionFilter(null);
        setSearchQuery("");
        setObjectSearchQuery("");
        setCustomUsdPath("");
      }
    }
  }, [nodeId, blendPath, committed, committedSignature, objects]);

  useEffect(() => {
    if (
      blendPath &&
      !loading &&
      objects.length > 0 &&
      objects.every((o) => !o.scene) &&
      !autoUpgradedNodesRef.current.has(nodeId)
    ) {
      autoUpgradedNodesRef.current.add(nodeId);
      void rescanBlend(false);
    }
  }, [nodeId, blendPath, loading, objects]);

  function updateDraft(
    updater: (prev: BlenderImportSettings) => BlenderImportSettings
  ) {
    setDraft((prev) => {
      const rawNext = updater(prev);
      const next: BlenderImportSettings = {
        ...rawNext,
        blenderScene: normalizeBlenderScene(rawNext.blenderScene),
        blenderSelections: normalizeBlenderSelections(rawNext.blenderSelections),
        blenderGeometryNodeObject: normalizeBlenderGeometryNodeObject(
          rawNext.blenderGeometryNodeObject
        ),
        blenderGeometryNodeParams: normalizeGeometryNodeParams(
          rawNext.blenderGeometryNodeParams
        ),
      };
      draftRef.current = next;
      if (blenderSettingsSignature(next) !== committedSigRef.current) {
        draftCache.set(nodeIdRef.current, {
          blendPath: blendPathRef.current,
          baseSignature: committedSigRef.current,
          draft: next,
        });
      } else {
        draftCache.delete(nodeIdRef.current);
      }
      return next;
    });
  }

  const selections = draft.blenderSelections;
  const selectedSet = useMemo(() => new Set(selections), [selections]);
  const dirty = useMemo(
    () => hasBlenderDraftChanges(draft, committed),
    [draft, committed]
  );
  const hasImported = committed.blenderSelections.length > 0;
  const isGnMode = Boolean(draft.blenderGeometryNodeObject);
  const committedIsGnMode = Boolean(committed.blenderGeometryNodeObject);
  const hasIncomingConnection = useMemo(
    () => project.edges.some((e) => e.target === nodeId),
    [project.edges, nodeId]
  );

  const sceneStats: SceneStatRow[] = useMemo(() => {
    const map = new Map<
      string,
      {
        name: string;
        isActiveScene: boolean;
        collections: Set<string>;
        visibleCollections: Set<string>;
        selectedCollections: Set<string>;
        allNamesSet: Set<string>;
        visibleNamesSet: Set<string>;
      }
    >();
    for (const o of objects) {
      const sName = o.scene || "Scene";
      let entry = map.get(sName);
      if (!entry) {
        entry = {
          name: sName,
          isActiveScene: o.activeScene === true,
          collections: new Set(),
          visibleCollections: new Set(),
          selectedCollections: new Set(),
          allNamesSet: new Set(),
          visibleNamesSet: new Set(),
        };
        map.set(sName, entry);
      } else if (o.activeScene === true) {
        entry.isActiveScene = true;
      }
      entry.allNamesSet.add(o.name);
      if (o.sceneVisible !== false) entry.visibleNamesSet.add(o.name);
      const cols = o.collections && o.collections.length > 0 ? o.collections : ["Scene Collection"];
      const isSelected = draft.blenderScene === sName && selectedSet.has(o.name);
      for (const colName of cols) {
        entry.collections.add(colName);
        if (o.sceneVisible !== false) entry.visibleCollections.add(colName);
        if (isSelected) entry.selectedCollections.add(colName);
      }
    }
    return Array.from(map.values()).map((entry) => {
      const allNames = Array.from(entry.allNamesSet);
      const visibleNames = Array.from(entry.visibleNamesSet);
      const selectedCount = allNames.filter(
        (n) => draft.blenderScene === entry.name && selectedSet.has(n)
      ).length;
      return {
        name: entry.name,
        isActiveScene: entry.isActiveScene,
        totalCols: entry.collections.size,
        visibleCols: entry.visibleCollections.size,
        selectedCols: entry.selectedCollections.size,
        allNames,
        visibleNames,
        selectedCount,
        totalCount: allNames.length,
      };
    });
  }, [objects, selectedSet, draft.blenderScene]);

  const effectiveSceneFilter =
    sceneFilter && sceneStats.some((s) => s.name === sceneFilter) ? sceneFilter : null;

  const collectionStats: CollectionStatRow[] = useMemo(() => {
    const map = new Map<
      string,
      {
        key: string;
        scene: string;
        name: string;
        sceneVisible: boolean;
        seenObjects: Set<string>;
        selectedObjects: Set<string>;
        visibleObjectNames: Set<string>;
        vertices: number;
        polygons: number;
      }
    >();
    for (const o of objects) {
      const sName = o.scene || "Scene";
      if (effectiveSceneFilter && sName !== effectiveSceneFilter) continue;
      const cols = o.collections && o.collections.length > 0 ? o.collections : ["Scene Collection"];
      const isSelected = draft.blenderScene === sName && selectedSet.has(o.name);
      const isVisible = o.sceneVisible !== false;
      for (const colName of cols) {
        const key = `${sName}::${colName}`;
        let entry = map.get(key);
        if (!entry) {
          entry = {
            key,
            scene: sName,
            name: colName,
            sceneVisible: isVisible,
            seenObjects: new Set(),
            selectedObjects: new Set(),
            visibleObjectNames: new Set(),
            vertices: 0,
            polygons: 0,
          };
          map.set(key, entry);
        }
        if (isVisible) {
          entry.sceneVisible = true;
          entry.visibleObjectNames.add(o.name);
        }
        if (!entry.seenObjects.has(o.name)) {
          entry.seenObjects.add(o.name);
          entry.vertices += o.vertices || 0;
          entry.polygons += o.polygons || 0;
          if (isSelected) entry.selectedObjects.add(o.name);
        }
      }
    }
    return Array.from(map.values())
      .map((entry) => ({
        key: entry.key,
        scene: entry.scene,
        name: entry.name,
        sceneVisible: entry.sceneVisible,
        totalObjects: entry.seenObjects.size,
        selectedObjects: entry.selectedObjects.size,
        vertices: entry.vertices,
        polygons: entry.polygons,
        objectNames: Array.from(entry.seenObjects),
        visibleObjectNames: Array.from(entry.visibleObjectNames),
      }))
      .sort((a, b) => {
        if (a.sceneVisible !== b.sceneVisible) return a.sceneVisible ? -1 : 1;
        return a.name.localeCompare(b.name);
      });
  }, [objects, effectiveSceneFilter, selectedSet, draft.blenderScene]);

  const effectiveCollectionFilter =
    collectionFilter && collectionStats.some((c) => c.name === collectionFilter)
      ? collectionFilter
      : null;

  const filteredCollections = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return collectionStats;
    return collectionStats.filter(
      (c) => c.name.toLowerCase().includes(q) || c.scene.toLowerCase().includes(q)
    );
  }, [collectionStats, searchQuery]);

  const scopedObjects = useMemo(
    () => filterBlenderObjects(objects, effectiveSceneFilter, effectiveCollectionFilter, ""),
    [objects, effectiveSceneFilter, effectiveCollectionFilter]
  );

  const filteredObjects = useMemo(
    () =>
      filterBlenderObjects(
        objects,
        effectiveSceneFilter,
        effectiveCollectionFilter,
        objectSearchQuery
      ),
    [objects, effectiveSceneFilter, effectiveCollectionFilter, objectSearchQuery]
  );

  const allGnObjects = useMemo(() => getGeometryNodeObjects(objects, null), [objects]);

  const activeGnObj = useMemo(() => {
    if (!draft.blenderGeometryNodeObject) return null;
    return (
      objects.find(
        (o) =>
          o.name === draft.blenderGeometryNodeObject &&
          (!draft.blenderScene || (o.scene || "Scene") === draft.blenderScene) &&
          (o.geometryNodes?.length ?? 0) > 0
      ) ||
      objects.find(
        (o) =>
          o.name === draft.blenderGeometryNodeObject &&
          (o.geometryNodes?.length ?? 0) > 0
      ) ||
      null
    );
  }, [objects, draft.blenderGeometryNodeObject, draft.blenderScene]);

  const allObjectNames = useMemo(
    () => Array.from(new Set(objects.map((o) => o.name))).sort(),
    [objects]
  );
  const allCollectionNames = useMemo(() => {
    const set = new Set<string>();
    for (const o of objects) {
      for (const c of o.collections && o.collections.length > 0 ? o.collections : ["Scene Collection"]) {
        set.add(c);
      }
    }
    return Array.from(set).sort();
  }, [objects]);

  if (!node) return null;

  const usdDep = project.dependencies.find(
    (d) => d.id === node.data.publishedDependencyId
  );
  const existingUsdPath = usdDep?.path || "";

  // Propose default USD path next to the .blend file if not yet set
  const defaultUsdPath = blendPath
    ? blendPath.replace(/\.blend$/i, ".usda")
    : "";
  const targetUsdPath = customUsdPath || existingUsdPath || defaultUsdPath;

  const selectedCollectionsCount = collectionStats.filter((c) => c.selectedObjects > 0).length;
  const collectionEditScene =
    draft.blenderScene || effectiveSceneFilter || getPreferredSceneName(objects);
  const editableCollections = filteredCollections.filter((c) => c.scene === collectionEditScene);
  const allFilteredColsSelected =
    editableCollections.length > 0 &&
    editableCollections.every((c) => c.selectedObjects === c.totalObjects && c.totalObjects > 0);
  const someFilteredColsSelected =
    !allFilteredColsSelected && editableCollections.some((c) => c.selectedObjects > 0);

  const objectEditScene =
    draft.blenderScene || effectiveSceneFilter || getPreferredSceneName(objects);
  const editableObjects = filteredObjects.filter(
    (o) => !objectEditScene || (o.scene || "Scene") === objectEditScene
  );
  const selectedFilteredObjectsCount = filteredObjects.filter(
    (o) => draft.blenderScene === (o.scene || "Scene") && selectedSet.has(o.name)
  ).length;
  const allFilteredObjsSelected =
    editableObjects.length > 0 &&
    editableObjects.every(
      (o) => draft.blenderScene === (o.scene || "Scene") && selectedSet.has(o.name)
    );
  const someFilteredObjsSelected =
    !allFilteredObjsSelected &&
    editableObjects.some(
      (o) => draft.blenderScene === (o.scene || "Scene") && selectedSet.has(o.name)
    );

  function handleSelectScene(sceneRow: SceneStatRow) {
    setSceneFilter(sceneRow.name);
    setCollectionFilter(null);
    updateDraft((prev) => {
      const sceneNameSet = new Set(sceneRow.allNames);
      const hasOtherSceneSelections = prev.blenderSelections.some((n) => !sceneNameSet.has(n));
      if (
        prev.blenderScene !== sceneRow.name ||
        sceneRow.selectedCount === 0 ||
        hasOtherSceneSelections
      ) {
        const toSelect =
          sceneRow.visibleNames.length > 0 ? sceneRow.visibleNames : sceneRow.allNames;
        return { ...prev, blenderScene: sceneRow.name, blenderSelections: toSelect };
      }
      return { ...prev, blenderScene: sceneRow.name };
    });
  }

  function handleToggleCollection(colRow: CollectionStatRow) {
    const allChecked =
      colRow.selectedObjects === colRow.totalObjects && colRow.totalObjects > 0;
    updateDraft((prev) => {
      const next = new Set(prev.blenderScene === colRow.scene ? prev.blenderSelections : []);
      if (allChecked) {
        for (const name of colRow.objectNames) next.delete(name);
      } else {
        for (const name of colRow.objectNames) next.add(name);
      }
      return {
        ...prev,
        blenderScene: colRow.scene,
        blenderSelections: Array.from(next),
      };
    });
  }

  function handleMasterCollectionToggle() {
    if (allFilteredColsSelected) {
      handleSelectNone();
    } else {
      handleSelectAll();
    }
  }

  function handleSelectSceneVisible() {
    const activeSceneRow = sceneStats.find((s) => s.isActiveScene);
    const targetScene =
      draft.blenderScene ?? effectiveSceneFilter ?? activeSceneRow?.name ?? null;
    const next = new Set<string>();
    for (const col of collectionStats) {
      if (targetScene && col.scene !== targetScene) continue;
      if (!col.sceneVisible) continue;
      for (const name of col.visibleObjectNames) next.add(name);
    }
    updateDraft((prev) => ({
      ...prev,
      blenderScene: targetScene ?? prev.blenderScene,
      blenderSelections: Array.from(next),
    }));
  }

  function handleSelectAll() {
    updateDraft((prev) => {
      const next = new Set(prev.blenderScene === collectionEditScene ? prev.blenderSelections : []);
      for (const col of editableCollections) {
        for (const name of col.objectNames) next.add(name);
      }
      return {
        ...prev,
        blenderScene: collectionEditScene ?? prev.blenderScene,
        blenderSelections: Array.from(next),
      };
    });
  }

  function handleSelectNone() {
    updateDraft((prev) => {
      const next = new Set(prev.blenderScene === collectionEditScene ? prev.blenderSelections : []);
      for (const col of editableCollections) {
        for (const name of col.objectNames) next.delete(name);
      }
      return {
        ...prev,
        blenderScene: collectionEditScene ?? prev.blenderScene,
        blenderSelections: Array.from(next),
      };
    });
  }

  function handleInvertSelection() {
    const scopedNames = new Set<string>();
    for (const col of editableCollections) {
      for (const name of col.objectNames) scopedNames.add(name);
    }
    updateDraft((prev) => {
      const next = new Set(prev.blenderScene === collectionEditScene ? prev.blenderSelections : []);
      for (const name of scopedNames) {
        if (next.has(name)) next.delete(name);
        else next.add(name);
      }
      return {
        ...prev,
        blenderScene: collectionEditScene ?? prev.blenderScene,
        blenderSelections: Array.from(next),
      };
    });
  }

  function handleToggleObject(obj: BlenderObjectInfo) {
    const objScene = obj.scene || "Scene";
    updateDraft((prev) => {
      const base = prev.blenderScene === objScene ? prev.blenderSelections : [];
      return {
        ...prev,
        blenderScene: objScene,
        blenderSelections: toggleBlenderObjectSelection(base, obj.name),
      };
    });
  }

  function handleSelectObjectsVisible() {
    updateDraft((prev) => {
      const next = new Set(prev.blenderScene === objectEditScene ? prev.blenderSelections : []);
      for (const obj of editableObjects) {
        if (obj.sceneVisible !== false) next.add(obj.name);
        else next.delete(obj.name);
      }
      return {
        ...prev,
        blenderScene: objectEditScene ?? prev.blenderScene,
        blenderSelections: Array.from(next),
      };
    });
  }

  function handleSelectObjectsAll() {
    updateDraft((prev) => {
      const next = new Set(prev.blenderScene === objectEditScene ? prev.blenderSelections : []);
      for (const obj of editableObjects) next.add(obj.name);
      return {
        ...prev,
        blenderScene: objectEditScene ?? prev.blenderScene,
        blenderSelections: Array.from(next),
      };
    });
  }

  function handleSelectObjectsNone() {
    updateDraft((prev) => {
      const next = new Set(prev.blenderScene === objectEditScene ? prev.blenderSelections : []);
      for (const obj of editableObjects) next.delete(obj.name);
      return {
        ...prev,
        blenderScene: objectEditScene ?? prev.blenderScene,
        blenderSelections: Array.from(next),
      };
    });
  }

  function handleInvertObjects() {
    updateDraft((prev) => {
      const next = new Set(prev.blenderScene === objectEditScene ? prev.blenderSelections : []);
      for (const obj of editableObjects) {
        if (next.has(obj.name)) next.delete(obj.name);
        else next.add(obj.name);
      }
      return {
        ...prev,
        blenderScene: objectEditScene ?? prev.blenderScene,
        blenderSelections: Array.from(next),
      };
    });
  }

  function handleMasterObjectsToggle() {
    if (allFilteredObjsSelected) handleSelectObjectsNone();
    else handleSelectObjectsAll();
  }

  function handleSelectGnObject(obj: BlenderObjectInfo) {
    const objScene = obj.scene || "Scene";
    setSceneFilter(objScene);
    updateDraft((prev) => ({
      ...prev,
      blenderScene: objScene,
      blenderGeometryNodeObject: obj.name,
      blenderGeometryNodeParams: buildDefaultGeometryNodeParams(
        obj,
        prev.blenderGeometryNodeObject === obj.name
          ? prev.blenderGeometryNodeParams
          : committed.blenderGeometryNodeObject === obj.name
            ? committed.blenderGeometryNodeParams
            : null
      ),
    }));
  }

  function handleClearGnObject() {
    updateDraft((prev) => ({
      ...prev,
      blenderGeometryNodeObject: null,
      blenderGeometryNodeParams: {},
    }));
  }

  function handleSetGnParam(modName: string, identifier: string, value: unknown) {
    updateDraft((prev) => ({
      ...prev,
      blenderGeometryNodeParams: {
        ...prev.blenderGeometryNodeParams,
        [modName]: {
          ...(prev.blenderGeometryNodeParams[modName] || {}),
          [identifier]: value,
        },
      },
    }));
  }

  function handleResetGnModifier(mod: BlenderGeometryNodeModifier) {
    const defaults: Record<string, unknown> = {};
    for (const input of mod.inputs ?? []) {
      if (input.defaultValue !== undefined) defaults[input.identifier] = input.defaultValue;
      else if (input.value !== undefined) defaults[input.identifier] = input.value;
    }
    updateDraft((prev) => ({
      ...prev,
      blenderGeometryNodeParams: {
        ...prev.blenderGeometryNodeParams,
        [mod.name]: defaults,
      },
    }));
  }

  async function handleBrowseBlend() {
    const targetNodeId = nodeId;
    try {
      const { open } = await import("@tauri-apps/plugin-dialog");
      const selected = await open({
        multiple: false,
        directory: false,
        filters: [{ name: "Blender File", extensions: ["blend"] }],
      });
      if (typeof selected !== "string" || !selected) return;

      if (nodeIdRef.current === targetNodeId) setLoading(true);
      onStatus(`Inspecting Blender file: ${selected}...`);

      const { dependencies, ids } = registerFiles(
        projectRef.current.dependencies,
        [selected],
        "nativeProject"
      );

      // Run inspect via background Blender
      const discovered = await invoke<BlenderObjectInfo[]>(
        "inspect_blender_file",
        { blendPath: selected }
      );

      const defaultSelected = getDefaultSceneVisibleSelections(discovered);
      const preferredScene = normalizeBlenderScene(getPreferredSceneName(discovered));

      const currentNode = projectRef.current.nodes.find((n) => n.id === targetNodeId);
      const currentSettings = extractCommittedBlenderSettings(currentNode?.data);
      const committedAfterBrowse: BlenderImportSettings = {
        ...currentSettings,
        blenderScene: preferredScene,
        blenderSelections: [],
        blenderGeometryNodeObject: null,
        blenderGeometryNodeParams: {},
      };
      const stagedDraft: BlenderImportSettings = {
        ...committedAfterBrowse,
        blenderSelections: defaultSelected,
      };
      const nextBaseSig = blenderSettingsSignature(committedAfterBrowse);
      if (hasBlenderDraftChanges(stagedDraft, committedAfterBrowse)) {
        draftCache.set(targetNodeId, {
          blendPath: selected,
          baseSignature: nextBaseSig,
          draft: stagedDraft,
        });
      } else {
        draftCache.delete(targetNodeId);
      }

      if (nodeIdRef.current === targetNodeId) {
        setSceneFilter(preferredScene);
        setCollectionFilter(null);
        setSearchQuery("");
        setObjectSearchQuery("");
        blendPathRef.current = selected;
        committedSigRef.current = nextBaseSig;
        draftRef.current = stagedDraft;
        setDraft(stagedDraft);
      }

      const updatedProject: StoredProject = {
        ...projectRef.current,
        dependencies,
        nodes: projectRef.current.nodes.map((n) =>
          n.id !== targetNodeId
            ? n
            : {
                ...n,
                data: {
                  ...n.data,
                  nativeProjectDependencyId: ids[0] || null,
                  blenderObjects: discovered,
                  blenderSelections: [],
                  blenderScene: preferredScene,
                  blenderGeometryNodeObject: null,
                  blenderGeometryNodeParams: undefined,
                },
              }
        ),
      };

      onProjectChangeRef.current(updatedProject);
      const sceneCount = new Set(discovered.map((o) => o.scene || "Scene")).size;
      const gnCount = getGeometryNodeObjects(discovered).length;
      const gnSuffix = gnCount > 0 ? ` · ${gnCount} Geometry Nodes object(s)` : "";
      onStatus(
        `Discovered ${discovered.length} object(s) across ${sceneCount} scene(s)${gnSuffix} (${defaultSelected.length} visible pre-selected). Click Import to load.`
      );
    } catch (err) {
      onStatus(`Error inspecting .blend file: ${String(err)}`);
    } finally {
      if (nodeIdRef.current === targetNodeId) setLoading(false);
    }
  }

  async function rescanBlend(resetToSceneVisible = false) {
    const targetNodeId = nodeId;
    const targetBlendPath = blendPath;
    if (!targetBlendPath) return;
    setLoading(true);
    onStatus(`Rescanning ${targetBlendPath}...`);
    try {
      const discovered = await invoke<BlenderObjectInfo[]>(
        "inspect_blender_file",
        { blendPath: targetBlendPath }
      );

      const currentProject = projectRef.current;
      const currentNode = currentProject.nodes.find((n) => n.id === targetNodeId);
      const currentCommitted = extractCommittedBlenderSettings(currentNode?.data);
      const currentCommittedSig = blenderSettingsSignature(currentCommitted);
      const sourceDraft =
        nodeIdRef.current === targetNodeId
          ? draftRef.current
          : resolveInitialDraft(targetNodeId, targetBlendPath, currentCommitted, currentCommittedSig);
      const { nextDraft, missingScene, missingGeometryNodeObject } =
        reconcileBlenderDraftAfterRescan(
          sourceDraft,
          discovered,
          resetToSceneVisible
        );

      const nextCommittedScene =
        !currentCommitted.blenderScene && nextDraft.blenderScene
          ? nextDraft.blenderScene
          : currentCommitted.blenderScene;
      const nextCommitted: BlenderImportSettings = {
        ...currentCommitted,
        blenderScene: nextCommittedScene,
      };
      const nextBaseSig = blenderSettingsSignature(nextCommitted);

      if (hasBlenderDraftChanges(nextDraft, nextCommitted)) {
        draftCache.set(targetNodeId, {
          blendPath: targetBlendPath,
          baseSignature: nextBaseSig,
          draft: nextDraft,
        });
      } else {
        draftCache.delete(targetNodeId);
      }

      if (nodeIdRef.current === targetNodeId) {
        committedSigRef.current = nextBaseSig;
        draftRef.current = nextDraft;
        setDraft(nextDraft);
        if (resetToSceneVisible || !effectiveSceneFilter) {
          setSceneFilter(nextDraft.blenderScene);
        }
      }

      const updatedProject: StoredProject = {
        ...currentProject,
        nodes: currentProject.nodes.map((n) =>
          n.id !== targetNodeId
            ? n
            : {
                ...n,
                data: {
                  ...n.data,
                  blenderObjects: discovered,
                  ...(nextCommittedScene !== currentNode?.data.blenderScene
                    ? { blenderScene: nextCommittedScene }
                    : {}),
                },
              }
        ),
      };

      onProjectChangeRef.current(updatedProject);
      if (missingGeometryNodeObject) {
        onStatus(
          `Geometry Nodes object "${nextDraft.blenderGeometryNodeObject}" no longer exists. Select another object or return to scene import.`
        );
      } else if (missingScene) {
        onStatus(
          `Scene "${nextDraft.blenderScene}" no longer exists. Select a scene before importing or exporting.`
        );
      } else {
        onStatus(`Found ${discovered.length} object(s) in .blend file.`);
      }
    } catch (err) {
      onStatus(`Rescan failed: ${String(err)}`);
    } finally {
      if (nodeIdRef.current === targetNodeId) setLoading(false);
    }
  }

  function handleRescan() {
    void rescanBlend(false);
  }

  function handleImport() {
    if (!blendPath) {
      onStatus("Please select a .blend file first.");
      return;
    }
    const targetScene = normalizeBlenderScene(draft.blenderScene);
    if (
      targetScene &&
      objects.length > 0 &&
      !objects.some((o) => (o.scene || "Scene") === targetScene)
    ) {
      onStatus(
        `Scene "${targetScene}" no longer exists in .blend. Rescan or select an existing scene.`
      );
      return;
    }
    const targetGnObj = normalizeBlenderGeometryNodeObject(draft.blenderGeometryNodeObject);
    if (targetGnObj && objects.length > 0 && !activeGnObj) {
      onStatus(
        `Geometry Nodes object "${targetGnObj}" was not found in .blend. Rescan or pick another object.`
      );
      return;
    }

    const blendFileName = blendPath.split(/[\\/]/).pop() || blendPath;
    if (dirty) {
      const nextSelections = normalizeBlenderSelections(draft.blenderSelections);
      const nextGnParams = targetGnObj
        ? normalizeGeometryNodeParams(draft.blenderGeometryNodeParams)
        : undefined;
      const updatedProject: StoredProject = {
        ...projectRef.current,
        nodes: projectRef.current.nodes.map((n) =>
          n.id !== nodeId
            ? n
            : {
                ...n,
                data: {
                  ...n.data,
                  blenderScene: targetScene,
                  blenderSelections: nextSelections,
                  blenderMaterialMode: draft.blenderMaterialMode,
                  blenderConvertProcedurals: draft.blenderConvertProcedurals,
                  blenderExportSkeletons: draft.blenderExportSkeletons,
                  blenderGeometryNodeObject: targetGnObj,
                  blenderGeometryNodeParams:
                    nextGnParams && Object.keys(nextGnParams).length > 0
                      ? nextGnParams
                      : undefined,
                },
              }
        ),
      };
      draftCache.delete(nodeId);
      onProjectChangeRef.current(updatedProject);
      if (targetGnObj) {
        onStatus(`Running Geometry Nodes on ${targetGnObj} (${blendFileName})...`);
      } else {
        onStatus(
          nextSelections.length === 0
            ? "Cleared imported Blender selection."
            : `Importing ${nextSelections.length} object(s) from ${blendFileName}...`
        );
      }
      return;
    }

    if (committedIsGnMode) {
      onRequestReload?.();
      onStatus(
        `Re-running Geometry Nodes on ${committed.blenderGeometryNodeObject} (${blendFileName})...`
      );
    } else if (hasImported) {
      onRequestReload?.();
      onStatus(
        `Re-importing ${committed.blenderSelections.length} object(s) from ${blendFileName}...`
      );
    }
  }

  function handleResetDraft() {
    draftCache.delete(nodeId);
    draftRef.current = committed;
    setDraft(committed);
    setSceneFilter(committed.blenderScene || getPreferredSceneName(objects));
    setCollectionFilter(null);
  }

  async function handleBrowseUsdDestination() {
    try {
      const { save } = await import("@tauri-apps/plugin-dialog");
      const selected = await save({
        filters: [{ name: "Universal Scene Description", extensions: ["usda", "usd", "usdc"] }],
        defaultPath: targetUsdPath || defaultUsdPath,
      });
      if (typeof selected === "string" && selected) {
        setCustomUsdPath(selected);
      }
    } catch (err) {
      onStatus(String(err));
    }
  }

  async function handleExportUsd() {
    if (!blendPath) {
      onStatus("Please select a .blend file first.");
      return;
    }
    const finalUsdPath = targetUsdPath || defaultUsdPath;
    if (!finalUsdPath) {
      onStatus("Please choose a destination USD filepath.");
      return;
    }

    const activeSelections = draft.blenderSelections;
    const activeScene = draft.blenderScene ?? undefined;
    const baseProject = projectRef.current;

    setExporting(true);
    onStatus(`Exporting ${activeSelections.length} object(s) to USD via Blender...`);
    try {
      await invoke("export_blender_to_usd", {
        blendPath,
        usdPath: finalUsdPath,
        selectedObjects: activeSelections,
        sceneName: activeScene,
      });

      // Register the exported USD in dependencies
      const { dependencies, ids } = registerFiles(
        baseProject.dependencies,
        [finalUsdPath],
        "usd"
      );

      const updatedProject: StoredProject = {
        ...baseProject,
        dependencies,
        nodes: baseProject.nodes.map((n) =>
          n.id !== nodeId
            ? n
            : {
                ...n,
                data: {
                  ...n.data,
                  publishedDependencyId: ids[0] || null,
                },
              }
        ),
      };

      onProjectChangeRef.current(updatedProject);
      onStatus(
        `Exported ${activeSelections.length} object(s) to ${finalUsdPath.split(/[\\/]/).pop()} successfully!`
      );
    } catch (err) {
      onStatus(`USD export failed: ${String(err)}`);
    } finally {
      setExporting(false);
    }
  }

  const canReload = isGnMode ? committedIsGnMode && !dirty : hasImported && !dirty;
  const importButtonLabel = isGnMode
    ? dirty
      ? committedIsGnMode
        ? "Apply & Run Geometry Nodes"
        : "Run Geometry Nodes"
      : "↻ Re-run Geometry Nodes"
    : !hasImported && draft.blenderSelections.length > 0
      ? `Import Selected (${draft.blenderSelections.length})`
      : dirty && draft.blenderSelections.length === 0
        ? "Clear Import (0)"
        : dirty
          ? `Import Changes (${draft.blenderSelections.length})`
          : hasImported
            ? "↻ Re-import from .blend"
            : "Import Selected (0)";
  const importDisabled =
    loading || (!dirty && !canReload) || (isGnMode && !activeGnObj && dirty);

  const statusColor = dirty
    ? "#f0ad4e"
    : hasImported || committedIsGnMode
      ? "#48c774"
      : "#6e847c";
  const statusBg = dirty
    ? "#272013"
    : hasImported || committedIsGnMode
      ? "#122621"
      : "#121d22";
  const statusBorder = dirty
    ? "#4e3d1d"
    : hasImported || committedIsGnMode
      ? "#1f3f35"
      : "#22343c";
  const statusTitleColor = dirty
    ? "#f6d394"
    : hasImported || committedIsGnMode
      ? "#b9ebd2"
      : "#9db1a9";
  const statusSubtitleColor = dirty
    ? "#bfa574"
    : hasImported || committedIsGnMode
      ? "#749b8a"
      : "#70857d";

  const statusTitle = dirty
    ? isGnMode
      ? "Pending Geometry Nodes Run"
      : "Pending Import Changes"
    : committedIsGnMode
      ? "Geometry Nodes Container Active"
      : hasImported
        ? "In-Memory Stage Active"
        : "Not Yet Imported";

  const statusSubtitle = dirty
    ? isGnMode
      ? `${draft.blenderGeometryNodeObject} · click Run Geometry Nodes to process`
      : `${draft.blenderSelections.length} object(s) staged · click Import to update stage`
    : committedIsGnMode
      ? `${committed.blenderGeometryNodeObject} · ${hasIncomingConnection ? "processing connected input" : "standalone"} (cached)`
      : hasImported
        ? `${committed.blenderSelections.length} object(s) imported (cached in memory & disk)`
        : "Select collections/objects or a Geometry Nodes container above, then click Import";

  function renderGnInputControl(mod: BlenderGeometryNodeModifier, input: BlenderGeometryNodeInput) {
    const modValues = draft.blenderGeometryNodeParams[mod.name] || {};
    const curVal = Object.prototype.hasOwnProperty.call(modValues, input.identifier)
      ? modValues[input.identifier]
      : input.value ?? input.defaultValue;

    if (input.socketType === "BOOLEAN") {
      return (
        <label
          key={input.identifier}
          title={input.description || input.name}
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: "8px",
            fontSize: "11px",
            cursor: "pointer",
            margin: 0,
          }}
        >
          <span style={{ color: "#c0d0c9" }}>{input.name}</span>
          <input
            type="checkbox"
            checked={Boolean(curVal)}
            onChange={(e) => handleSetGnParam(mod.name, input.identifier, e.target.checked)}
            style={{ cursor: "pointer", accentColor: "#9fe2b6" }}
          />
        </label>
      );
    }

    if (input.socketType === "FLOAT" || input.socketType === "INT") {
      const isInt = input.socketType === "INT";
      const numVal =
        typeof curVal === "number" && Number.isFinite(curVal)
          ? curVal
          : typeof input.defaultValue === "number"
            ? input.defaultValue
            : 0;
      const hasFiniteSlider =
        typeof input.min === "number" &&
        typeof input.max === "number" &&
        Number.isFinite(input.min) &&
        Number.isFinite(input.max) &&
        input.max > input.min &&
        input.max - input.min <= 10000;
      return (
        <div
          key={input.identifier}
          title={input.description || input.name}
          style={{ display: "flex", flexDirection: "column", gap: "3px" }}
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "8px" }}>
            <span style={{ fontSize: "11px", color: "#c0d0c9", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
              {input.name}
            </span>
            <NumberInput
              aria-label={`${mod.name} ${input.name}`}
              min={input.min}
              max={input.max}
              step={isInt ? "1" : "0.01"}
              value={numVal}
              onChange={(e) => {
                if (e.target.value.trim() === "") return;
                const parsed = Number(e.target.value);
                if (!Number.isFinite(parsed)) return;
                handleSetGnParam(mod.name, input.identifier, isInt ? Math.round(parsed) : parsed);
              }}
              style={{ width: "80px", fontSize: "11px", padding: "3px 5px" }}
            />
          </div>
          {hasFiniteSlider && (
            <input
              type="range"
              min={input.min}
              max={input.max}
              step={isInt ? 1 : (input.max! - input.min!) / 100}
              value={Math.max(input.min!, Math.min(input.max!, numVal))}
              onChange={(e) => {
                if (e.target.value.trim() === "") return;
                const parsed = Number(e.target.value);
                if (!Number.isFinite(parsed)) return;
                handleSetGnParam(mod.name, input.identifier, isInt ? Math.round(parsed) : parsed);
              }}
              style={{ width: "100%", accentColor: "#9fe2b6", margin: 0 }}
            />
          )}
        </div>
      );
    }

    if (input.socketType === "VECTOR" || input.socketType === "ROTATION") {
      const vec = Array.isArray(curVal) ? curVal.map((v) => Number(v) || 0) : [0, 0, 0];
      const axes = ["X", "Y", "Z"];
      return (
        <div key={input.identifier} title={input.description || input.name}>
          <div style={{ fontSize: "11px", color: "#c0d0c9", marginBottom: "3px" }}>
            {input.name}
            {input.socketType === "ROTATION" && (
              <span style={{ marginLeft: "4px", fontSize: "9px", color: "#7a9187" }}>(rad)</span>
            )}
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: "4px" }}>
            {axes.map((axis, idx) => (
              <div key={axis} style={{ display: "flex", alignItems: "center", gap: "3px" }}>
                <span style={{ fontSize: "9px", color: "#7a9187" }}>{axis}</span>
                <NumberInput
                  aria-label={`${mod.name} ${input.name} ${axis}`}
                  step="0.01"
                  value={vec[idx] ?? 0}
                  onChange={(e) => {
                    if (e.target.value.trim() === "") return;
                    const parsed = Number(e.target.value);
                    if (!Number.isFinite(parsed)) return;
                    const nextVec = [vec[0] ?? 0, vec[1] ?? 0, vec[2] ?? 0];
                    nextVec[idx] = parsed;
                    handleSetGnParam(mod.name, input.identifier, nextVec);
                  }}
                  style={{ width: "100%", fontSize: "11px", padding: "3px 4px" }}
                />
              </div>
            ))}
          </div>
        </div>
      );
    }

    if (input.socketType === "RGBA") {
      const col = Array.isArray(curVal) ? curVal.map((v) => Number(v) || 0) : [0.8, 0.8, 0.8, 1.0];
      const alpha = col[3] ?? 1.0;
      return (
        <div
          key={input.identifier}
          title={input.description || input.name}
          style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "8px" }}
        >
          <span style={{ fontSize: "11px", color: "#c0d0c9" }}>{input.name}</span>
          <div style={{ display: "flex", alignItems: "center", gap: "5px" }}>
            <input
              type="color"
              aria-label={`${mod.name} ${input.name} color`}
              value={rgbToHex(col)}
              onChange={(e) => {
                const [r, g, b] = hexToRgb(e.target.value);
                handleSetGnParam(mod.name, input.identifier, [r, g, b, alpha]);
              }}
              style={{ width: "30px", height: "22px", padding: 0, border: "1px solid #283a42", background: "transparent", cursor: "pointer" }}
            />
            <NumberInput
              aria-label={`${mod.name} ${input.name} alpha`}
              min="0"
              max="1"
              step="0.01"
              value={alpha}
              onChange={(e) => {
                if (e.target.value.trim() === "") return;
                const parsed = Number(e.target.value);
                if (!Number.isFinite(parsed)) return;
                handleSetGnParam(mod.name, input.identifier, [
                  col[0] ?? 0.8,
                  col[1] ?? 0.8,
                  col[2] ?? 0.8,
                  Math.max(0, Math.min(1, parsed)),
                ]);
              }}
              style={{ width: "56px", fontSize: "11px", padding: "3px 4px" }}
            />
          </div>
        </div>
      );
    }

    if (input.socketType === "OBJECT" || input.socketType === "COLLECTION") {
      const options = input.socketType === "OBJECT" ? allObjectNames : allCollectionNames;
      const strVal = typeof curVal === "string" ? curVal : "";
      return (
        <label
          key={input.identifier}
          title={input.description || input.name}
          style={{ display: "flex", flexDirection: "column", gap: "3px", fontSize: "11px", margin: 0 }}
        >
          <span style={{ color: "#c0d0c9" }}>{input.name}</span>
          <select
            aria-label={`${mod.name} ${input.name}`}
            value={strVal}
            onChange={(e) => handleSetGnParam(mod.name, input.identifier, e.target.value)}
            style={{ fontSize: "11px", padding: "3px 5px" }}
          >
            <option value="">(None)</option>
            <option value={SUBLAYER_GN_INPUT_SENTINEL}>⟨Incoming Sublayer Input⟩</option>
            {options.map((opt) => (
              <option key={opt} value={opt}>
                {opt}
              </option>
            ))}
          </select>
        </label>
      );
    }

    // STRING / MATERIAL / fallback
    return (
      <label
        key={input.identifier}
        title={input.description || input.name}
        style={{ display: "flex", flexDirection: "column", gap: "3px", fontSize: "11px", margin: 0 }}
      >
        <span style={{ color: "#c0d0c9" }}>{input.name}</span>
        <input
          type="text"
          aria-label={`${mod.name} ${input.name}`}
          value={typeof curVal === "string" ? curVal : curVal == null ? "" : String(curVal)}
          onChange={(e) => handleSetGnParam(mod.name, input.identifier, e.target.value)}
          style={{
            fontSize: "11px",
            padding: "3px 6px",
            background: "#0c1519",
            color: "#d8e2dc",
            border: "1px solid #1f323a",
            borderRadius: "4px",
          }}
        />
      </label>
    );
  }

  return (
    <div className="node-options blender-inspector inspector-stack">
      <div>
        <strong style={{ fontSize: "12px" }}>Blender Importer</strong>
        <p style={{ margin: "2px 0 6px", fontSize: "11px", color: "#8b9c96" }}>
          Filter scenes, collections, and objects—or pick a Geometry Nodes container—then click Import.
        </p>
      </div>

      {/* 1. Blender File Picker & Options */}
      <div style={{ background: "#162329", border: "1px solid #283a42", borderRadius: "6px", padding: "8px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "4px" }}>
          <span style={{ fontSize: "11px", fontWeight: "bold" }}>Blender File (.blend)</span>
          {blendPath && (
            <button
              onClick={handleRescan}
              disabled={loading}
              style={{ fontSize: "10px", padding: "2px 6px" }}
              title="Rescan scenes, objects, and Geometry Nodes from .blend"
            >
              {loading ? "Scanning…" : "↻ Rescan"}
            </button>
          )}
        </div>
        <div style={{ display: "flex", gap: "6px", alignItems: "center" }}>
          <input
            type="text"
            readOnly
            value={blendPath}
            placeholder="No .blend file selected"
            style={{ flex: 1, fontSize: "11px", padding: "4px 6px", background: "#0e181c", color: "#d8e2dc" }}
          />
          <button
            onClick={handleBrowseBlend}
            disabled={loading}
            style={{ fontSize: "11px", padding: "4px 8px", whiteSpace: "nowrap" }}
          >
            {blendPath ? "Change…" : "Browse…"}
          </button>
        </div>
        {blendPath && (
          <label style={{ margin: "8px 0 0", gap: "4px", fontSize: "11px" }}>
            Material conversion
            <select
              aria-label="Blender material conversion"
              value={draft.blenderMaterialMode}
              onChange={(e) => {
                const mode = e.target.value as BlenderMaterialMode;
                updateDraft((prev) => ({ ...prev, blenderMaterialMode: mode }));
              }}
              style={{ fontSize: "11px", padding: "4px 6px" }}
            >
              <option value="off">Preserve Blender USD export</option>
              <option value="auto">Convert Cycles / Octane → MaterialX (Auto)</option>
              <option value="octane">Convert → MaterialX (Prefer Octane)</option>
              <option value="cycles">Convert → MaterialX (Prefer Cycles)</option>
            </select>
          </label>
        )}
        {blendPath && draft.blenderMaterialMode !== "off" && (
          <label
            style={{
              margin: "6px 0 0",
              display: "flex",
              flexDirection: "row",
              alignItems: "center",
              gap: "6px",
              fontSize: "11px",
              cursor: "pointer",
            }}
          >
            <input
              type="checkbox"
              aria-label="Convert Blender procedurals to MaterialX"
              checked={draft.blenderConvertProcedurals}
              onChange={(e) => {
                const checked = e.target.checked;
                updateDraft((prev) => ({ ...prev, blenderConvertProcedurals: checked }));
              }}
            />
            <span>Convert procedurals (Cycles / Octane → MaterialX)</span>
          </label>
        )}
        {blendPath && (
          <label
            style={{
              margin: "6px 0 0",
              display: "flex",
              alignItems: "center",
              gap: "6px",
              fontSize: "11px",
              cursor: "pointer",
            }}
          >
            <input
              type="checkbox"
              aria-label="Export skeletons (UsdSkel)"
              checked={draft.blenderExportSkeletons}
              onChange={(e) => {
                const checked = e.target.checked;
                updateDraft((prev) => ({ ...prev, blenderExportSkeletons: checked }));
              }}
            />
            <span>Export skeletons (UsdSkel)</span>
          </label>
        )}
        {(blendPath || node?.data.publishedDependencyId) && (
          <div
            style={{
              marginTop: "8px",
              display: "flex",
              alignItems: "center",
              gap: "6px",
              fontSize: "11px",
            }}
          >
            <span style={{ color: "#9eb6ab", whiteSpace: "nowrap" }}>Scale</span>
            <NumberInput
              aria-label="Blender import scale"
              min="0.000001"
              step="0.1"
              value={typeof node?.data.scale === "number" && node.data.scale > 0 ? node.data.scale : 1}
              onChange={(e) => {
                if (e.target.value.trim() === "") return;
                const scale = Number(e.target.value);
                if (!Number.isFinite(scale) || scale <= 0) return;
                onProjectChange({
                  ...project,
                  nodes: project.nodes.map((n) =>
                    n.id !== nodeId ? n : { ...n, data: { ...n.data, scale } }
                  ),
                });
              }}
              style={{ width: "74px", fontSize: "11px", padding: "3px 5px" }}
            />
            {[0.01, 1, 100].map((preset) => {
              const currentScale = typeof node?.data.scale === "number" && node.data.scale > 0 ? node.data.scale : 1;
              const active = Math.abs(currentScale - preset) < 1e-9;
              return (
                <button
                  key={preset}
                  type="button"
                  title={`Set import scale to ${preset}x`}
                  onClick={() => {
                    onProjectChange({
                      ...project,
                      nodes: project.nodes.map((n) =>
                        n.id !== nodeId ? n : { ...n, data: { ...n.data, scale: preset } }
                      ),
                    });
                  }}
                  style={{
                    fontSize: "10px",
                    padding: "2px 5px",
                    ...(active ? { borderColor: "#9fe2b6", color: "#9fe2b6" } : {}),
                  }}
                >
                  {preset}×
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* 2. Separate Geometry Nodes Section */}
      {blendPath && (
        <div style={{ background: "#162329", border: isGnMode ? "1px solid #356654" : "1px solid #283a42", borderRadius: "6px", padding: "8px" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "6px", gap: "6px" }}>
            <span style={{ fontSize: "11px", fontWeight: "bold" }}>
              Geometry Nodes ({allGnObjects.length})
            </span>
            {isGnMode && (
              <button
                type="button"
                onClick={handleClearGnObject}
                style={{ fontSize: "10px", padding: "2px 6px" }}
                title="Exit Geometry Nodes container mode and return to Scene/Collection/Object import"
              >
                Back to Scene Import
              </button>
            )}
          </div>

          {allGnObjects.length === 0 ? (
            <p style={{ margin: "2px 0", fontSize: "11px", color: "#8b9c96" }}>
              No Geometry Nodes objects found in this .blend file.
            </p>
          ) : (
            <div
              style={{
                maxHeight: "120px",
                overflowY: "auto",
                border: "1px solid #1f323a",
                borderRadius: "4px",
                background: "#0c1519",
              }}
            >
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "11px" }}>
                <tbody>
                  {allGnObjects.map((obj) => {
                    const selected = draft.blenderGeometryNodeObject === obj.name;
                    const mods = obj.geometryNodes || [];
                    const hasGeoIn = mods.some((m) => m.hasGeometryInput);
                    const groupNames = mods.map((m) => m.nodeGroup).join(", ");
                    return (
                      <tr
                        key={`${obj.scene || "Scene"}::${obj.name}`}
                        onClick={() => handleSelectGnObject(obj)}
                        style={{
                          cursor: "pointer",
                          borderBottom: "1px solid #132127",
                          background: selected ? "#152a28" : "transparent",
                        }}
                      >
                        <td style={{ width: "24px", padding: "4px 4px 4px 6px", textAlign: "center" }}>
                          <input
                            type="radio"
                            name={`blender-gn-${nodeId}`}
                            aria-label={`Use Geometry Nodes object ${obj.name}`}
                            checked={selected}
                            onChange={() => handleSelectGnObject(obj)}
                            style={{ margin: 0, cursor: "pointer", accentColor: "#9fe2b6" }}
                          />
                        </td>
                        <td style={{ padding: "4px 6px", color: selected ? "#ffffff" : "#d8e2dc", fontWeight: selected ? 600 : 400 }}>
                          <div>
                            {obj.name}
                            {sceneStats.length > 1 && obj.scene && (
                              <span style={{ marginLeft: "5px", fontSize: "9px", color: "#7a9187", fontWeight: 400 }}>
                                {obj.scene}
                              </span>
                            )}
                          </div>
                          {groupNames && (
                            <div style={{ fontSize: "9px", color: "#7a9187" }}>
                              {groupNames}
                            </div>
                          )}
                        </td>
                        <td style={{ padding: "4px 6px", textAlign: "right", whiteSpace: "nowrap" }}>
                          {hasGeoIn && (
                            <span
                              style={{
                                fontSize: "9px",
                                color: "#9fe2b6",
                                background: "#152b22",
                                border: "1px solid #284c3c",
                                borderRadius: "3px",
                                padding: "1px 4px",
                              }}
                              title="Accepts upstream USD geometry"
                            >
                              Geo In
                            </span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {isGnMode && (
            <div style={{ marginTop: "8px", display: "flex", flexDirection: "column", gap: "8px" }}>
              <div
                style={{
                  fontSize: "10px",
                  lineHeight: 1.4,
                  padding: "6px 8px",
                  borderRadius: "4px",
                  background: hasIncomingConnection ? "#132924" : "#122128",
                  border: hasIncomingConnection ? "1px solid #284c3c" : "1px solid #223842",
                  color: hasIncomingConnection ? "#b9ebd2" : "#9eb6ab",
                }}
              >
                {hasIncomingConnection
                  ? `Container Mode · Incoming USD connected — will process upstream geometry through ${draft.blenderGeometryNodeObject}.`
                  : `Container Mode · Connect an upstream node to process its geometry through ${draft.blenderGeometryNodeObject}, or run standalone.`}
              </div>

              {activeGnObj ? (
                (activeGnObj.geometryNodes || []).map((mod) => (
                  <div
                    key={mod.name}
                    style={{
                      background: "#0c1519",
                      border: "1px solid #1f323a",
                      borderRadius: "4px",
                      padding: "7px",
                      display: "flex",
                      flexDirection: "column",
                      gap: "6px",
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "6px" }}>
                      <div>
                        <span style={{ fontSize: "11px", fontWeight: 600, color: "#d8e2dc" }}>
                          {mod.name}
                        </span>
                        <span style={{ marginLeft: "6px", fontSize: "10px", color: "#7a9187" }}>
                          {mod.nodeGroup}
                        </span>
                      </div>
                      {(mod.inputs?.length ?? 0) > 0 && (
                        <button
                          type="button"
                          onClick={() => handleResetGnModifier(mod)}
                          style={{ fontSize: "10px", padding: "1px 6px" }}
                          title={`Reset ${mod.name} parameters to .blend defaults`}
                        >
                          Reset
                        </button>
                      )}
                    </div>
                    {(mod.inputs?.length ?? 0) === 0 ? (
                      <div style={{ fontSize: "10px", color: "#7a9187" }}>
                        No exposed input parameters on this modifier.
                      </div>
                    ) : (
                      <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
                        {(mod.inputs || []).map((inp) => renderGnInputControl(mod, inp))}
                      </div>
                    )}
                  </div>
                ))
              ) : (
                <div style={{ fontSize: "11px", color: "#f6d394" }}>
                  Geometry Nodes object "{draft.blenderGeometryNodeObject}" was not found in scanned objects. Rescan or click Back to Scene Import.
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* 3. Cascading Scene → Collection → Object Selection Tables */}
      {blendPath && !isGnMode && (
        <div style={{ background: "#162329", border: "1px solid #283a42", borderRadius: "6px", padding: "8px", display: "flex", flexDirection: "column", gap: "10px" }}>
          {/* 3a. Scenes */}
          {sceneStats.length > 0 && (
            <div>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "4px" }}>
                <span style={{ fontSize: "11px", fontWeight: "bold" }}>
                  Scenes ({sceneStats.length})
                </span>
                {effectiveSceneFilter && sceneStats.length > 1 && (
                  <button
                    onClick={() => {
                      setSceneFilter(null);
                      setCollectionFilter(null);
                    }}
                    style={{ fontSize: "10px", padding: "1px 6px" }}
                    title="Show collections and objects from all scenes"
                  >
                    All scenes
                  </button>
                )}
              </div>
              <div style={{ fontSize: "11px", color: "#b5c8c0", marginBottom: "5px" }}>
                Import scene: <strong>{draft.blenderScene || "Choose a scene"}</strong>
              </div>
              <div
                style={{
                  maxHeight: "110px",
                  overflowY: "auto",
                  border: "1px solid #1f323a",
                  borderRadius: "4px",
                  background: "#0c1519",
                }}
              >
                <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "11px" }}>
                  <thead>
                    <tr style={{ background: "#111f25", color: "#8b9c96", textAlign: "left", borderBottom: "1px solid #1f323a" }}>
                      <th style={{ padding: "4px 6px", width: "20px" }}></th>
                      <th style={{ padding: "4px 6px" }}>Scene</th>
                      <th style={{ padding: "4px 6px", textAlign: "right" }}>Collections</th>
                    </tr>
                  </thead>
                  <tbody>
                    {sceneStats.map((s) => {
                      const isFiltering = effectiveSceneFilter === s.name;
                      return (
                        <tr
                          key={s.name}
                          style={{
                            borderBottom: "1px solid #132127",
                            background: isFiltering ? "#1c333d" : "transparent",
                          }}
                        >
                          <td style={{ padding: "3px 6px", textAlign: "center" }}>
                            <input
                              type="radio"
                              name={`blender-scene-${nodeId}`}
                              aria-label={`Import scene ${s.name}`}
                              checked={draft.blenderScene === s.name}
                              onChange={() => handleSelectScene(s)}
                              title={`Use ${s.name} for import and USD export`}
                              style={{ margin: 0, cursor: "pointer", accentColor: "#9fe2b6" }}
                            />
                          </td>
                          <td
                            onClick={() => handleSelectScene(s)}
                            style={{
                              padding: "3px 6px",
                              cursor: "pointer",
                              color: isFiltering ? "#7cc6fe" : "#d8e2dc",
                              fontWeight: isFiltering ? "bold" : "normal",
                            }}
                            title={`Filter collections and objects in scene ${s.name}`}
                          >
                            {s.name}
                            {s.isActiveScene && (
                              <span
                                style={{
                                  marginLeft: "6px",
                                  fontSize: "9px",
                                  color: "#9fe2b6",
                                  background: "#152b22",
                                  border: "1px solid #284c3c",
                                  borderRadius: "3px",
                                  padding: "0px 4px",
                                }}
                              >
                                file active
                              </span>
                            )}
                          </td>
                          <td style={{ padding: "3px 6px", textAlign: "right", color: "#8b9c96", fontVariantNumeric: "tabular-nums" }}>
                            {s.selectedCols}/{s.totalCols} ({s.visibleCols} visible)
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* 3b. Collections */}
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "6px", gap: "4px", flexWrap: "wrap" }}>
              <span style={{ fontSize: "11px", fontWeight: "bold" }}>
                Collections ({selectedCollectionsCount} / {collectionStats.length} selected)
              </span>
              <div style={{ display: "flex", gap: "4px", flexWrap: "wrap" }}>
                {effectiveCollectionFilter && (
                  <button
                    onClick={() => setCollectionFilter(null)}
                    style={{ fontSize: "10px", padding: "2px 5px", borderColor: "#7cc6fe", color: "#7cc6fe" }}
                    title="Show objects from all collections"
                  >
                    All collections
                  </button>
                )}
                <button
                  onClick={handleSelectSceneVisible}
                  style={{ fontSize: "10px", padding: "2px 5px" }}
                  title="Select only collections visible in the scene"
                >
                  Scene Visible
                </button>
                <button
                  onClick={handleSelectAll}
                  style={{ fontSize: "10px", padding: "2px 5px" }}
                  title="Select all listed collections"
                >
                  All
                </button>
                <button
                  onClick={handleSelectNone}
                  style={{ fontSize: "10px", padding: "2px 5px" }}
                  title="Deselect listed collections"
                >
                  None
                </button>
                <button
                  onClick={handleInvertSelection}
                  style={{ fontSize: "10px", padding: "2px 5px" }}
                  title="Invert listed collection selection"
                >
                  Invert
                </button>
              </div>
            </div>

            {collectionStats.length > 3 && (
              <div style={{ display: "flex", gap: "4px", alignItems: "center", marginBottom: "6px" }}>
                <input
                  type="text"
                  placeholder="Filter collections…"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  style={{
                    flex: 1,
                    fontSize: "11px",
                    padding: "3px 6px",
                    background: "#0c1519",
                    color: "#d8e2dc",
                    border: "1px solid #1f323a",
                    borderRadius: "4px",
                  }}
                />
                {searchQuery && (
                  <button
                    onClick={() => setSearchQuery("")}
                    style={{ fontSize: "10px", padding: "2px 6px" }}
                    title="Clear collection search"
                  >
                    ✕
                  </button>
                )}
              </div>
            )}

            {collectionStats.length === 0 ? (
              <p style={{ margin: "4px 0", fontSize: "11px", color: "#8b9c96" }}>
                {loading ? "Discovering scenes and collections in .blend..." : "No exportable collections found. Click Rescan."}
              </p>
            ) : (
              <div
                style={{
                  maxHeight: "170px",
                  overflowY: "auto",
                  background: "#0c1519",
                  borderRadius: "4px",
                  border: "1px solid #1f323a",
                }}
              >
                <table
                  style={{
                    width: "100%",
                    borderCollapse: "collapse",
                    fontSize: "11px",
                    tableLayout: "fixed",
                  }}
                >
                  <thead
                    style={{
                      position: "sticky",
                      top: 0,
                      background: "#16252b",
                      zIndex: 1,
                      borderBottom: "1px solid #283a42",
                    }}
                  >
                    <tr>
                      <th style={{ width: "26px", padding: "4px 4px 4px 6px", textAlign: "center" }}>
                        <input
                          type="checkbox"
                          ref={(el) => {
                            if (el) el.indeterminate = someFilteredColsSelected && !allFilteredColsSelected;
                          }}
                          checked={allFilteredColsSelected}
                          onChange={handleMasterCollectionToggle}
                          style={{ cursor: "pointer", accentColor: "#9fe2b6" }}
                          title={allFilteredColsSelected ? "Deselect all collections" : "Select all collections"}
                        />
                      </th>
                      <th style={{ padding: "4px 6px", textAlign: "left", color: "#a5b8b0", fontWeight: 600 }}>
                        Collection
                      </th>
                      <th style={{ width: "62px", padding: "4px 4px", textAlign: "left", color: "#a5b8b0", fontWeight: 600 }}>
                        Scene State
                      </th>
                      <th style={{ width: "42px", padding: "4px 4px", textAlign: "right", color: "#a5b8b0", fontWeight: 600 }}>
                        Objs
                      </th>
                      <th style={{ width: "52px", padding: "4px 6px 4px 4px", textAlign: "right", color: "#a5b8b0", fontWeight: 600 }}>
                        Faces
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredCollections.length === 0 ? (
                      <tr>
                        <td colSpan={5} style={{ padding: "12px", textAlign: "center", color: "#6e847c" }}>
                          No collections match "{searchQuery}"
                        </td>
                      </tr>
                    ) : (
                      filteredCollections.map((col) => {
                        const checked = col.selectedObjects === col.totalObjects && col.totalObjects > 0;
                        const partial = col.selectedObjects > 0 && col.selectedObjects < col.totalObjects;
                        const isFiltering = effectiveCollectionFilter === col.name;
                        return (
                          <tr
                            key={col.key}
                            onClick={() =>
                              setCollectionFilter((prev) => (prev === col.name ? null : col.name))
                            }
                            style={{
                              cursor: "pointer",
                              background: isFiltering
                                ? "#1c333d"
                                : col.selectedObjects > 0
                                  ? "#152a28"
                                  : "transparent",
                              borderBottom: "1px solid #142227",
                            }}
                            title={`Click to filter Objects below by ${col.name}`}
                          >
                            <td
                              style={{ padding: "4px 4px 4px 6px", textAlign: "center" }}
                              onClick={(e) => e.stopPropagation()}
                            >
                              <input
                                type="checkbox"
                                ref={(el) => {
                                  if (el) el.indeterminate = partial;
                                }}
                                checked={checked}
                                onChange={() => handleToggleCollection(col)}
                                style={{ cursor: "pointer", accentColor: "#9fe2b6" }}
                                title={`Toggle all objects in ${col.name}`}
                              />
                            </td>
                            <td
                              style={{
                                padding: "4px 6px",
                                color: isFiltering
                                  ? "#7cc6fe"
                                  : col.selectedObjects > 0
                                    ? "#ffffff"
                                    : "#c0d0c9",
                                fontWeight: isFiltering || col.selectedObjects > 0 ? 600 : 400,
                                overflow: "hidden",
                                textOverflow: "ellipsis",
                                whiteSpace: "nowrap",
                              }}
                            >
                              {col.name}
                              {!effectiveSceneFilter && sceneStats.length > 1 && (
                                <span style={{ marginLeft: "5px", fontSize: "9px", color: "#7a9187" }}>
                                  {col.scene}
                                </span>
                              )}
                            </td>
                            <td style={{ padding: "4px 4px" }}>
                              <span
                                style={{
                                  fontSize: "9px",
                                  color: col.sceneVisible ? "#9fe2b6" : "#7a9187",
                                  background: col.sceneVisible ? "#152b22" : "#16252a",
                                  padding: "1px 4px",
                                  borderRadius: "3px",
                                  border: col.sceneVisible ? "1px solid #284c3c" : "1px solid #23373f",
                                  display: "inline-block",
                                }}
                              >
                                {col.sceneVisible ? "Visible" : "Hidden"}
                              </span>
                            </td>
                            <td
                              style={{
                                padding: "4px 4px",
                                textAlign: "right",
                                color: "#7a9187",
                                fontVariantNumeric: "tabular-nums",
                              }}
                            >
                              {col.totalObjects}
                            </td>
                            <td
                              style={{
                                padding: "4px 6px 4px 4px",
                                textAlign: "right",
                                color: "#7a9187",
                                fontVariantNumeric: "tabular-nums",
                              }}
                            >
                              {col.polygons > 0 ? col.polygons.toLocaleString() : "—"}
                            </td>
                          </tr>
                        );
                      })
                    )}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* 3c. Objects in Filtered Collection(s) */}
          {objects.length > 0 && (
            <div>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "6px", gap: "4px", flexWrap: "wrap" }}>
                <div style={{ display: "flex", alignItems: "center", gap: "6px", flexWrap: "wrap" }}>
                  <span style={{ fontSize: "11px", fontWeight: "bold" }}>
                    Objects ({selectedFilteredObjectsCount} / {filteredObjects.length} selected)
                  </span>
                  {effectiveCollectionFilter && (
                    <span
                      style={{
                        fontSize: "10px",
                        color: "#7cc6fe",
                        background: "#132833",
                        border: "1px solid #284d60",
                        borderRadius: "3px",
                        padding: "1px 5px",
                        display: "inline-flex",
                        alignItems: "center",
                        gap: "4px",
                      }}
                    >
                      {effectiveCollectionFilter}
                      <button
                        type="button"
                        onClick={() => setCollectionFilter(null)}
                        style={{
                          padding: 0,
                          border: "none",
                          background: "transparent",
                          color: "#7cc6fe",
                          fontSize: "10px",
                          cursor: "pointer",
                          lineHeight: 1,
                        }}
                        title="Clear collection filter"
                      >
                        ✕
                      </button>
                    </span>
                  )}
                </div>
                <div style={{ display: "flex", gap: "4px" }}>
                  <button
                    onClick={handleSelectObjectsVisible}
                    style={{ fontSize: "10px", padding: "2px 5px" }}
                    title="Select only visible objects in this view"
                  >
                    Visible
                  </button>
                  <button
                    onClick={handleSelectObjectsAll}
                    style={{ fontSize: "10px", padding: "2px 5px" }}
                    title="Select all listed objects"
                  >
                    All
                  </button>
                  <button
                    onClick={handleSelectObjectsNone}
                    style={{ fontSize: "10px", padding: "2px 5px" }}
                    title="Deselect all listed objects"
                  >
                    None
                  </button>
                  <button
                    onClick={handleInvertObjects}
                    style={{ fontSize: "10px", padding: "2px 5px" }}
                    title="Invert listed object selection"
                  >
                    Invert
                  </button>
                </div>
              </div>

              {scopedObjects.length > 5 && (
                <div style={{ display: "flex", gap: "4px", alignItems: "center", marginBottom: "6px" }}>
                  <input
                    type="text"
                    placeholder="Filter objects…"
                    value={objectSearchQuery}
                    onChange={(e) => setObjectSearchQuery(e.target.value)}
                    style={{
                      flex: 1,
                      fontSize: "11px",
                      padding: "3px 6px",
                      background: "#0c1519",
                      color: "#d8e2dc",
                      border: "1px solid #1f323a",
                      borderRadius: "4px",
                    }}
                  />
                  {objectSearchQuery && (
                    <button
                      onClick={() => setObjectSearchQuery("")}
                      style={{ fontSize: "10px", padding: "2px 6px" }}
                      title="Clear object search"
                    >
                      ✕
                    </button>
                  )}
                </div>
              )}

              <div
                style={{
                  maxHeight: "200px",
                  overflowY: "auto",
                  background: "#0c1519",
                  borderRadius: "4px",
                  border: "1px solid #1f323a",
                }}
              >
                <table
                  style={{
                    width: "100%",
                    borderCollapse: "collapse",
                    fontSize: "11px",
                    tableLayout: "fixed",
                  }}
                >
                  <thead
                    style={{
                      position: "sticky",
                      top: 0,
                      background: "#16252b",
                      zIndex: 1,
                      borderBottom: "1px solid #283a42",
                    }}
                  >
                    <tr>
                      <th style={{ width: "26px", padding: "4px 4px 4px 6px", textAlign: "center" }}>
                        <input
                          type="checkbox"
                          ref={(el) => {
                            if (el) el.indeterminate = someFilteredObjsSelected && !allFilteredObjsSelected;
                          }}
                          checked={allFilteredObjsSelected}
                          onChange={handleMasterObjectsToggle}
                          style={{ cursor: "pointer", accentColor: "#9fe2b6" }}
                          title={allFilteredObjsSelected ? "Deselect listed objects" : "Select listed objects"}
                        />
                      </th>
                      <th style={{ padding: "4px 6px", textAlign: "left", color: "#a5b8b0", fontWeight: 600 }}>
                        Object
                      </th>
                      <th style={{ width: "58px", padding: "4px 4px", textAlign: "left", color: "#a5b8b0", fontWeight: 600 }}>
                        Type
                      </th>
                      <th style={{ width: "52px", padding: "4px 4px", textAlign: "left", color: "#a5b8b0", fontWeight: 600 }}>
                        State
                      </th>
                      <th style={{ width: "48px", padding: "4px 6px 4px 4px", textAlign: "right", color: "#a5b8b0", fontWeight: 600 }}>
                        Faces
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredObjects.length === 0 ? (
                      <tr>
                        <td colSpan={5} style={{ padding: "12px", textAlign: "center", color: "#6e847c" }}>
                          {objectSearchQuery
                            ? `No objects match "${objectSearchQuery}"`
                            : "No objects in this filter."}
                        </td>
                      </tr>
                    ) : (
                      filteredObjects.map((obj) => {
                        const objScene = obj.scene || "Scene";
                        const checked = draft.blenderScene === objScene && selectedSet.has(obj.name);
                        const isVisible = obj.sceneVisible !== false;
                        const hasGn = (obj.geometryNodes?.length ?? 0) > 0;
                        return (
                          <tr
                            key={`${objScene}::${obj.name}`}
                            onClick={() => handleToggleObject(obj)}
                            style={{
                              cursor: "pointer",
                              background: checked ? "#152a28" : "transparent",
                              borderBottom: "1px solid #142227",
                            }}
                          >
                            <td
                              style={{ padding: "3px 4px 3px 6px", textAlign: "center" }}
                              onClick={(e) => e.stopPropagation()}
                            >
                              <input
                                type="checkbox"
                                checked={checked}
                                onChange={() => handleToggleObject(obj)}
                                style={{ cursor: "pointer", accentColor: "#9fe2b6" }}
                              />
                            </td>
                            <td
                              style={{
                                padding: "3px 6px",
                                color: checked ? "#ffffff" : "#c0d0c9",
                                fontWeight: checked ? 600 : 400,
                                overflow: "hidden",
                                textOverflow: "ellipsis",
                                whiteSpace: "nowrap",
                              }}
                              title={obj.name}
                            >
                              {obj.name}
                              {hasGn && (
                                <span
                                  style={{
                                    marginLeft: "5px",
                                    fontSize: "9px",
                                    color: "#9fe2b6",
                                    background: "#152b22",
                                    border: "1px solid #284c3c",
                                    borderRadius: "3px",
                                    padding: "0px 3px",
                                  }}
                                >
                                  GN
                                </span>
                              )}
                            </td>
                            <td
                              style={{
                                padding: "3px 4px",
                                fontSize: "10px",
                                color: "#8b9c96",
                                overflow: "hidden",
                                textOverflow: "ellipsis",
                                whiteSpace: "nowrap",
                              }}
                            >
                              {obj.type || "MESH"}
                            </td>
                            <td style={{ padding: "3px 4px" }}>
                              <span
                                style={{
                                  fontSize: "9px",
                                  color: isVisible ? "#9fe2b6" : "#7a9187",
                                  background: isVisible ? "#152b22" : "#16252a",
                                  padding: "1px 4px",
                                  borderRadius: "3px",
                                  border: isVisible ? "1px solid #284c3c" : "1px solid #23373f",
                                  display: "inline-block",
                                }}
                              >
                                {isVisible ? "Visible" : "Hidden"}
                              </span>
                            </td>
                            <td
                              style={{
                                padding: "3px 6px 3px 4px",
                                textAlign: "right",
                                color: "#7a9187",
                                fontVariantNumeric: "tabular-nums",
                              }}
                            >
                              {obj.polygons && obj.polygons > 0 ? obj.polygons.toLocaleString() : "—"}
                            </td>
                          </tr>
                        );
                      })
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {/* 4. Dedicated Import / Process / Re-import Actions */}
      {blendPath && (
        <div style={{ display: "flex", gap: "6px", alignItems: "center" }}>
          <button
            type="button"
            onClick={handleImport}
            disabled={importDisabled}
            title={
              dirty
                ? isGnMode
                  ? "Apply Geometry Nodes target and parameters and process in Blender"
                  : "Apply staged scene, collection, object, and import options and load into the USD stage"
                : canReload
                  ? "Force a fresh re-import / re-run from the .blend file (bypasses cached stage)"
                  : "Select one or more collections/objects or a Geometry Nodes container above"
            }
            style={{
              flex: 1,
              padding: "6px 10px",
              fontSize: "11px",
              fontWeight: 600,
              borderRadius: "5px",
              cursor: importDisabled ? "not-allowed" : "pointer",
              opacity: importDisabled ? 0.55 : 1,
              ...(dirty
                ? {
                    background: "#1b4332",
                    border: "1px solid #48c774",
                    color: "#d8f8e5",
                  }
                : {
                    background: "#1c323b",
                    border: "1px solid #2e4c57",
                    color: "#d8e2dc",
                  }),
            }}
          >
            {importButtonLabel}
          </button>
          {dirty && (
            <button
              type="button"
              onClick={handleResetDraft}
              disabled={loading}
              title="Discard unapplied selection and option changes"
              style={{
                padding: "6px 10px",
                fontSize: "11px",
                borderRadius: "5px",
                background: "#162329",
                border: "1px solid #283a42",
                color: "#b5c8c0",
                cursor: loading ? "not-allowed" : "pointer",
              }}
            >
              Reset
            </button>
          )}
        </div>
      )}

      {/* In-Memory USD Status */}
      {blendPath && (
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "8px",
            background: statusBg,
            border: `1px solid ${statusBorder}`,
            borderRadius: "6px",
            padding: "7px 10px",
          }}
        >
          <span
            style={{
              width: "8px",
              height: "8px",
              borderRadius: "50%",
              background: statusColor,
              display: "inline-block",
              boxShadow: `0 0 6px ${statusColor}88`,
            }}
          />
          <div style={{ flex: 1 }}>
            <div style={{ fontSize: "11px", fontWeight: "600", color: statusTitleColor }}>
              {statusTitle}
            </div>
            <div style={{ fontSize: "10px", color: statusSubtitleColor }}>
              {statusSubtitle}
            </div>
          </div>
        </div>
      )}

      {/* Optional: Save Standalone USD to disk */}
      {blendPath && !isGnMode && (
        <details
          style={{
            background: "#162329",
            border: "1px solid #283a42",
            borderRadius: "6px",
            padding: "8px",
          }}
        >
          <summary
            style={{
              fontSize: "11px",
              fontWeight: "600",
              cursor: "pointer",
              color: "#8b9c96",
            }}
          >
            Export Standalone USD to Disk (Optional)
          </summary>
          <div style={{ marginTop: "8px" }}>
            <div style={{ display: "flex", gap: "6px", alignItems: "center", marginBottom: "8px" }}>
              <input
                type="text"
                readOnly
                value={targetUsdPath}
                placeholder="Destination USD file"
                style={{ flex: 1, fontSize: "11px", padding: "4px 6px", background: "#0e181c", color: "#d8e2dc" }}
              />
              <button
                onClick={handleBrowseUsdDestination}
                style={{ fontSize: "11px", padding: "4px 8px", whiteSpace: "nowrap" }}
              >
                Browse…
              </button>
            </div>
            <button
              onClick={handleExportUsd}
              disabled={exporting || selections.length === 0}
              style={{
                width: "100%",
                padding: "5px 10px",
                fontSize: "11px",
                fontWeight: "600",
                background: "#1c323b",
                border: "1px solid #2e4c57",
                color: "#d8e2dc",
                cursor: exporting || selections.length === 0 ? "not-allowed" : "pointer",
              }}
            >
              {exporting ? "Exporting USD…" : `Export USD File (${selections.length} selected)`}
            </button>
          </div>
        </details>
      )}
    </div>
  );
}
