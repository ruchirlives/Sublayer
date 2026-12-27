import type { StoredProject } from "./fileRegistry.ts";

export type GroupMode = "reparent" | "merge";

export function sanitizeGroupIdentifier(raw: string): string {
  const cleaned = raw.trim().replace(/[^A-Za-z0-9_]/g, "_");
  if (!cleaned) return "Group";
  return /^[A-Za-z_]/.test(cleaned) ? cleaned : `_${cleaned}`;
}

export type RemapNodeSummary = {
  nodeId: string;
  label: string;
  operation: string;
  updatedCount: number;
};

export type RemapSkippedItem = {
  nodeId: string;
  label: string;
  operation: string;
  field: string;
  reason: string;
};

export type DownstreamRemapPlan = {
  fromPrefix: string;
  toPrefix: string;
  reachableNodeCount: number;
  updatedNodes: RemapNodeSummary[];
  totalUpdatedPaths: number;
  skipped: RemapSkippedItem[];
};

const PATTERN_META_RE = /[*?[\]()^$|+\\]/;

function normalizePrefix(raw: string): string {
  const trimmed = raw.trim().replace(/\/+$/, "");
  if (!trimmed) return "/Scene";
  return trimmed.startsWith("/") ? trimmed : `/${trimmed}`;
}

export function defaultGroupRemapPrefixes(
  groupData: { groupName?: string; groupMode?: GroupMode },
  previousGroupName?: string | null,
): { fromPrefix: string; toPrefix: string } {
  const mode: GroupMode = groupData.groupMode === "merge" ? "merge" : "reparent";
  const currentIdent = sanitizeGroupIdentifier(groupData.groupName || "Group");
  const currentPrim = `/Scene/${currentIdent}`;
  if (mode === "merge") {
    const prevIdent = previousGroupName ? sanitizeGroupIdentifier(previousGroupName) : currentIdent;
    return { fromPrefix: `/Scene/${prevIdent}`, toPrefix: "/Scene" };
  }
  if (previousGroupName) {
    const prevIdent = sanitizeGroupIdentifier(previousGroupName);
    if (prevIdent !== currentIdent) {
      return { fromPrefix: `/Scene/${prevIdent}`, toPrefix: currentPrim };
    }
  }
  return { fromPrefix: "/Scene", toPrefix: currentPrim };
}

export function isExactPrimPath(raw: string): boolean {
  const trimmed = raw.trim();
  return trimmed.startsWith("/") && trimmed.length > 1 && !PATTERN_META_RE.test(trimmed);
}

/**
 * Rewrite an exact USD prim path from `fromPrefix` to `toPrefix`.
 * Also upgrades legacy `/Input` wrappers under `fromPrefix` or `toPrefix`.
 */
export function rewriteExactPrimPath(
  rawPath: string,
  rawFromPrefix: string,
  rawToPrefix: string,
): { changed: boolean; next: string; isPattern: boolean } {
  const trimmed = rawPath.trim();
  if (!trimmed || trimmed === "__none__") {
    return { changed: false, next: rawPath, isPattern: false };
  }
  if (!trimmed.startsWith("/")) {
    return { changed: false, next: rawPath, isPattern: PATTERN_META_RE.test(trimmed) };
  }
  if (PATTERN_META_RE.test(trimmed)) {
    return { changed: false, next: rawPath, isPattern: true };
  }
  const fromPrefix = normalizePrefix(rawFromPrefix);
  const toPrefix = normalizePrefix(rawToPrefix);

  // Strip legacy `/Input` directly under the target group prefix (e.g. /Scene/Group/Input/Hero -> /Scene/Group/Hero)
  if (toPrefix !== "/Scene") {
    const legacyTargetInput = `${toPrefix}/Input`;
    if (trimmed === legacyTargetInput) {
      return { changed: true, next: toPrefix, isPattern: false };
    }
    if (trimmed.startsWith(`${legacyTargetInput}/`)) {
      return { changed: true, next: `${toPrefix}${trimmed.slice(legacyTargetInput.length)}`, isPattern: false };
    }
  }

  // Strip legacy `/Input` directly under `fromPrefix` when moving away from an older group
  if (fromPrefix !== "/Scene") {
    const legacyFromInput = `${fromPrefix}/Input`;
    if (trimmed === legacyFromInput) {
      return { changed: toPrefix !== trimmed, next: toPrefix, isPattern: false };
    }
    if (trimmed.startsWith(`${legacyFromInput}/`)) {
      const next = `${toPrefix}${trimmed.slice(legacyFromInput.length)}`;
      return { changed: next !== trimmed, next, isPattern: false };
    }
  }

  if (fromPrefix === toPrefix) {
    return { changed: false, next: rawPath, isPattern: false };
  }

  // Avoid double-prefixing paths that are already under `toPrefix`
  if (
    toPrefix !== "/Scene" &&
    toPrefix.startsWith(`${fromPrefix}/`) &&
    (trimmed === toPrefix || trimmed.startsWith(`${toPrefix}/`))
  ) {
    return { changed: false, next: rawPath, isPattern: false };
  }

  // Never rewrite the bare stage root `/Scene` itself when prefixing children
  if (fromPrefix === "/Scene" && trimmed === "/Scene") {
    return { changed: false, next: rawPath, isPattern: false };
  }

  if (trimmed === fromPrefix) {
    return { changed: true, next: toPrefix, isPattern: false };
  }
  if (trimmed.startsWith(`${fromPrefix}/`)) {
    const next = `${toPrefix}${trimmed.slice(fromPrefix.length)}`;
    return { changed: next !== trimmed, next, isPattern: false };
  }
  return { changed: false, next: rawPath, isPattern: false };
}

function collectDownstreamNodeIds(project: StoredProject, startNodeId: string): Set<string> {
  const outgoing = new Map<string, string[]>();
  for (const edge of project.edges) {
    const list = outgoing.get(edge.source) ?? [];
    list.push(edge.target);
    outgoing.set(edge.source, list);
  }
  const visited = new Set<string>();
  const queue = [...(outgoing.get(startNodeId) ?? [])];
  while (queue.length > 0) {
    const current = queue.pop()!;
    if (visited.has(current) || current === startNodeId) continue;
    visited.add(current);
    for (const next of outgoing.get(current) ?? []) {
      queue.push(next);
    }
  }
  return visited;
}

export function applyDownstreamPathRemap(
  project: StoredProject,
  groupNodeId: string,
  rawFromPrefix: string,
  rawToPrefix: string,
): { project: StoredProject; plan: DownstreamRemapPlan } {
  const fromPrefix = normalizePrefix(rawFromPrefix);
  const toPrefix = normalizePrefix(rawToPrefix);
  const downstreamIds = collectDownstreamNodeIds(project, groupNodeId);
  const updatedNodes: RemapNodeSummary[] = [];
  const skipped: RemapSkippedItem[] = [];
  let totalUpdatedPaths = 0;

  const nextNodes = project.nodes.map((node) => {
    if (!downstreamIds.has(node.id)) return node;
    let nodeChanges = 0;
    const data = structuredClone(node.data);
    const label = data.label || node.id;
    const operation = data.operation;

    const noteSkipped = (field: string, reason: string) => {
      skipped.push({ nodeId: node.id, label, operation, field, reason });
    };

    const remapPath = (value: string | undefined, field: string): string | undefined => {
      if (typeof value !== "string" || !value.trim()) return value;
      const res = rewriteExactPrimPath(value, fromPrefix, toPrefix);
      if (res.isPattern) {
        noteSkipped(field, `Pattern/wildcard "${value}" left unchanged`);
        return value;
      }
      if (res.changed) {
        nodeChanges += 1;
        return res.next;
      }
      return value;
    };

    const remapPathList = (items: string[] | undefined, field: string): string[] | undefined => {
      if (!Array.isArray(items)) return items;
      return items.map((item) => remapPath(item, field) ?? item);
    };

    const remapRecordKeys = <T>(record: Record<string, T> | undefined, field: string): Record<string, T> | undefined => {
      if (!record || typeof record !== "object") return record;
      const out: Record<string, T> = {};
      for (const [k, v] of Object.entries(record)) {
        const nextKey = remapPath(k, field) ?? k;
        out[nextKey] = v;
      }
      return out;
    };

    // Frozen USD layers / provenance cannot be safely rewritten in JSON
    if (data.liveAdjustment) {
      noteSkipped("liveAdjustment", "Frozen live-adjustment USD layer (re-export or reconcile if paths changed)");
    }
    if (data.publication) {
      noteSkipped("publication", "Frozen publication provenance");
    }

    if (Array.isArray(data.deletePaths) && data.deletePaths.length > 0) {
      data.deletePaths = remapPathList(data.deletePaths, "deletePaths");
    }

    if (Array.isArray(data.handoffSelection) && data.handoffSelection.length > 0) {
      data.handoffSelection = remapPathList(data.handoffSelection, "handoffSelection");
    }

    if (Array.isArray(data.transformTargets)) {
      data.transformTargets = data.transformTargets.map((row) => ({
        ...row,
        pattern: remapPath(row.pattern, "transformTargets.pattern") ?? row.pattern,
        ...(Array.isArray(row.paths) ? { paths: remapPathList(row.paths, "transformTargets.paths") } : {}),
      }));
    }

    if (data.materialX && Array.isArray(data.materialX.bindingTargets) && data.materialX.bindingTargets.length > 0) {
      data.materialX = {
        ...data.materialX,
        bindingTargets: remapPathList(data.materialX.bindingTargets, "materialX.bindingTargets") ?? [],
      };
    }

    if (Array.isArray(data.materialXRules)) {
      data.materialXRules = data.materialXRules.map((rule) => {
        if (rule.searchType === "regex") {
          noteSkipped("materialXRules", `Regex selector "${rule.query}" left unchanged`);
          return rule;
        }
        return {
          ...rule,
          query: remapPath(rule.query, "materialXRules.query") ?? rule.query,
        };
      });
    }

    if (Array.isArray(data.materialBindings)) {
      data.materialBindings = data.materialBindings.map((rule) => ({
        ...rule,
        targetQuery: remapPath(rule.targetQuery, "materialBindings.targetQuery") ?? rule.targetQuery,
        materialPath: remapPath(rule.materialPath, "materialBindings.materialPath") ?? rule.materialPath,
      }));
    }

    if (Array.isArray(data.lightOverrides)) {
      data.lightOverrides = data.lightOverrides.map((entry) =>
        entry.mode === "create"
          ? entry
          : { ...entry, lightPath: remapPath(entry.lightPath, "lightOverrides.lightPath") ?? entry.lightPath },
      );
    }

    if (data.cameraOverrides && Object.keys(data.cameraOverrides).length > 0) {
      data.cameraOverrides = remapRecordKeys(data.cameraOverrides, "cameraOverrides");
    }

    if (Array.isArray(data.restructureRules)) {
      data.restructureRules = data.restructureRules.map((rule) => ({
        ...rule,
        sourceQuery: remapPath(rule.sourceQuery, "restructureRules.sourceQuery") ?? rule.sourceQuery,
        targetParent: remapPath(rule.targetParent, "restructureRules.targetParent") ?? rule.targetParent,
      }));
    }

    if (Array.isArray(data.sourceReplacements)) {
      data.sourceReplacements = data.sourceReplacements.map((rule) => {
        const nextSource =
          rule.source.mode === "prim"
            ? { ...rule.source, value: remapPath(rule.source.value, "sourceReplacements.source") ?? rule.source.value }
            : (noteSkipped("sourceReplacements.source", `Pattern "${rule.source.value}" left unchanged`), rule.source);
        const nextTarget =
          rule.target.mode === "prim"
            ? { ...rule.target, value: remapPath(rule.target.value, "sourceReplacements.target") ?? rule.target.value }
            : (noteSkipped("sourceReplacements.target", `Pattern "${rule.target.value}" left unchanged`), rule.target);
        return { ...rule, source: nextSource, target: nextTarget };
      });
    }

    if (data.scatter) {
      data.scatter = {
        ...data.scatter,
        ...(data.scatter.surfacePrimPath
          ? { surfacePrimPath: remapPath(data.scatter.surfacePrimPath, "scatter.surfacePrimPath") }
          : {}),
        ...(Array.isArray(data.scatter.prototypes)
          ? {
              prototypes: data.scatter.prototypes.map((proto) => ({
                ...proto,
                primPath: remapPath(proto.primPath, "scatter.prototypes.primPath") ?? proto.primPath,
              })),
            }
          : {}),
      };
    }

    if (data.instancer && Array.isArray(data.instancer.instances)) {
      data.instancer = {
        ...data.instancer,
        instances: data.instancer.instances.map((inst) => ({
          ...inst,
          sourcePath: remapPath(inst.sourcePath, "instancer.instances.sourcePath") ?? inst.sourcePath,
        })),
      };
    }

    if (data.fog && Array.isArray(data.fog.volumePaths) && data.fog.volumePaths.length > 0) {
      data.fog = {
        ...data.fog,
        volumePaths: remapPathList(data.fog.volumePaths, "fog.volumePaths") ?? [],
      };
    }

    if (data.zbrushPrimMap && Object.keys(data.zbrushPrimMap).length > 0) {
      const nextMap: Record<string, string> = {};
      for (const [k, v] of Object.entries(data.zbrushPrimMap)) {
        nextMap[k] = remapPath(v, "zbrushPrimMap") ?? v;
      }
      data.zbrushPrimMap = nextMap;
    }

    if (data.mdGarmentCache) {
      const gc = data.mdGarmentCache;
      if (typeof gc.targetMeshPath === "string") {
        data.mdGarmentCache = {
          ...gc,
          targetMeshPath: remapPath(gc.targetMeshPath, "mdGarmentCache.targetMeshPath") ?? gc.targetMeshPath,
        };
      } else if (Array.isArray(gc.targetMeshPaths)) {
        data.mdGarmentCache = {
          ...gc,
          targetMeshPaths: remapPathList(gc.targetMeshPaths, "mdGarmentCache.targetMeshPaths") ?? [],
          ...(gc.materialPath
            ? { materialPath: remapPath(gc.materialPath, "mdGarmentCache.materialPath") }
            : {}),
        };
      }
    }

    if (data.globalSkin) {
      data.globalSkin = {
        ...data.globalSkin,
        targetQuery: remapPath(data.globalSkin.targetQuery, "globalSkin.targetQuery") ?? data.globalSkin.targetQuery,
        headTargetQuery: remapPath(data.globalSkin.headTargetQuery, "globalSkin.headTargetQuery") ?? data.globalSkin.headTargetQuery,
        bodyTargetQuery: remapPath(data.globalSkin.bodyTargetQuery, "globalSkin.bodyTargetQuery") ?? data.globalSkin.bodyTargetQuery,
      };
    }

    if (data.hair) {
      data.hair = {
        ...data.hair,
        targetQuery: remapPath(data.hair.targetQuery, "hair.targetQuery") ?? data.hair.targetQuery,
        colliderQuery: remapPath(data.hair.colliderQuery, "hair.colliderQuery") ?? data.hair.colliderQuery,
        ...(data.hair.surfaceMeshPath
          ? { surfaceMeshPath: remapPath(data.hair.surfaceMeshPath, "hair.surfaceMeshPath") }
          : {}),
        ...(data.hair.groomDeltas ? { groomDeltas: remapRecordKeys(data.hair.groomDeltas, "hair.groomDeltas") } : {}),
      };
    }

    if (data.fur && Array.isArray(data.fur.grooms)) {
      data.fur = {
        ...data.fur,
        grooms: data.fur.grooms.map((g) => ({
          ...g,
          groomQuery: remapPath(g.groomQuery, "fur.grooms.groomQuery") ?? g.groomQuery,
          surfaceMeshPath: remapPath(g.surfaceMeshPath, "fur.grooms.surfaceMeshPath") ?? g.surfaceMeshPath,
        })),
      };
    }

    if (data.cacheEdit) {
      const hasSculptDeltas =
        (data.cacheEdit.layers || []).some((layer) => layer.deltas && Object.keys(layer.deltas).length > 0) ||
        Boolean(data.cacheEdit.maskWeights && Object.keys(data.cacheEdit.maskWeights).length > 0) ||
        Boolean(data.cacheEdit.anatomyFits && Object.keys(data.cacheEdit.anatomyFits).length > 0);
      if (hasSculptDeltas) {
        noteSkipped("cacheEdit.layers", "Stored sculpt/mask/fit deltas keep their original mesh keys");
      }
      data.cacheEdit = {
        ...data.cacheEdit,
        targetQuery: remapPath(data.cacheEdit.targetQuery, "cacheEdit.targetQuery") ?? data.cacheEdit.targetQuery,
        colliderQuery: remapPath(data.cacheEdit.colliderQuery, "cacheEdit.colliderQuery") ?? data.cacheEdit.colliderQuery,
      };
    }

    if (data.pose) {
      data.pose = {
        ...data.pose,
        mappings: (data.pose.mappings || []).map((m) => ({
          ...m,
          skeletonPath: remapPath(m.skeletonPath, "pose.mappings.skeletonPath") ?? m.skeletonPath,
        })),
        entries: (data.pose.entries || []).map((e) => ({
          ...e,
          animationPath: remapPath(e.animationPath, "pose.entries.animationPath") ?? e.animationPath,
        })),
      };
    }

    if (data.character) {
      data.character = {
        ...data.character,
        baseSkeletonPath: remapPath(data.character.baseSkeletonPath, "character.baseSkeletonPath") ?? data.character.baseSkeletonPath,
        ...(data.character.clothingBodyPath
          ? { clothingBodyPath: remapPath(data.character.clothingBodyPath, "character.clothingBodyPath") }
          : {}),
        ...(Array.isArray(data.character.skinnedClothing)
          ? {
              skinnedClothing: data.character.skinnedClothing.map((row) => ({
                ...row,
                primPath: remapPath(row.primPath, "character.skinnedClothing.primPath") ?? row.primPath,
              })),
            }
          : {}),
        ...(Array.isArray(data.character.skeletonMerges)
          ? {
              skeletonMerges: data.character.skeletonMerges.map((row) => ({
                ...row,
                baseSkeletonPath: remapPath(row.baseSkeletonPath, "character.skeletonMerges.baseSkeletonPath") ?? row.baseSkeletonPath,
                attachedSkeletonPath: remapPath(row.attachedSkeletonPath, "character.skeletonMerges.attachedSkeletonPath") ?? row.attachedSkeletonPath,
              })),
            }
          : {}),
        animationOverrides: (data.character.animationOverrides || []).map((row) => ({
          ...row,
          skeletonPath: remapPath(row.skeletonPath, "character.animationOverrides.skeletonPath") ?? row.skeletonPath,
          animationPath: remapPath(row.animationPath, "character.animationOverrides.animationPath") ?? row.animationPath,
        })),
        jointAttachments: (data.character.jointAttachments || []).map((row) => ({
          ...row,
          targetQuery: remapPath(row.targetQuery, "character.jointAttachments.targetQuery") ?? row.targetQuery,
          skeletonPath: remapPath(row.skeletonPath, "character.jointAttachments.skeletonPath") ?? row.skeletonPath,
        })),
        skeletonBindings: (data.character.skeletonBindings || []).map((row) => ({
          ...row,
          targetQuery: remapPath(row.targetQuery, "character.skeletonBindings.targetQuery") ?? row.targetQuery,
          skeletonPath: remapPath(row.skeletonPath, "character.skeletonBindings.skeletonPath") ?? row.skeletonPath,
        })),
      };
    }

    if (nodeChanges > 0) {
      totalUpdatedPaths += nodeChanges;
      updatedNodes.push({ nodeId: node.id, label, operation, updatedCount: nodeChanges });
      return { ...node, data };
    }
    return node;
  });

  const plan: DownstreamRemapPlan = {
    fromPrefix,
    toPrefix,
    reachableNodeCount: downstreamIds.size,
    updatedNodes,
    totalUpdatedPaths,
    skipped,
  };
  return {
    project: totalUpdatedPaths > 0 ? { ...project, nodes: nextNodes } : project,
    plan,
  };
}

export function planDownstreamPathRemap(
  project: StoredProject,
  groupNodeId: string,
  fromPrefix: string,
  toPrefix: string,
): DownstreamRemapPlan {
  return applyDownstreamPathRemap(project, groupNodeId, fromPrefix, toPrefix).plan;
}
