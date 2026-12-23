/** Derive a disposable guide graph. The project retains all presets and groom edits. */
export function hairGuideGraph(source: string | undefined): string | undefined {
  if (!source?.includes('"postEffect"')) return source;
  const graph = JSON.parse(source);
  let changed = false;
  for (const node of graph.nodes ?? []) {
    if (node.operation === "hair" && node.hair?.postEffect) {
      delete node.hair.postEffect;
      changed = true;
    }
  }
  return changed ? JSON.stringify(graph) : source;
}

export function transformGraphContext(node: Record<string, unknown>) {
  const { transform: _transform, sceneTransform: _scene, transformTargets, ...settings } = node;
  return {
    ...settings,
    transformTargets: Array.isArray(transformTargets)
      ? transformTargets.map(({ transform: _value, ...row }) => row) : transformTargets,
  };
}

/** Changes that can stream frames must not invalidate every in-flight image. */
export function viewportGraphContext(graph: string): string {
  const parsed = JSON.parse(graph);
  if (Array.isArray(parsed?.nodes)) {
    parsed.nodes = parsed.nodes.map((n: Record<string, unknown>) => {
      if (n?.operation === "transform") return transformGraphContext(n);
      if (n?.operation === "pose") return { ...n, pose: null };
      if (n?.operation === "cache_edit" && n.cacheEdit && typeof n.cacheEdit === "object") {
        const ce = n.cacheEdit as Record<string, unknown>;
        return {
          ...n,
          cacheEdit: {
            targetQuery: ce.targetQuery ?? "",
            simEnabled: Boolean(ce.simEnabled),
            simCacheVersion: ce.simCacheVersion ?? 0,
            layers: ce.layers,
            temporalSmoothFrames: ce.temporalSmoothFrames ?? 0,
            temporalSmoothStrength: ce.temporalSmoothStrength ?? 0,
            maskWeights: ce.maskWeights,
          },
        };
      }
      return n;
    });
  }
  return JSON.stringify(parsed);
}
