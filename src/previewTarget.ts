import { graphPreview, usedProceduralNodes, type ProceduralGraph, type StoredProject } from "./fileRegistry.ts";
import { transformGraphContext } from "./viewportGraph.ts";

import { isMediaNode } from "./graphInsertion.ts";
import type { ComfyJob } from "./ComfyUIInspector.tsx";

export function comfyCanvasOutput(job?: ComfyJob) {
  if (job?.status !== "Completed") return undefined;
  const images = job.outputs.filter(output => output.url && output.mime?.startsWith("image/"));
  return images.find(output => !output.temporary) ?? images[0];
}

export function sceneHierarchyKey(graph?: string): string {
  if (!graph) return "";
  try {
    const parsed = JSON.parse(graph);
    if (Array.isArray(parsed?.nodes)) {
      parsed.nodes = parsed.nodes.map((node: Record<string, unknown>) => {
        if (node?.operation === "transform") return transformGraphContext(node);
        if (node?.operation === "hair" && node.hair && typeof node.hair === "object") {
          const { groomDeltas: _points, ...hair } = node.hair as Record<string, unknown>;
          return { ...node, hair };
        }
        if (node?.operation === "cache_edit") {
          return { ...node, cacheEdit: null };
        }
        if (node?.operation === "postfx") {
          return { ...node, postFx: null };
        }
        if (node?.operation === "hdri") {
          return { ...node, hdri: null };
        }
        if (node?.operation === "light") {
          const overrides = Array.isArray(node.lightOverrides)
            ? (node.lightOverrides as Record<string, unknown>[]).map((o) => ({
                lightPath: o?.lightPath ?? "",
                lightType: o?.lightType ?? "",
                mode: o?.mode ?? "",
              }))
            : [];
          return { ...node, lightOverrides: overrides, scale: 1, lightIntensityScale: 1 };
        }
        return node;
      });
    }
    const procedures = parsed.proceduralGraph as ProceduralGraph | undefined;
    if (procedures) {
      const operations = new Map(parsed.nodes?.map((node: { id: string; operation: string }) =>
        [node.id, node.operation]));
      const used = usedProceduralNodes(procedures, (data) => {
        if (data.kind === "output") return true;
        const operation = operations.get(data.targetNodeId);
        return data.kind === "parameter_output" && (operation === "scatter" || operation === "source");
      });
      if (used.size) {
        parsed.proceduralGraph = {
          nodes: procedures.nodes.filter(({ id }) => used.has(id)),
          edges: procedures.edges.filter(({ source, target }) => used.has(source) && used.has(target)),
        };
      } else {
        delete parsed.proceduralGraph;
      }
      if (parsed.globalValues) {
        const variableIds = new Set(procedures.nodes.filter(({ id }) => used.has(id)).map(({ data }) => data.variableId));
        const globals = Object.entries(parsed.globalValues).filter(([id]) => variableIds.has(id));
        if (globals.length) parsed.globalValues = Object.fromEntries(globals);
        else delete parsed.globalValues;
      }
    }
    if (Array.isArray(parsed.dependencies)) {
      const refBlob = JSON.stringify({ nodes: parsed.nodes, proceduralGraph: parsed.proceduralGraph });
      parsed.dependencies = parsed.dependencies.filter(
        (dep: Record<string, unknown>) => typeof dep?.id === "string" && refBlob.includes(dep.id),
      );
    }
    return JSON.stringify(parsed);
  } catch {
    return graph;
  }
}

export function previewTarget(project: StoredProject, id: string, mode: "handoff"|"published"|"input" = "published", projectDir?: string | null) {
  const node = project.nodes.find(n=>n.id===id);
  if(!node) return {path:"",graph:undefined,title:"Select a node",message:"Choose a node to preview its USD scene.",label:""};
  if (isMediaNode(node.data.operation)) return {
    path: "", graph: undefined, title: node.data.label,
    message: node.data.operation === "magi2" ? "View reference frames and generated video in the node inspector." : "Queue the linked workflow from the node inspector.",
    label: node.data.label,
  };
  const input = mode === "input";
  const app = node.data.operation === "application" || node.data.operation === "substance_painter" || node.data.operation === "marvelous_designer";
  if(app && mode === "handoff") {
    const dependency=project.dependencies.find(d=>d.id===node.data.handoff?.dependencyId);
    return dependency ? {path:dependency.path,graph:undefined,title:"",message:"",label:`${node.data.label} · Handoff USD`} : {
      path:"",graph:undefined,title:"No handoff USD yet",message:"Choose Create handoff USD in the inspector to prepare a file for the application, or preview the incoming scene before conversion.",label:`${node.data.label} · Handoff USD`};
  }
  if(app && !input && !node.data.liveAdjustment && !node.data.mdBridgeDependencyId && !node.data.mdGarmentCacheDependencyId) return {
    path:"",graph:undefined,title:"No saved live adjustment",
    message:"This node has no live adjustment in the project JSON. Review edited USD, Apply reviewed edits, then save the project. Old published.usda links are not used.",label:`${node.data.label} · Published output`};
  const hasInputs = project.edges.some(e=>e.target===id) || !!node.data.inputDependencyId || !!node.data.metahumanBodyDependencyId;
  if (node.data.operation === "backgroundPlane" && !node.data.inputDependencyId) return {
    path: "", graph: undefined, title: "No background image linked",
    message: "Browse for a PNG or JPEG in the Background Plane inspector.", label: node.data.label,
  };
  if(node.data.operation === "metahuman" && !node.data.inputDependencyId && !node.data.metahumanBodyDependencyId) return {
    path:"",graph:undefined,title:"No MetaHuman DNA linked",message:"Browse a Head or Body .dna file in the MetaHuman inspector to begin.",label:node.data.label};
  if(app && input && !hasInputs) return {path:"",graph:undefined,title:"No incoming scene",message:"Connect a Source or link an input USD in the inspector.",label:`${node.data.label} · Incoming scene`};
  if(!app && node.data.operation === "source" && !project.edges.some(e=>e.target===id)) {
    const source=project.dependencies.find(d=>d.id===node.data.inputDependencyId);
    if (!source) {
      return {path:"",graph:undefined,title:"No source USD linked",message:"Browse a USD stage in the inspector to begin.",label:node.data.label};
    }
  }
  if(!app && node.data.operation === "blender") {
    const hasIncoming = project.edges.some(e=>e.target===id);
    const hasBlendOrUsd = Boolean(
      node.data.nativeProjectDependencyId ||
      node.data.publishedDependencyId ||
      node.data.inputDependencyId
    );
    if (!hasBlendOrUsd && !hasIncoming) {
      return {path:"",graph:undefined,title:"No Blender file linked",message:"Choose a .blend project in the node inspector to preview.",label:node.data.label};
    }
    if (!hasIncoming && !node.data.blenderGeometryNodeObject && Array.isArray(node.data.blenderSelections) && node.data.blenderSelections.length === 0) {
      return {path:"",graph:undefined,title:"No Blender objects imported",message:"Select collections and click Import in the Blender inspector to preview.",label:node.data.label};
    }
  }
  const graph = graphPreview(project,id,app && input, projectDir);
  return {path:`graph://${id}/${app && input ? "input" : "output"}`,graph,title:"",message:"",label:`${node.data.label} · ${app && input ? "Incoming scene (before application edits)" : "Published output"}`};
}
