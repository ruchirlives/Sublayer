import type { ProceduralGraph, ProceduralGraphEdge, ProceduralGraphNode, ProceduralNodeKind } from "./fileRegistry.ts";

export type SocketType = "float" | "vector2" | "vector3" | "color3" | "dynamic" | "string" | "integer" | "boolean";

type Ports = {
  outType?: SocketType;
  outputs?: readonly { name: string; type: SocketType }[];
  inputs: readonly { name: string; type: SocketType; connectable?: boolean }[];
};
export type ProceduralPorts = (kind: ProceduralNodeKind) => Ports;
type WiringResult = { graph: ProceduralGraph; error?: never } | { graph?: never; error: string };

const scalarKinds = new Set<ProceduralNodeKind>(["constant", "global_input", "frame_input", "add", "multiply", "clamp", "remap", "combine3", "split3"]);
const scalarOrColor = new Set<SocketType>(["float", "color3", "integer"]);

function outputPorts(spec: Ports): readonly { name: string; type: SocketType }[] {
  return spec.outputs ?? (spec.outType ? [{ name: "out", type: spec.outType }] : []);
}

function compatible(source: SocketType | undefined, target: SocketType | undefined) {
  if (!source || !target) return false;
  if (source === target || (source === "vector2" && target === "float")) return true;
  if (source === "vector2" || target === "vector2") return false;
  return source === "dynamic" || target === "dynamic" || (source === "float" && target === "vector3") ||
    (scalarOrColor.has(source) && scalarOrColor.has(target));
}

function createsCycle(edges: ProceduralGraphEdge[], source: string, target: string) {
  const pending = [target];
  const seen = new Set<string>();
  while (pending.length) {
    const id = pending.pop()!;
    if (id === source) return true;
    if (seen.has(id)) continue;
    seen.add(id);
    for (const edge of edges) if (edge.source === id) pending.push(edge.target);
  }
  return false;
}

function hasNonScalarParameterInput(nodes: ProceduralGraphNode[], edges: ProceduralGraphEdge[]) {
  const kinds = new Map(nodes.map(({ id, data }) => [id, data.kind]));
  const inputs = new Map<string, string[]>();
  for (const edge of edges) {
    const sources = inputs.get(edge.target) ?? [];
    sources.push(edge.source);
    inputs.set(edge.target, sources);
  }
  const pending = nodes.flatMap(({ id, data }) => data.kind === "parameter_output" ? inputs.get(id) ?? [] : []);
  const seen = new Set<string>();
  while (pending.length) {
    const id = pending.pop()!;
    if (seen.has(id)) continue;
    const kind = kinds.get(id);
    if (!kind || !scalarKinds.has(kind)) return true;
    seen.add(id);
    pending.push(...(inputs.get(id) ?? []));
  }
  return false;
}

export function connectProceduralEdge(
  graph: ProceduralGraph, edge: ProceduralGraphEdge, ports: ProceduralPorts,
): WiringResult {
  const source = graph.nodes.find((node) => node.id === edge.source);
  const target = graph.nodes.find((node) => node.id === edge.target);
  if (!source || !target) return { error: "The connection endpoints no longer exist." };
  const sourceHandle = edge.sourceHandle || "out";
  const sourceType = outputPorts(ports(source.data.kind)).find((port) => port.name === sourceHandle)?.type;
  const targetHandle = edge.targetHandle || "in";
  const targetType = ports(target.data.kind).inputs.find((port) =>
    port.name === targetHandle && port.connectable !== false)?.type;
  if (!compatible(sourceType, targetType)) return { error: "These procedural sockets cannot connect." };

  const edges = graph.edges.filter((item) => item.id !== edge.id &&
    !(item.target === edge.target && (item.targetHandle || "in") === targetHandle));
  if (createsCycle(edges, edge.source, edge.target)) return { error: "This connection would create a cycle." };
  edges.push({ ...edge, sourceHandle, targetHandle });
  if (hasNonScalarParameterInput(graph.nodes, edges)) {
    return { error: "Parameter Output accepts scalar inputs from Value, Project Variable, Current Frame, Add, Multiply, Clamp, Remap, Combine Vector 3 and Split Vector 3." };
  }
  return { graph: { ...graph, edges } };
}

function connectToNode(
  graph: ProceduralGraph, edge: ProceduralGraphEdge, ports: ProceduralPorts,
): WiringResult {
  const target = graph.nodes.find((node) => node.id === edge.target);
  if (!target) return { error: "The drop target no longer exists." };
  let error = "This node has no compatible input socket.";
  for (const port of ports(target.data.kind).inputs) {
    if (port.connectable === false || graph.edges.some((item) =>
      item.target === edge.target && (item.targetHandle || "in") === port.name)) continue;
    const result = connectProceduralEdge(graph, { ...edge, targetHandle: port.name }, ports);
    if (result.graph) return result;
    error = result.error;
  }
  return { error };
}

export function detachProceduralNode(
  graph: ProceduralGraph, nodeId: string, ports: ProceduralPorts,
): ProceduralGraph {
  const node = graph.nodes.find((item) => item.id === nodeId);
  const outgoing = graph.edges.filter((edge) => edge.source === nodeId);
  const incoming = graph.edges.filter((edge) => edge.target === nodeId);
  if (!node || (!incoming.length && !outgoing.length)) return graph;
  let detached = { ...graph, edges: graph.edges.filter((edge) => edge.source !== nodeId && edge.target !== nodeId) };

  // Each downstream socket can have one driver. Prefer the earliest compatible
  // incoming port and keep the downstream edge's identity for the drop gesture.
  const orderedInputs = ports(node.data.kind).inputs.flatMap((port) =>
    incoming.filter((edge) => (edge.targetHandle || "in") === port.name));
  for (const edge of outgoing) {
    for (const input of orderedInputs) {
      const result = connectProceduralEdge(detached, { ...edge, source: input.source, sourceHandle: input.sourceHandle }, ports);
      if (result.graph) {
        detached = result.graph;
        break;
      }
    }
  }
  return detached;
}

export function insertProceduralNodeOnEdge(
  graph: ProceduralGraph, nodeId: string, edgeId: string, ports: ProceduralPorts, makeId: () => string,
): WiringResult {
  const edge = graph.edges.find((item) => item.id === edgeId);
  if (!edge || edge.source === nodeId || edge.target === nodeId) return { error: "Choose an edge between other nodes." };
  const gap = { ...graph, edges: graph.edges.filter((item) => item.id !== edgeId) };
  const upstream = connectToNode(gap, {
    id: makeId(), source: edge.source, sourceHandle: edge.sourceHandle, target: nodeId,
  }, ports);
  if (!upstream.graph) return upstream;
  const node = graph.nodes.find((item) => item.id === nodeId);
  if (!node) return { error: "The inserted node no longer exists." };
  let error = "The inserted node has no compatible output socket.";
  for (const port of outputPorts(ports(node.data.kind))) {
    const result = connectProceduralEdge(upstream.graph, { ...edge, source: nodeId, sourceHandle: port.name }, ports);
    if (result.graph) return result;
    error = result.error;
  }
  return { error };
}

export function postConnectProceduralNode(
  graph: ProceduralGraph, nodeId: string, upstreamId: string, ports: ProceduralPorts, makeId: () => string,
): WiringResult {
  const source = graph.nodes.find((item) => item.id === upstreamId);
  if (!source) return { error: "The connection source no longer exists." };
  const id = makeId();
  let error = "This node has no compatible output socket.";
  for (const port of outputPorts(ports(source.data.kind))) {
    const result = connectToNode(graph, { id, source: upstreamId, sourceHandle: port.name, target: nodeId }, ports);
    if (result.graph) return result;
    error = result.error;
  }
  return { error };
}
