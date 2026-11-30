import assert from "node:assert/strict";
import test from "node:test";
import {
  connectProceduralEdge, detachProceduralNode, insertProceduralNodeOnEdge, postConnectProceduralNode,
} from "../src/proceduralWiring.ts";
import { graphPreview, relinkDependency } from "../src/fileRegistry.ts";

const ports = (kind) => ({
  constant: { outType: "float", inputs: [] },
  uv: { outType: "vector2", inputs: [] },
  image2d: { outType: "color3", inputs: [{ name: "texcoord", type: "vector2" }] },
  add: { outType: "dynamic", inputs: [{ name: "in1", type: "dynamic" }, { name: "in2", type: "dynamic" }] },
  output: { inputs: [{ name: "in", type: "dynamic" }] },
  parameter_output: { inputs: [{ name: "in", type: "float" }] },
}[kind]);

const node = (id, kind, data = {}) => ({ id, type: "procedural", data: { kind, ...data }, position: { x: 0, y: 0 } });
const edge = (id, source, target, targetHandle = "in") => ({ id, source, sourceHandle: "out", target, targetHandle });
const id = () => "new-edge";

test("Alt detach reconnects one upstream per socket and Alt insert preserves the downstream handle", () => {
  const graph = {
    nodes: [node("p", "constant"), node("s", "constant"), node("m", "add"), node("end", "add")],
    edges: [edge("secondary", "s", "m", "in2"), edge("primary", "p", "m", "in1"), edge("last", "m", "end", "in2")],
  };
  const detached = detachProceduralNode(graph, "m", ports);
  assert.deepEqual(detached.edges, [edge("last", "p", "end", "in2")]);
  const inserted = insertProceduralNodeOnEdge(detached, "m", "last", ports, id);
  assert.deepEqual(inserted.graph.edges, [edge("new-edge", "p", "m", "in1"), edge("last", "m", "end", "in2")]);
  assert.equal(graph.edges.length, 3);
});

test("post-connect selects the compatible UV socket and invalid insertion preserves the original edge", () => {
  const graph = {
    nodes: [node("uv", "uv"), node("image", "image2d"), node("value", "constant"), node("material", "output"), node("parameter", "parameter_output")],
    edges: [edge("original", "value", "material")],
  };
  const connected = postConnectProceduralNode(graph, "image", "uv", ports, id);
  assert.deepEqual(connected.graph.edges.at(-1), edge("new-edge", "uv", "image", "texcoord"));
  assert.ok(insertProceduralNodeOnEdge(graph, "image", "original", ports, id).error);
  assert.ok(connectProceduralEdge(graph, edge("bad", "image", "parameter"), ports).error);
  assert.deepEqual(graph.edges, [edge("original", "value", "material")]);
});

test("both wire insertion and direct connections reject cycles without modifying the graph", () => {
  const graph = {
    nodes: [node("a", "add"), node("b", "add"), node("c", "add")],
    edges: [edge("ab", "a", "b", "in1"), edge("bc", "b", "c", "in1")],
  };
  assert.match(connectProceduralEdge(graph, edge("ca", "c", "a", "in1"), ports).error, /cycle/);
  assert.match(insertProceduralNodeOnEdge(graph, "c", "ab", ports, id).error, /cycle/);
  assert.equal(graph.edges.length, 2);
});

test("Texture 2D retains only its active asset link in the scoped preview and follows a registry merge", () => {
  const project = {
    version: 2, nodes: [{ id: "mx", data: { operation: "materialx", assetOverrides: [] } }], edges: [],
    dependencies: [{ id: "a", kind: "asset", path: "I:/base.1001.png" }, { id: "b", kind: "asset", path: "I:/other.png" }],
    proceduralGraph: {
      nodes: [node("image", "image2d", { params: { textureDependencyId: "a" } }),
        node("out", "output", { materialXNodeId: "mx", parameter: "base_color" })],
      edges: [edge("binding", "image", "out")],
    },
  };
  assert.deepEqual(JSON.parse(graphPreview(project, "mx")).dependencies, [{ id: "a", path: "I:/base.1001.png" }]);
  const relinked = relinkDependency(project, "a", "I:/other.png");
  assert.equal(relinked.proceduralGraph.nodes[0].data.params.textureDependencyId, "b");
  assert.deepEqual(JSON.parse(graphPreview(relinked, "mx")).dependencies, [{ id: "b", path: "I:/other.png" }]);
});
