import assert from "node:assert/strict";
import test from "node:test";
import { graphPreview } from "../src/fileRegistry.ts";

test("graphPreview changes when proceduralGraph nodes or edges change", () => {
  const baseProject = {
    version: 1,
    nodes: [
      { id: "src", type: "graph", position: { x: 0, y: 0 }, data: { label: "Source", operation: "source", inputDependencyId: "d1" } },
      { id: "mx", type: "graph", position: { x: 200, y: 0 }, data: { label: "Mat", operation: "materialx" } },
    ],
    edges: [{ id: "e1", source: "src", target: "mx" }],
    dependencies: [{ id: "d1", kind: "usd", path: "I:/test/scene.usda" }],
  };

  const sigEmpty = graphPreview(baseProject, "mx");

  const withProc = {
    ...baseProject,
    proceduralGraph: {
      nodes: [
        { id: "n1", type: "procedural", position: { x: 0, y: 0 }, data: { kind: "worley2d", params: { jitter: 0.8 } } },
        {
          id: "o1",
          type: "procedural",
          position: { x: 200, y: 0 },
          data: { kind: "output", materialXNodeId: "mx", parameter: "base_color", mappingType: "replace", strength: 1, enabled: true },
        },
      ],
      edges: [{ id: "pe1", source: "n1", sourceHandle: "out", target: "o1", targetHandle: "in" }],
    },
  };

  const sigWithProc = graphPreview(withProc, "mx");
  assert.notEqual(sigWithProc, sigEmpty);

  const modifiedParam = {
    ...withProc,
    proceduralGraph: {
      ...withProc.proceduralGraph,
      nodes: [
        { id: "n1", type: "procedural", position: { x: 0, y: 0 }, data: { kind: "worley2d", params: { jitter: 0.2 } } },
        withProc.proceduralGraph.nodes[1],
      ],
    },
  };

  assert.notEqual(graphPreview(modifiedParam, "mx"), sigWithProc);
});

test("procedural preview follows connected consumers, not the editor layout", () => {
  const node = (id, operation) => ({ id, data: { operation } });
  const proc = (id, kind, rest = {}) => ({ id, type: "procedural", position: { x: 0, y: 0 }, data: { kind, ...rest } });
  const edge = (source, target) => ({ id: `${source}-${target}`, source, target });
  const project = {
    version: 2,
    nodes: [node("light", "light"), node("scatter", "scatter"), node("material", "materialx")],
    edges: [],
    dependencies: [],
    globalVariables: [{ id: "used", name: "Scale", value: 1 }, { id: "unused", name: "Unused", value: 2 }],
    proceduralGraph: {
      nodes: [
        proc("variable", "global_input", { variableId: "used" }),
        proc("light-out", "parameter_output", { targetNodeId: "light", parameter: "lightIntensityScale" }),
        proc("rough-out", "output", { materialXNodeId: "material", parameter: "specular_roughness" }),
        proc("count", "constant", { params: { value: 2 } }),
        proc("scatter-out", "parameter_output", { targetNodeId: "scatter", parameter: "count" }),
      ],
      edges: [edge("variable", "light-out"), edge("variable", "rough-out"), edge("count", "scatter-out")],
    },
  };
  const signatures = Object.fromEntries(project.nodes.map(({ id }) => [id, graphPreview(project, id)]));
  project.proceduralGraph.nodes[0].position.x = 200;
  project.proceduralGraph.nodes.push(proc("unfinished", "parameter_output", { targetNodeId: "light", parameter: "lightIntensityScale" }));
  project.globalVariables[0].name = "Renamed";
  project.globalVariables[1].value = 3;
  for (const { id } of project.nodes) assert.equal(graphPreview(project, id), signatures[id]);

  project.globalVariables[0].value = 4;
  assert.notEqual(graphPreview(project, "light"), signatures.light);
  assert.notEqual(graphPreview(project, "material"), signatures.material);
  assert.equal(graphPreview(project, "scatter"), signatures.scatter);
});
