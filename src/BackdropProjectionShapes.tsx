import { useState } from "react";
import { GroupInspector } from "./GroupInspector";
import { identityTransform, type BackgroundParallax, type BackgroundProjectionItem } from "./fileRegistry";

export function BackdropProjectionShapes({ settings, onChange }: {
  settings: BackgroundParallax;
  onChange: (boxes: BackgroundProjectionItem[]) => void;
}) {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const boxes = settings.projectionShapes ?? [];
  const selected = boxes.find((box) => box.id === selectedId);
  const edit = (id: string, patch: Partial<BackgroundProjectionItem>) =>
    onChange(boxes.map((box) => box.id === id ? { ...box, ...patch } : box));

  function add() {
    const id = crypto.randomUUID().replace(/-/g, "_");
    let number = boxes.length + 1;
    while (boxes.some((box) => box.name === `Shape ${number}`)) number++;
    const size = settings.cameraHeight * 0.5;
    const tangent = Math.tan(settings.verticalFov * Math.PI / 360);
    const facadeDepth = settings.cameraHeight / (tangent * (1 - 2 * settings.groundBreak));
    onChange([...boxes, {
      id,
      name: `Shape ${number}`,
      shape: "box",
      enabled: true,
      transform: {
        ...identityTransform,
        translation: [0, settings.cameraHeight, -facadeDepth * 0.6],
        scale: [size, size, size],
      },
    }]);
    setSelectedId(id);
  }

  return <details className="node-options">
    <summary>Projection shapes · {boxes.length}</summary>
    <button type="button" onClick={add} disabled={boxes.length >= 64}>Add projection box</button>
    {boxes.length > 0 && <div className="inspector-table-scroll inspector-table-panel">
      <table className="inspector-table" aria-label="Projection shapes">
        <thead><tr><th>On</th><th>Name</th><th>Shape</th><th>Actions</th></tr></thead>
        <tbody>{boxes.map((box) => (
          <tr key={box.id} aria-selected={selectedId === box.id}>
            <td><input type="checkbox" checked={box.enabled} aria-label={`Enable ${box.name}`}
              onChange={(event) => edit(box.id, { enabled: event.currentTarget.checked })} /></td>
            <td><input aria-label="Shape name" value={box.name} maxLength={64}
              onChange={(event) => edit(box.id, { name: event.currentTarget.value })} /></td>
            <td><select aria-label={`Shape type for ${box.name}`} value={box.shape ?? "box"}
              onChange={(event) => edit(box.id, { shape: event.currentTarget.value === "card" ? "card" : "box" })}>
              <option value="box">Box</option>
              <option value="card">Card</option>
            </select></td>
            <td>
              <button type="button" aria-pressed={selectedId === box.id}
                onClick={() => setSelectedId(selectedId === box.id ? null : box.id)}>Transform</button>
              <button type="button" aria-label={`Remove ${box.name}`}
                onClick={() => onChange(boxes.filter((item) => item.id !== box.id))}>Remove</button>
            </td>
          </tr>
        ))}</tbody>
      </table>
    </div>}
    {selected && <div key={selected.id}>
      <small className="hint">{selected.name} · Backdrop-local axes. Negative Z moves away from the reference camera.</small>
      <GroupInspector transform={selected.transform} onTransformChange={(transform) => {
        if (transform.scale.every((axis) => axis > 0)) edit(selected.id, { transform });
      }} />
    </div>}
  </details>;
}
