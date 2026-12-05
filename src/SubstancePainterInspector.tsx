import { CoordinatePanel } from "./CoordinatePanel";
import { InspectorHint } from "./InspectorHint";
import { SubstancePainterPanel } from "./SubstancePainterPanel";
import type {
  Data,
  HandoffResult,
  LiveAdjustmentResult,
  NativeCreationResult,
  StoredProject,
} from "./fileRegistry";

export function SubstancePainterInspector({
  project,
  projectName,
  nodeId,
  data,
  onChange,
  onHandoff,
  onNativeCreated,
  onLive,
  onConfigure,
  onStatus,
}: {
  project: StoredProject;
  projectName: string;
  nodeId: string;
  data: Data;
  onChange: (patch: Partial<Data>) => void;
  onHandoff: (created: HandoffResult) => StoredProject;
  onNativeCreated: (created: NativeCreationResult) => StoredProject;
  onLive: (edited: string, result: LiveAdjustmentResult) => void;
  onConfigure: () => void;
  onStatus: (text: string) => void;
}) {
  return (
    <div className="compact-native">
      <div className="app-section-heading" style={{ marginBottom: 6 }}>
        <span className="field-label">Substance Painter Bridge</span>
        <button type="button" className="app-text-action" onClick={onConfigure}>
          App settings
        </button>
      </div>

      <section className="coordinate-panel app-workflow-step">
        <div className="app-section-heading">
          <h3>
            <span className="app-step-number">01</span> Handoff USD
            <InspectorHint text="Create one binary USD handoff to send your meshes to Substance Painter. Textures remain linked." />
          </h3>
          <span className={"app-state " + (data.handoff ? "ready" : "")}>
            {data.handoff ? "Prepared" : "Not prepared"}
          </span>
        </div>
        {data.handoff && (
          <div
            className="app-file"
            title={
              project.dependencies.find(
                (d) => d.id === data.handoff?.dependencyId,
              )?.path
            }
          >
            <span className="app-file-kind">USD input</span>
            <strong>
              {project.dependencies
                .find((d) => d.id === data.handoff?.dependencyId)
                ?.path.split(/[\\/]/)
                .pop()}
            </strong>
          </div>
        )}
        <CoordinatePanel
          projectName={projectName}
          project={project}
          nodeId={nodeId}
          data={data}
          onChange={onChange}
          onHandoff={onHandoff}
          onStatus={onStatus}
        />
      </section>

      <SubstancePainterPanel
        project={project}
        nodeId={nodeId}
        data={data}
        onChange={onChange}
        onNativeCreated={onNativeCreated}
        onLive={onLive}
        onStatus={onStatus}
      />
    </div>
  );
}
