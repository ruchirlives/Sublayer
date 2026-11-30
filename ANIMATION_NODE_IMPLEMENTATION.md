# Animation node and motion plugins

The Animation node accepts one incoming USD scene. Create Animation objects in its inspector, then assign them to prim paths, wildcard patterns, or regular expressions. The last enabled assignment wins for each target. Use **Check matches** for counts and skipped targets. For a Scatter node, a pattern can match the PointInstancer or its prototype geometry. The Animation node uses the existing timeline and final USD export.

## Motion and timing

Spin rotates around the object origin or a chosen pivot. Orbit uses a centre, radius, and plane normal. Linear uses direction and distance or two picked endpoints. Flock creates closed flight paths inside a box and accepts an optional closed guide made from at least three distinct points inside the box. **Create guide** starts with three editable points. The amber dashed polygon shows the authored control points. The rounded paths preserve each instance’s starting placement. An incomplete or out-of-bounds guide shows a diagnostic and uses the default flight path while being edited. The box is shown in the viewport while editing the Flock object. When a picked centre is used, **Check matches** resolves its location for the outline.

Start and End define one cycle in the timeline's time codes. Once holds the end pose. Loop restarts at each boundary. Ping-pong alternates directions. Repeat until defaults to the greater of the stage end and the cycle end. The node holds its final offset after the last sample and preserves upstream motion before Start. Flock uses deterministic curves, with no neighbour simulation or collision avoidance.

Sublayer authors time samples in a private layer. Native USD instances are animated at their editable roots. PointInstancers retain their prototypes and point IDs. Animation nodes can be chained on a PointInstancer with stable IDs and prototype assignments. Each downstream node adds its motion to the upstream placement samples. The worker reports instance-proxy children, changing point topology, and velocity-driven placements that cannot be layered safely. One Animation object can sample up to 10,000 frames and two million target samples.

## Install a motion plugin

Create a folder containing `motion.json` and one Python entry file. From **Applications → Motion Plugins**, select the folder and then enable the installed version. Installed versions are stored in the user application directory. Trust the author before enabling their plugin. The Python process has your account permissions. Sublayer uses the installed version recorded by the project.

Example `motion.json`

```json
{
  "id": "example.rise",
  "version": "1.0.0",
  "apiVersion": 1,
  "label": "Rise",
  "entryPoint": "rise.py",
  "targetKinds": ["prim", "point"],
  "variation": false,
  "parameters": [
    {"id": "height", "label": "Height", "type": "number", "default": 2, "min": 0}
  ]
}
```

Parameter types are `number`, `vector`, `points`, `choice`, `boolean`, and `prim`. All fields require defaults. Choice fields declare `choices`. A prim value is a path, with an empty string representing no reference. The app resolves picked reference positions at the start frame.

Example `rise.py`

```python
def evaluate(request):
    axis = "XYZ".index(request["upAxis"].upper())
    height = request["parameters"]["height"]
    targets = {}
    for target in request["targets"]:
        samples = []
        for sample in request["samples"]:
            position = [0.0, 0.0, 0.0]
            position[axis] = height * sample["cycle"]
            samples.append({"position": position})
        targets[target["id"]] = samples
    return {"targets": targets, "diagnostics": []}
```

The request includes `apiVersion`, `algorithmId`, `version`, `parameters`, resolved `references`, `samples`, `targets`, `seed`, `variation`, `upAxis`, `metersPerUnit` and `timeCodesPerSecond`. Each target has a unique `id`, `kind`, world `position`, and row-major world `transform`. Each sample has a timeline `frame`, `cycle` progress from zero to one, and `direction` of +1 or -1. Return one sample per requested sample time and target. Each result contains a world-space position offset in stage units and may include a quaternion `rotation` as [w, x, y, z]. A result may omit a target when it provides a diagnostic.

Use the standard library or dependencies available in the selected Sublayer Python runtime. The worker cancels plugin work with the parent worker process and limits an evaluation to 60 seconds. Invalid responses, disabled or missing versions, and execution failures appear as node errors. Project settings remain available for restoring the installed plugin version.

## Verification

Use OpenUSD tests for time samples, pattern precedence, point IDs and prototype sharing, and plugin failures. Run renderer checks with the same animated fixture in Storm and RTX. Use the desktop app to check the picker and Flock outline.
