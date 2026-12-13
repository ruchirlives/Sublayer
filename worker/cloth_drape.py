"""Settle skinned garments during a private bind-to-pose transition."""

import copy

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdSkel, Vt

import cache_edit
from hair_colliders import _build_skel_context, _compute_skinned_points, _points_to_world_np


FRAME_COUNT = 30
LAYER_ID = "drape-to-pose"


def _cloth_bind_pose(prim, query):
    joint_order = query.GetJointOrder()
    joint_attr = prim.GetAttribute("sublayer:clothingBind:joints")
    pose_attr = prim.GetAttribute("sublayer:clothingBind:localTransforms")
    joints = joint_attr.Get() if joint_attr else None
    local = pose_attr.Get() if pose_attr else None
    if joints is not None or local is not None:
        if not joints or not local or list(joints) != list(joint_order) or len(local) != len(joints):
            raise ValueError(f"The garment binding pose no longer matches its rig. Transfer the clothing weights again: {prim.GetPath()}")
        return local
    bind = UsdSkel.Skeleton(query.GetPrim()).GetBindTransformsAttr().Get()
    if not bind or len(bind) != len(joint_order):
        raise ValueError(f"The garment has no usable binding pose: {prim.GetPath()}")
    return UsdSkel.ComputeJointLocalTransforms(UsdSkel.Topology(joint_order), bind)


def _animate_skeleton(stage, query, time, bind_local=None, frame_count=FRAME_COUNT):
    skeleton = query.GetPrim()
    sim_skeleton = stage.GetPrimAtPath(skeleton.GetPath())
    if not sim_skeleton:
        raise ValueError(f"Could not resolve skeleton in drape simulation stage: {skeleton.GetPath()}")
    if bind_local is None:
        bind_local = _cloth_bind_pose(skeleton, query)
    pose = query.ComputeJointLocalTransforms(time)
    joints = query.GetJointOrder()
    if not pose or len(bind_local) != len(joints) or len(pose) != len(joints):
        raise ValueError(f"The cloth bind and current poses must share a complete joint order: {skeleton.GetPath()}")
    bt, br, bs = UsdSkel.DecomposeTransforms(bind_local)
    pt, pr, ps = UsdSkel.DecomposeTransforms(pose)
    path = skeleton.GetPath().AppendChild("_SublayerDrapeAnimation")
    while stage.GetPrimAtPath(path):
        path = path.GetParentPath().AppendChild(path.name + "_")
    animation = UsdSkel.Animation.Define(stage, path)
    animation.CreateJointsAttr().Set(joints)
    translations = animation.CreateTranslationsAttr()
    rotations = animation.CreateRotationsAttr()
    scales = animation.CreateScalesAttr()
    for frame in (0, frame_count):
        is_bind = frame == 0
        translations.Set(bt if is_bind else pt, frame)
        rotations.Set(br if is_bind else pr, frame)
        scales.Set(bs if is_bind else ps, frame)
    UsdSkel.BindingAPI.Apply(sim_skeleton).CreateAnimationSourceRel().SetTargets([path])


def _to_sculpt_delta(mesh, binding, time, posed, delta):
    raw = np.asarray(mesh.GetPointsAttr().Get(time), dtype=np.float32)
    xforms = UsdGeom.XformCache(time)
    to_mesh = np.asarray(
        xforms.GetLocalToWorldTransform(binding[1].GetPrim())
        * xforms.GetLocalToWorldTransform(mesh.GetPrim()).GetInverse()
    )

    def evaluate(points):
        skinned = _compute_skinned_points(
            binding, Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points)), time,
        )
        if skinned is None:
            raise ValueError(f"Could not evaluate garment skinning: {mesh.GetPath()}")
        return _points_to_world_np(skinned, to_mesh, np)

    changed = np.linalg.norm(delta, axis=1) > 1e-6
    result = np.zeros_like(raw)
    if changed.any():
        basis = np.stack([evaluate(raw + v) - posed for v in np.eye(3, dtype=np.float32)], axis=-1)
        try:
            result[changed] = np.linalg.solve(basis[changed], delta[changed, :, None])[..., 0]
        except np.linalg.LinAlgError as error:
            raise ValueError(f"Garment skinning is singular at the current pose: {mesh.GetPath()}") from error
        error = np.linalg.norm(evaluate(raw + result) - posed - delta, axis=1)
        if not np.isfinite(result).all() or error.max() > 0.001:
            raise ValueError(f"Could not transfer the simulated drape back to the garment: {mesh.GetPath()}")
    return result


def _prepare_mesh_transition(simulation, original, time, binding, held_transforms, frame_count=FRAME_COUNT):
    path = original.GetPath()
    mesh = UsdGeom.Mesh(original)
    original_points = mesh.GetPointsAttr()
    points = UsdGeom.Mesh.Get(simulation, path).GetPointsAttr()
    current = original_points.Get(time)
    if binding:
        bound = original_points.Get(Usd.TimeCode.Default())
        if not bound or not current or len(bound) != len(current):
            raise ValueError(f"Compatible bind and current points are required for Drape to Pose: {path}")
        points.Set(bound, 0)
        points.Set(current, frame_count)
    else:
        points.Set(current)
    prim = original
    while not prim.IsPseudoRoot() and prim.GetPath() not in held_transforms:
        held_transforms.add(prim.GetPath())
        transform = UsdGeom.Xformable(prim)
        if transform:
            for op in transform.GetOrderedXformOps():
                attr = op.GetAttr()
                if attr.ValueMightBeTimeVarying():
                    simulation.GetAttributeAtPath(attr.GetPath()).Set(attr.Get(time))
        prim = prim.GetParent()


def drape_to_pose(graph, frame):
    from cloth_kernels import get_warp
    from usd_graph import compile_graph

    wp, device = get_warp()
    if wp is None or device != "cuda:0":
        raise ValueError("Drape to Pose requires a CUDA cloth simulation runtime")
    graph = copy.deepcopy(graph)
    node = next((n for n in graph["nodes"] if n["id"] == graph["targetNodeId"]), None)
    if not node or node["operation"] != "cache_edit":
        raise ValueError("Choose a Cache Sculptor node for Drape to Pose")
    settings = node.get("cacheEdit") or {}
    target = str(settings.get("targetQuery") or "").strip()
    collider = str(settings.get("colliderQuery") or "").strip()
    if not target or target == "*" or not collider or collider == "__none__":
        raise ValueError("Select a garment and a body collider for Drape to Pose")
    raw_frames = settings.get("drapeTransitionFrames")
    transition_frames = max(1, min(300, int(round(float(raw_frames))))) if raw_frames is not None else FRAME_COUNT
    node["cacheEdit"] = {
        **settings, "simEnabled": False,
        "layers": [layer for layer in settings.get("layers", []) if layer.get("id") != LAYER_ID],
    }
    stage, keepalive, _ = compile_graph(graph, frame=frame)
    time = Usd.TimeCode(frame)
    bindings = _build_skel_context(stage)
    targets = cache_edit._collect_target_meshes(stage, target)
    if not targets:
        raise ValueError("No garment meshes matched the Cache Sculptor target")

    session = Sdf.Layer.CreateAnonymous("drape-to-pose.usda")
    session.subLayerPaths.append(stage.GetSessionLayer().identifier)
    simulation = Usd.Stage.Open(stage.GetRootLayer(), session)
    simulation.SetEditTarget(session)
    skeletons = {}
    bind_poses = {}
    held_transforms = set()
    held_meshes = set()
    for prim in targets:
        path = str(prim.GetPath())
        body = cache_edit._collect_collider_prims(stage, collider, path)
        if path not in bindings or not body or not any(str(p.GetPath()) in bindings for p in body):
            raise ValueError(f"Drape to Pose needs a skinned garment and animated body collider: {path}")
        garment_query = bindings[path][1]
        rig = garment_query.GetPrim().GetPath()
        bind_pose = _cloth_bind_pose(prim, garment_query)
        if rig in bind_poses and not np.allclose(bind_poses[rig], bind_pose, atol=1e-5):
            raise ValueError("Garments bound in different poses need separate Cache Sculptor nodes")
        bind_poses[rig] = bind_pose
        if not any(str(item.GetPath()) in bindings and
                   bindings[str(item.GetPath())][1].GetPrim().GetPath() == rig for item in body):
            raise ValueError(f"Choose a skinned collider driven by the garment rig: {path}")
        for item in (prim, *body):
            binding = bindings.get(str(item.GetPath()))
            if item.GetPath() not in held_meshes:
                _prepare_mesh_transition(simulation, item, time, binding, held_transforms, frame_count=transition_frames)
                held_meshes.add(item.GetPath())
            if binding:
                query = binding[1]
                skeletons[query.GetPrim().GetPath()] = query
    for rig, query in skeletons.items():
        # Use the original query for the endpoint and author only in the private stage.
        _animate_skeleton(simulation, query, time, bind_poses.get(rig), frame_count=transition_frames)

    sim_bindings = _build_skel_context(simulation)
    sim_settings = {
        **settings, "simMode": "animated", "simStartFrame": 0, "simEndFrame": transition_frames,
        "simPinToCollider": False, "poseTransition": True,
    }
    deltas = {}
    metrics = []
    for prim in targets:
        path = str(prim.GetPath())
        mesh = UsdGeom.Mesh(prim)
        posed = cache_edit._require_skinned_cloth_points(mesh, bindings[path], time)
        simulated_prim = simulation.GetPrimAtPath(path)
        sim_binding = sim_bindings[path]
        sim_mesh = UsdGeom.Mesh(simulated_prim)
        start_time = Usd.TimeCode(0)
        sim_query = sim_binding[1]
        start_pose = sim_query.ComputeJointLocalTransforms(start_time)
        if not np.allclose(start_pose, bind_poses[sim_query.GetPrim().GetPath()], rtol=1e-4, atol=0.001):
            raise ValueError(f"Could not start the simulation from the garment bind position: {path}")
        simulated_pose = cache_edit._require_skinned_cloth_points(
            sim_mesh, sim_binding, Usd.TimeCode(transition_frames),
        )
        if not np.allclose(simulated_pose, posed, rtol=1e-4, atol=0.001):
            raise ValueError(f"Could not match the simulation endpoint to the current garment pose: {path}")
        times, samples = cache_edit._simulate_cloth_mesh(
            simulation, simulated_prim, sim_settings, status_label=prim.GetName(), skin_binding=sim_binding,
        )
        if len(samples) != transition_frames + 1 or times[-1] != transition_frames:
            raise ValueError(f"Cloth simulation did not reach the current pose: {path}")
        delta = samples[-1] - simulated_pose
        mask = cache_edit.decode_mesh_mask((settings.get("maskWeights") or {}).get(path), len(delta))
        delta[mask >= 0.999] = 0
        if not np.isfinite(delta).all():
            raise ValueError(f"Cloth simulation returned non-finite points: {path}")
        encoded = cache_edit.encode_mesh_delta(delta)
        if encoded:
            deltas[path] = encoded
        colliders = cache_edit._collect_collider_prims(simulation, collider, path)
        first_body, _ = cache_edit._sample_collider_at_time(colliders, start_time, sim_bindings)
        final_body, _ = cache_edit._sample_collider_at_time(colliders, Usd.TimeCode(transition_frames), sim_bindings)
        if first_body is None or final_body is None or first_body.shape != final_body.shape:
            raise ValueError(f"Could not evaluate consistent collider geometry during Drape to Pose: {path}")
        metrics.append({
            "path": path, "pinned": int((mask >= 0.999).sum()),
            "maxMovement": float(np.linalg.norm(delta, axis=1).max()),
            "maxColliderMovement": float(np.linalg.norm(final_body - first_body, axis=1).max()),
        })
    if not deltas:
        raise ValueError("Drape to Pose made no changes. Check the garment mask and collider.")
    return {
        "layer": {
            "id": LAYER_ID, "name": "Drape to Pose", "enabled": True,
            "mode": "allFrames", "centerFrame": float(frame), "weight": 1.0,
            "bakeSkinning": True, "deltas": deltas,
        },
        "frames": transition_frames, "meshes": metrics,
    }
