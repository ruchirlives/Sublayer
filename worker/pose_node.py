"""Branch-local UsdSkel animation/pose mappings; never bakes mesh points."""
import hashlib
import math
from pxr import Gf, Sdf, Usd, UsdSkel, Vt


def _find_body_dna_source(skel_prim):
    if not skel_prim or not skel_prim.IsValid():
        return None
    ancestors = []
    p = skel_prim
    while p and p.IsValid() and not p.IsPseudoRoot():
        ancestors.append(p)
        p = p.GetParent()
    # Prefer explicit bodyDnaSource anywhere along the ancestor chain first
    for key in ('sublayer:bodyDnaSource', 'sublayer:dnaSource'):
        for prim in ancestors:
            val = prim.GetCustomDataByKey(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    # Fallback: check sibling/descendant prims under the enclosing SkelRoot (e.g. after Character / Restructure / linked project)
    skel_root = next((a for a in ancestors if a.IsA(UsdSkel.Root)), None)
    if skel_root is not None:
        for prim in Usd.PrimRange(skel_root):
            val = prim.GetCustomDataByKey('sublayer:bodyDnaSource')
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _find_head_dna_source(skel_prim):
    if not skel_prim or not skel_prim.IsValid():
        return None
    ancestors = []
    p = skel_prim
    while p and p.IsValid() and not p.IsPseudoRoot():
        ancestors.append(p)
        p = p.GetParent()
    for key in ('sublayer:headDnaSource', 'sublayer:dnaSource'):
        for prim in ancestors:
            val = prim.GetCustomDataByKey(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    skel_root = next((a for a in ancestors if a.IsA(UsdSkel.Root)), None)
    if skel_root is not None:
        for prim in Usd.PrimRange(skel_root):
            for key in ('sublayer:headDnaSource', 'sublayer:dnaSource'):
                val = prim.GetCustomDataByKey(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
    return None


def _write_pose_trs(output, authored, skel_prim=None, matched_names=None, facial_controls=None):
    translations = []
    rotations = []
    scales = []
    for j in authored:
        q = j['rotation']
        ro = j['rotationOffset']
        if ro[0] or ro[1] or ro[2]:
            base = Gf.Rotation(Gf.Quatd(q[0], Gf.Vec3d(*q[1:])))
            offset = (
                Gf.Rotation(Gf.Vec3d(1, 0, 0), ro[0])
                * Gf.Rotation(Gf.Vec3d(0, 1, 0), ro[1])
                * Gf.Rotation(Gf.Vec3d(0, 0, 1), ro[2])
            )
            qd = (offset * base).GetQuat()
            im = qd.GetImaginary()
            rotations.append(Gf.Quatf(float(qd.GetReal()), float(im[0]), float(im[1]), float(im[2])))
        else:
            rotations.append(Gf.Quatf(float(q[0]), float(q[1]), float(q[2]), float(q[3])))
        t = j['translation']
        to = j['translationOffset']
        translations.append(Gf.Vec3f(float(t[0] + to[0]), float(t[1] + to[1]), float(t[2] + to[2])))
        s = j['scale']
        scales.append(Gf.Vec3h(float(s[0]), float(s[1]), float(s[2])))

    if skel_prim is not None and matched_names:
        dna_path = _find_body_dna_source(skel_prim)
        if dna_path:
            from metahuman_riglogic import get_body_riglogic_solver
            solver = get_body_riglogic_solver(dna_path)
            if solver is not None:
                local_mats = [
                    UsdSkel.MakeTransform(t, q, s)
                    for t, q, s in zip(translations, rotations, scales)
                ]
                updates = solver.evaluate(matched_names, local_mats)
                for idx, mat in updates.items():
                    decomposed = UsdSkel.DecomposeTransform(mat)
                    if decomposed is not None:
                        dt, dq, ds = decomposed
                        translations[idx] = Gf.Vec3f(float(dt[0]), float(dt[1]), float(dt[2]))
                        im = dq.GetImaginary()
                        rotations[idx] = Gf.Quatf(float(dq.GetReal()), float(im[0]), float(im[1]), float(im[2]))
                        scales[idx] = Gf.Vec3h(float(ds[0]), float(ds[1]), float(ds[2]))

        if isinstance(facial_controls, dict):
            head_dna = _find_head_dna_source(skel_prim)
            if head_dna:
                from metahuman_riglogic import get_facial_riglogic_solver
                f_solver = get_facial_riglogic_solver(head_dna)
                if f_solver is not None:
                    f_updates, bs_map = f_solver.evaluate(matched_names, facial_controls)
                    for idx, mat in f_updates.items():
                        if 0 <= idx < len(translations):
                            decomposed = UsdSkel.DecomposeTransform(mat)
                            if decomposed is not None:
                                dt, dq, ds = decomposed
                                translations[idx] = Gf.Vec3f(float(dt[0]), float(dt[1]), float(dt[2]))
                                im = dq.GetImaginary()
                                rotations[idx] = Gf.Quatf(float(dq.GetReal()), float(im[0]), float(im[1]), float(im[2]))
                                scales[idx] = Gf.Vec3h(float(ds[0]), float(ds[1]), float(ds[2]))
                    if bs_map:
                        existing_bs = list(output.GetBlendShapesAttr().Get() or [])
                        if existing_bs:
                            merged_names = list(existing_bs)
                            seen_bs = set(existing_bs)
                            for k in bs_map:
                                if k not in seen_bs:
                                    merged_names.append(k)
                                    seen_bs.add(k)
                            old_weights = list(output.GetBlendShapeWeightsAttr().Get() or [])
                            weights_out = [
                                float(bs_map[k]) if k in bs_map else (float(old_weights[i]) if i < len(old_weights) else 0.0)
                                for i, k in enumerate(merged_names)
                            ]
                            output.CreateBlendShapesAttr().Set(merged_names)
                            output.CreateBlendShapeWeightsAttr().Set(Vt.FloatArray(weights_out))
                        else:
                            names_out = list(bs_map.keys())
                            weights_out = [float(bs_map[k]) for k in names_out]
                            output.CreateBlendShapesAttr().Set(names_out)
                            output.CreateBlendShapeWeightsAttr().Set(Vt.FloatArray(weights_out))

    output.CreateTranslationsAttr().Set(Vt.Vec3fArray(translations))
    rot_attr = output.CreateRotationsAttr()
    rot_arr = Vt.QuatfArray(rotations)
    rot_attr.Clear()
    rot_attr.Set(rot_arr)
    rot_attr.Set(rot_arr, Usd.TimeCode(0.0))
    rot_attr.Set(rot_arr, Usd.TimeCode(1e-4))
    output.CreateScalesAttr().Set(Vt.Vec3hArray(scales))
    return True


def apply_body_riglogic_to_anim(output, skel_prim, frame=0.0):
    """Evaluate cached Body RigLogic during interactive live-pose drags."""
    dna_path = _find_body_dna_source(skel_prim)
    if not dna_path:
        return False
    from metahuman_riglogic import get_body_riglogic_solver
    solver = get_body_riglogic_solver(dna_path)
    if solver is None:
        return False
    joints = list(output.GetJointsAttr().Get() or [])
    translations = list(output.GetTranslationsAttr().Get() or [])
    rot_attr = output.GetRotationsAttr()
    rotations = list(rot_attr.Get(Usd.TimeCode(frame)) or rot_attr.Get() or [])
    scales = list(output.GetScalesAttr().Get() or [])
    n = min(len(joints), len(translations), len(rotations), len(scales))
    if n == 0:
        return False
    local_mats = [
        UsdSkel.MakeTransform(translations[i], rotations[i], scales[i])
        for i in range(n)
    ]
    updates = solver.evaluate(joints[:n], local_mats)
    if not updates:
        return False
    for idx, mat in updates.items():
        if 0 <= idx < n:
            decomposed = UsdSkel.DecomposeTransform(mat)
            if decomposed is not None:
                dt, dq, ds = decomposed
                translations[idx] = Gf.Vec3f(float(dt[0]), float(dt[1]), float(dt[2]))
                im = dq.GetImaginary()
                rotations[idx] = Gf.Quatf(float(dq.GetReal()), float(im[0]), float(im[1]), float(im[2]))
                scales[idx] = Gf.Vec3h(float(ds[0]), float(ds[1]), float(ds[2]))
    output.CreateTranslationsAttr().Set(Vt.Vec3fArray(translations))
    rot_arr = Vt.QuatfArray(rotations)
    rot_attr.Clear()
    rot_attr.Set(rot_arr)
    rot_attr.Set(rot_arr, Usd.TimeCode(frame))
    rot_attr.Set(rot_arr, Usd.TimeCode(frame + 1e-4))
    output.CreateScalesAttr().Set(Vt.Vec3hArray(scales))
    return True


def _match_authored_joints(authored, target_names):
    target_set = set(target_names)
    leaf_to_target = {}
    for tn in target_names:
        leaf = tn.rsplit('/', 1)[-1]
        if leaf not in leaf_to_target:
            leaf_to_target[leaf] = tn
    matched_names = []
    matched_joints = []
    used = set()
    for j in authored:
        name = j['name']
        target_name = None
        if name in target_set:
            target_name = name
        else:
            leaf = name.rsplit('/', 1)[-1]
            cand = leaf_to_target.get(leaf)
            if cand is not None:
                target_name = cand
        if target_name is not None and target_name not in used:
            used.add(target_name)
            matched_names.append(target_name)
            matched_joints.append(j)
    return matched_names, matched_joints


def update_live_pose(node, targets):
    cfg = node.get('pose') or {}
    entries = {e['id']: e for e in cfg.get('entries', [])}
    active = [
        (row['id'], row.get('entryId'), row.get('skeletonPath'))
        for row in cfg.get('mappings', [])
        if row.get('enabled', True) and row.get('entryId')
    ]
    if len(active) != len(targets):
        return False
    for (row_id, entry_id, skel_path), (t_row_id, t_entry_id, t_skel_path, output) in zip(active, targets):
        if row_id != t_row_id or entry_id != t_entry_id or skel_path != t_skel_path:
            return False
        entry = entries.get(entry_id)
        authored = entry.get('joints') if entry else None
        if not authored:
            return False
        skel_prim = output.GetPrim().GetStage().GetPrimAtPath(t_skel_path)
        target_names = list(UsdSkel.Skeleton(skel_prim).GetJointsAttr().Get() or []) if skel_prim and skel_prim.IsValid() else [j['name'] for j in authored]
        matched_names, matched_joints = _match_authored_joints(authored, target_names)
        if not matched_joints:
            return False
        output.CreateJointsAttr(matched_names)
        if not _write_pose_trs(
            output,
            matched_joints,
            skel_prim=skel_prim,
            matched_names=matched_names,
            facial_controls=entry.get('facialControls'),
        ):
            return False
        if skel_prim and skel_prim.IsValid():
            rel = UsdSkel.BindingAPI(skel_prim).GetAnimationSourceRel()
            if rel:
                rel.ClearTargets(False)
                rel.SetTargets([output.GetPath()])
    return True


def apply_pose(stage, node, files, keepalive, reload=False, live_poses=None):
    cfg = node.get('pose') or {}
    entries = {e['id']: e for e in cfg.get('entries', [])}
    seen = set()
    for row in cfg.get('mappings', []):
        if not row.get('enabled', True) or not row.get('entryId'):
            continue
        entry = entries.get(row['entryId'])
        if not entry:
            raise ValueError('Pose mapping refers to a missing library entry')
        target = stage.GetPrimAtPath(row['skeletonPath'])
        if not target or not target.IsA(UsdSkel.Skeleton) or target.IsInstanceProxy():
            raise ValueError('Pose target must be an existing, editable Skeleton: ' + row['skeletonPath'])
        if row['skeletonPath'] in seen:
            raise ValueError('Pose contains multiple active mappings for the same skeleton')
        seen.add(row['skeletonPath'])
        # Ensure the skeleton has a UsdSkel.Root ancestor so Storm, Aurora, and RTX
        # UsdSkel.Cache discover its skinning bindings (e.g. imported .sublayer MetaHumans).
        has_skel_root = False
        anc = target.GetParent()
        while anc and anc.IsValid() and not anc.IsPseudoRoot():
            if anc.IsA(UsdSkel.Root):
                has_skel_root = True
                break
            anc = anc.GetParent()
        if not has_skel_root:
            parent_prim = target.GetParent()
            if parent_prim and parent_prim.IsValid() and not parent_prim.IsPseudoRoot():
                UsdSkel.Root.Define(stage, parent_prim.GetPath())
        if entry.get('bvh') is not None:
            from bvh_pose import author_retarget
            settings = row.get('retarget')
            if not settings:
                continue
            animation = UsdSkel.Animation.Get(stage, entry['animationPath'])
            if not animation:
                raise ValueError('BVH animation is missing. Scan the connected Source inputs again.')
            name = hashlib.sha256((node['id'] + ':' + row['id']).encode()).hexdigest()[:20]
            path = str(target.GetPath()) + '/_OrchFlowPose_' + name
            if stage.GetPrimAtPath(path):
                raise ValueError('Pose generated namespace collides with an existing prim')
            output = UsdSkel.Animation.Define(stage, path)
            solver = None
            dna_path = _find_body_dna_source(target)
            if dna_path:
                from metahuman_riglogic import get_body_riglogic_solver
                solver = get_body_riglogic_solver(dna_path)
            author_retarget(stage, output, target, animation, entry, settings, solver)
            UsdSkel.BindingAPI.Apply(target).CreateAnimationSourceRel().SetTargets([output.GetPath()])
            continue
        authored = entry.get('joints')
        if authored:
            target_names = list(UsdSkel.Skeleton(target).GetJointsAttr().Get() or [])
            matched_names, matched_joints = _match_authored_joints(authored, target_names)
            if not matched_joints:
                raise ValueError('Authored pose joint order changed or has no matching joint names for skeleton: ' + row['skeletonPath'])
            path = str(target.GetPath()) + '/_OrchFlowPose_' + hashlib.sha256((node['id'] + ':' + row['id']).encode()).hexdigest()[:20]
            output = UsdSkel.Animation.Define(stage, path)
            output.CreateJointsAttr(matched_names)
            if entry.get('blendShapes'):
                output.CreateBlendShapesAttr(entry['blendShapes'])
                output.CreateBlendShapeWeightsAttr(entry['blendShapeWeights'])
            if not _write_pose_trs(
                output,
                matched_joints,
                skel_prim=target,
                matched_names=matched_names,
                facial_controls=entry.get('facialControls'),
            ):
                raise ValueError('Cannot author pose transforms')
            UsdSkel.BindingAPI.Apply(target).CreateAnimationSourceRel().SetTargets([output.GetPath()])
            if live_poses is not None:
                live_poses.setdefault(node['id'], []).append((row['id'], row.get('entryId'), row.get('skeletonPath'), output))
            continue
        source = stage
        if entry.get('dependencyId'):
            path = files.get(entry['dependencyId'])
            if not path:
                raise ValueError('Pose animation dependency is missing')
            source = Usd.Stage.Open(path)
            if not source:
                raise ValueError('Cannot open Pose animation asset: ' + path)
            source.Reload()
            keepalive.append(source)
        anim = UsdSkel.Animation(source.GetPrimAtPath(entry['animationPath']))
        if not anim:
            raise ValueError('Pose source must be a SkelAnimation: ' + entry['animationPath'])
        joints = list(anim.GetJointsAttr().Get() or [])
        target_joints = set(UsdSkel.Skeleton(target).GetJointsAttr().Get() or [])
        if not joints or len(set(joints)) != len(joints) or not set(joints).issubset(target_joints):
            raise ValueError('Pose joint names do not match the target skeleton; retargeting is required')
        mode = entry.get('mode')
        frame = float(entry.get('poseTime', 0))
        if mode not in ('clip', 'pose') or not math.isfinite(frame):
            raise ValueError('Invalid Pose mode or sample frame')
        name = hashlib.sha256((node['id'] + ':' + row['id']).encode()).hexdigest()[:20]
        path = str(target.GetPath()) + '/_OrchFlowPose_' + name
        if stage.GetPrimAtPath(path):
            raise ValueError('Pose generated namespace collides with an existing prim')
        if mode == 'clip':
            scale = stage.GetTimeCodesPerSecond() / source.GetTimeCodesPerSecond()
            import usd_graph
            aligned_prim, created_new = usd_graph.align_animation_to_skeleton(
                stage,
                anim.GetPrim(),
                target,
                path,
                mode='clip',
                source_stage=source,
                time_scale=scale if source != stage else 1.0,
                only_if_transform_needed=True,
            )
            if not created_new:
                output = UsdSkel.Animation.Define(stage, path)
                if source == stage:
                    # Internal references avoid a root-layer self-reference cycle.
                    output.GetPrim().GetReferences().AddInternalReference(anim.GetPath())
                else:
                    output.GetPrim().GetReferences().AddReference(source.GetRootLayer().identifier, anim.GetPath(), Sdf.LayerOffset(0, scale))
                target_path = output.GetPath()
            else:
                target_path = aligned_prim.GetPath()
            if source != stage:
                stage.SetStartTimeCode(min(stage.GetStartTimeCode(), source.GetStartTimeCode() * scale))
                stage.SetEndTimeCode(max(stage.GetEndTimeCode(), source.GetEndTimeCode() * scale))
        else:
            import usd_graph
            aligned_prim, _ = usd_graph.align_animation_to_skeleton(
                stage,
                anim.GetPrim(),
                target,
                path,
                mode='pose',
                pose_time=frame,
                source_stage=source,
            )
            target_path = aligned_prim.GetPath()
        UsdSkel.BindingAPI.Apply(target).CreateAnimationSourceRel().SetTargets([target_path])
