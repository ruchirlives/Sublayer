"""Serializable fitted anatomy and rest-cage data for a Cache Edit project node.

Only numeric arrays and JSON metadata are decoded; no Python objects or
external cache files are created.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import zipfile
from dataclasses import fields
import numpy as np

VERSION = 1


def fingerprint(atlas, path, offset, scale):
    digest = hashlib.sha256()
    source = []
    if path:
        paths = {os.path.abspath(path)}
        if os.path.splitext(path)[1].lower() in (".usd", ".usda", ".usdc"):
            from pxr import Usd
            stage = Usd.Stage.Open(path)
            if stage:
                paths.update(layer.realPath for layer in stage.GetUsedLayers() if layer.realPath)
        for item in sorted(paths):
            stat = os.stat(item)
            source.append((item, stat.st_size, stat.st_mtime_ns))
    digest.update(json.dumps([VERSION, source, list(offset), list(scale), bool(atlas.is_body)]).encode())
    # Topology and rig pose are strict. Floating-point skin/atlas arrays
    # are compared against their persisted values below with a tiny tolerance
    # for subtraction of a saved sculpt layer.
    triangles = np.ascontiguousarray(atlas.triangles, dtype=np.int32)
    digest.update(str(triangles.shape).encode())
    digest.update(triangles.tobytes())
    for name, matrix in sorted((atlas.joint_frames or {}).items()):
        digest.update(str(name).encode())
        digest.update(np.asarray(matrix, dtype=np.float64).tobytes())
    return digest.hexdigest()


_ATLAS_FIELDS = ("rest", "normals", "regions", "compartments", "axes", "depth",
                 "protection", "attachment_weights", "cartilage", "bone", "neck_fat",
                 "ligament", "nasal_bone", "fat_pads")


def encode(tissue, key):
    arrays = {}
    for name in _ATLAS_FIELDS:
        value = getattr(tissue.atlas, name, None)
        if value is not None:
            arrays[f"atlas_{name}"] = np.asarray(value)
    bodies = []
    for i, body in enumerate(tissue.ecorche_bodies):
        props = {}
        for field in fields(body):
            name = field.name
            value = getattr(body, name)
            if name == "verts" and body.rest_verts is not None:
                value = body.rest_verts
            if name == "rest_verts":
                props[name] = body.rest_verts is not None
                continue
            if name == "muscle_scale":
                value = 1.0
            if isinstance(value, np.ndarray):
                ref = f"body_{i}_{name}"
                arrays[ref] = value
                props[name] = {"array": ref}
            else:
                props[name] = value.item() if isinstance(value, np.generic) else value
        bodies.append(props)
    cage = {}
    for name, value in tissue.cage.items():
        if isinstance(value, np.ndarray):
            ref = f"cage_{name}"
            arrays[ref] = value
            cage[name] = {"array": ref}
        else:
            cage[name] = value.item() if isinstance(value, np.generic) else value
    if tissue.ecorche_fat_depth is not None:
        arrays["fat_depth"] = tissue.ecorche_fat_depth
    arrays["metadata"] = np.frombuffer(json.dumps({"bodies": bodies, "cage": cage}).encode(), dtype=np.uint8)
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    payload = stream.getvalue()
    return {"version": VERSION, "fingerprint": key, "payload": base64.b64encode(payload).decode("ascii")}


def decode(record, key, atlas):
    vertex_count = len(atlas.rest)
    if not isinstance(record, dict) or record.get("version") != VERSION or record.get("fingerprint") != key:
        return None
    from ecorche_scene import EcorcheBody
    try:
        raw = base64.b64decode(record["payload"], validate=True)
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            if sum(info.file_size for info in archive.infolist()) > 768 * 1024 * 1024:
                raise ValueError("Anatomy fit exceeds array size limit")
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            for name in _ATLAS_FIELDS:
                current = getattr(atlas, name, None)
                stored = f"atlas_{name}"
                if (current is None) != (stored not in data):
                    return None
                if current is not None:
                    previous = data[stored]
                    tolerance = 2e-5 if name in ("rest", "depth") else 2e-4
                    if previous.shape != current.shape or not np.allclose(previous, current, atol=tolerance, rtol=0):
                        return None
            metadata = json.loads(data["metadata"].tobytes())
            def unpack(props):
                result = {}
                for name, value in props.items():
                    if isinstance(value, dict) and "array" in value:
                        array = data[value["array"]].copy()
                        if array.dtype.kind not in "biuf" or not np.isfinite(array).all():
                            raise ValueError("Invalid fit array")
                        result[name] = array
                    else:
                        result[name] = value
                return result
            bodies = []
            for item in metadata["bodies"]:
                props = unpack(item)
                had_rest = props.pop("rest_verts")
                verts = props["verts"]
                tris = props["tris"]
                if verts.ndim != 2 or verts.shape[1] != 3 or tris.ndim != 2 or tris.shape[1] != 3:
                    raise ValueError("Invalid fitted surface shape")
                if tris.dtype.kind not in "iu" or (len(tris) and (tris.min() < 0 or tris.max() >= len(verts))):
                    raise ValueError("Invalid fitted surface indices")
                tets = props.get("tets")
                if tets is not None and (tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in "iu" or
                        (len(tets) and (tets.min() < 0 or tets.max() >= len(verts)))):
                    raise ValueError("Invalid fitted tetrahedra")
                props["rest_verts"] = verts.copy() if had_rest else None
                bodies.append(EcorcheBody(**props))
            cage = unpack(metadata["cage"])
            points, tets = cage["cage_verts"], cage["cage_tets"]
            if points.ndim != 2 or points.shape[1] != 3 or tets.ndim != 2 or tets.shape[1] != 4:
                raise ValueError("Invalid cage shape")
            if tets.dtype.kind not in "iu" or not len(tets) or tets.min() < 0 or tets.max() >= len(points):
                raise ValueError("Invalid cage indices")
            binding, bary = cage["skin_tet_v"], cage["skin_bary"]
            if binding.shape != (vertex_count, 4) or bary.shape != binding.shape or binding.dtype.kind not in "iu":
                raise ValueError("Invalid skin binding")
            if binding.min() < 0 or binding.max() >= len(points):
                raise ValueError("Invalid skin binding indices")
            nearest = cage["nearest_skin"]
            if nearest.shape != (len(points),) or nearest.dtype.kind not in "iu" or nearest.min() < 0 or nearest.max() >= vertex_count:
                raise ValueError("Invalid cage skin correspondence")
            for name in ("pinned", "cage_ligament_w", "norm_depth"):
                if cage[name].shape != (len(points),):
                    raise ValueError("Invalid cage field")
            for name in ("bone_p", "bone_n"):
                if cage[name].shape != points.shape:
                    raise ValueError("Invalid cage contact field")
            for name in ("tet_fat_w", "tet_superficial"):
                if cage[name].shape != (len(tets),):
                    raise ValueError("Invalid tetrahedral field")
            if cage.get("is_conforming"):
                n = cage["n_proxy"]
                if not isinstance(n, int) or len(points) != 2*n or binding.max() >= n:
                    raise ValueError("Invalid conforming cage")
                for name in ("proxy_depth", "fat_seed_depth", "fat_base_depth", "signed_fascia_depth"):
                    if cage[name].shape != (n,):
                        raise ValueError("Invalid column field")
                if cage["proxy_normals"].shape != (n, 3):
                    raise ValueError("Invalid proxy normals")
                for optional in ("skin_membrane_source", "live_ligament_w"):
                    if optional in cage and cage[optional].shape != (n,):
                        raise ValueError("Invalid proxy field")
                if "skin_membrane_rest" in cage and cage["skin_membrane_rest"].shape != (n, 3):
                    raise ValueError("Invalid skin membrane field")
                if "cage_pad_id" in cage and cage["cage_pad_id"].shape != (2*n,):
                    raise ValueError("Invalid pad membership")
                faces = cage["proxy_tris"]
                if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= n:
                    raise ValueError("Invalid proxy triangles")
                clusters = cage["vert_to_cluster"]
                if clusters.shape != (vertex_count,) or clusters.dtype.kind not in "iu" or clusters.min() < 0 or clusters.max() >= n:
                    raise ValueError("Invalid proxy correspondence")
            fat = data["fat_depth"].copy() if "fat_depth" in data else None
            if fat is not None and (fat.shape != (vertex_count,) or not np.isfinite(fat).all()):
                raise ValueError("Invalid fitted fat clearance")
            return bodies, cage, fat
    except (ValueError, KeyError, TypeError, OSError, zipfile.BadZipFile, EOFError, AttributeError, IndexError):
        return None
