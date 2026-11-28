"""Image and sequence output utilities for Sublayer (PNG, JPG, multi-pass EXR).

Supports atomic writes and smart sequence upserting: when rerendering a
sub-range of frames into an existing sequence, only the targeted frames are
updated/created while all other frames in the sequence are preserved.
"""

from __future__ import annotations

import os
import re
import struct
import tempfile
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def _exr_attr(name: str, type_name: str, payload: bytes) -> bytes:
    return (
        name.encode("ascii")
        + b"\x00"
        + type_name.encode("ascii")
        + b"\x00"
        + struct.pack("<I", len(payload))
        + payload
    )


def write_exr(path: str | Path, width: int, height: int, channels: Dict[str, np.ndarray]) -> None:
    """Write a multi-channel OpenEXR 2.0 scanline image (FLOAT, ZIP-compressed).

    `channels` maps channel name (e.g. 'R', 'G', 'B', 'A', 'depth.Z', 'normal.X')
    to a 2D float32 numpy array of shape (height, width), top-to-bottom.
    """
    if not channels:
        raise ValueError("EXR requires at least one channel")
    w = int(width)
    h = int(height)
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid EXR dimensions: {w}x{h}")

    # OpenEXR requires channels sorted lexicographically by name.
    sorted_names = sorted(channels.keys())
    prepared = []
    for name in sorted_names:
        arr = np.asarray(channels[name], dtype=np.float32)
        if arr.shape != (h, w):
            raise ValueError(f"Channel '{name}' shape {arr.shape} does not match ({h}, {w})")
        prepared.append((name, np.ascontiguousarray(arr, dtype="<f4")))

    # Channel list attribute: (name\0, pixelType=2(FLOAT), pLinear=0, reserved=0, xSampling=1, ySampling=1)
    chlist_parts = []
    for name, _ in prepared:
        chlist_parts.append(name.encode("ascii") + b"\x00" + struct.pack("<IB3xII", 2, 0, 1, 1))
    chlist_parts.append(b"\x00")
    chlist_payload = b"".join(chlist_parts)

    box2i = struct.pack("<iiii", 0, 0, w - 1, h - 1)
    header = bytearray()
    header.extend(struct.pack("<II", 20000630, 2))  # Magic + Version 2 (scanline, single-part)
    header.extend(_exr_attr("channels", "chlist", chlist_payload))
    header.extend(_exr_attr("compression", "compression", struct.pack("<B", 3)))  # 3 = ZIP_COMPRESSION (16 scanlines)
    header.extend(_exr_attr("dataWindow", "box2i", box2i))
    header.extend(_exr_attr("displayWindow", "box2i", box2i))
    header.extend(_exr_attr("lineOrder", "lineOrder", struct.pack("<B", 0)))  # 0 = INCREASING_Y
    header.extend(_exr_attr("pixelAspectRatio", "float", struct.pack("<f", 1.0)))
    header.extend(_exr_attr("screenWindowCenter", "v2f", struct.pack("<ff", 0.0, 0.0)))
    header.extend(_exr_attr("screenWindowWidth", "float", struct.pack("<f", 1.0)))
    header.append(0)  # End of header

    # ZIP_COMPRESSION packs 16 scanlines per chunk, with predictor + byte-shuffle.
    block_lines = 16
    num_chunks = (h + block_lines - 1) // block_lines
    offset_table_pos = len(header)
    header.extend(b"\x00" * (8 * num_chunks))

    chunks_data = bytearray()
    offsets: List[int] = []
    base_offset = len(header)

    for y0 in range(0, h, block_lines):
        y1 = min(y0 + block_lines, h)
        # In each scanline block, channels are stored in sorted order, scanline-by-scanline.
        raw_block = bytearray()
        for y in range(y0, y1):
            for _, arr in prepared:
                raw_block.extend(arr[y].tobytes())
        raw_bytes = bytes(raw_block)
        # OpenEXR ZIP predictor: interleave even/odd bytes, then delta-encode.
        raw_u8 = np.frombuffer(raw_bytes, dtype=np.uint8)
        half = (len(raw_u8) + 1) // 2
        reordered = np.empty_like(raw_u8)
        reordered[:half] = raw_u8[0::2]
        reordered[half:] = raw_u8[1::2]
        # Delta encode
        pred = reordered.astype(np.int16)
        pred[1:] = (pred[1:] - pred[:-1] + 128) & 0xFF
        # Note: OpenEXR ZIP predictor uses (p[i] - p[i-1] + 128) % 256, with p[0] unchanged.
        pred[0] = reordered[0]
        compressed = zlib.compress(pred.astype(np.uint8).tobytes(), level=6)
        if len(compressed) >= len(raw_bytes):
            payload = raw_bytes
        else:
            payload = compressed

        offsets.append(base_offset + len(chunks_data))
        chunks_data.extend(struct.pack("<iI", y0, len(payload)))
        chunks_data.extend(payload)

    # Patch offset table
    for idx, off in enumerate(offsets):
        struct.pack_into("<Q", header, offset_table_pos + idx * 8, off)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=f".{target.stem}_", suffix=target.suffix, dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(header)
            f.write(chunks_data)
        os.replace(tmp_path, target)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def normals_from_depth(depth: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute view-space normal (X, Y, Z) fallback from a 2D depth buffer."""
    d = np.asarray(depth, dtype=np.float32)
    dy, dx = np.gradient(d)
    nx = -dx * 100.0
    ny = dy * 100.0
    nz = np.ones_like(d, dtype=np.float32)
    length = np.sqrt(nx * nx + ny * ny + nz * nz)
    length = np.maximum(length, 1e-6)
    return (nx / length).astype(np.float32), (ny / length).astype(np.float32), (nz / length).astype(np.float32)


def scan_existing_sequence(directory: str | Path, name: str, ext: str) -> Dict[int, str]:
    """Find existing frames matching `<name>.<digits>.<ext>` in `directory`."""
    d = Path(directory)
    if not d.is_dir():
        return {}
    pattern = re.compile(rf"^{re.escape(name)}\.(\d+)\.{re.escape(ext)}$", re.IGNORECASE)
    found: Dict[int, str] = {}
    for entry in d.iterdir():
        if entry.is_file():
            m = pattern.match(entry.name)
            if m:
                found[int(m.group(1))] = str(entry)
    return found


def compute_sequence_upsert_plan(
    directory: str | Path,
    name: str,
    ext: str,
    frame_start: int,
    frame_end: int,
    frame_step: int,
    padding: int,
    upsert_sequence: bool,
) -> Tuple[List[Tuple[int, str, bool]], List[int]]:
    """Plan which frames to write/update and which existing frames are preserved.

    Returns:
        (tasks, frames_preserved)
        where each task is (frame_num, target_path, is_update).
    """
    existing = scan_existing_sequence(directory, name, ext)
    target_frames = list(range(frame_start, frame_end + 1, max(1, frame_step)))
    target_set = set(target_frames)
    d = Path(directory)
    tasks: List[Tuple[int, str, bool]] = []
    for fnum in target_frames:
        fname = f"{name}.{fnum:0{padding}d}.{ext}"
        fpath = str(d / fname)
        is_update = fnum in existing
        if is_update and not upsert_sequence:
            continue
        tasks.append((fnum, fpath, is_update))
    preserved = sorted(f for f in existing.keys() if f not in target_set)
    return tasks, preserved
