import tempfile
import unittest
from pathlib import Path
import numpy as np

from output_writer import (
    compute_sequence_upsert_plan,
    normals_from_depth,
    scan_existing_sequence,
    write_exr,
)


class OutputWriterTests(unittest.TestCase):
    def test_write_exr_multipass_creates_valid_exr_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "shot.0001.exr"
            h, w = 32, 48
            depth = np.linspace(0.1, 1.0, h * w, dtype=np.float32).reshape((h, w))
            nx, ny, nz = normals_from_depth(depth)
            channels = {
                "R": np.full((h, w), 0.5, dtype=np.float32),
                "G": np.full((h, w), 0.25, dtype=np.float32),
                "B": np.full((h, w), 0.75, dtype=np.float32),
                "A": np.ones((h, w), dtype=np.float32),
                "depth.Z": depth,
                "normal.X": nx,
                "normal.Y": ny,
                "normal.Z": nz,
            }
            write_exr(out, w, h, channels)
            self.assertTrue(out.exists())
            data = out.read_bytes()
            # OpenEXR magic number 20000630 little-endian = 76 2f 31 01
            self.assertEqual(data[:4], b"\x76\x2f\x31\x01")
            self.assertIn(b"depth.Z\x00", data)
            self.assertIn(b"normal.X\x00", data)

    def test_sequence_upsert_preserves_untouched_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for f in (1, 2, 3, 4, 5):
                (d / f"beauty.{f:04d}.png").write_bytes(b"old")
            existing = scan_existing_sequence(d, "beauty", "png")
            self.assertEqual(sorted(existing.keys()), [1, 2, 3, 4, 5])

            tasks, preserved = compute_sequence_upsert_plan(
                d, "beauty", "png", frame_start=2, frame_end=4, frame_step=1, padding=4, upsert_sequence=True
            )
            self.assertEqual([t[0] for t in tasks], [2, 3, 4])
            self.assertTrue(all(t[2] for t in tasks))  # all 3 are updates
            self.assertEqual(preserved, [1, 5])

            # If upsert_sequence is False, existing frames in range are skipped
            tasks_no_upsert, preserved_no_upsert = compute_sequence_upsert_plan(
                d, "beauty", "png", frame_start=2, frame_end=6, frame_step=1, padding=4, upsert_sequence=False
            )
            self.assertEqual([t[0] for t in tasks_no_upsert], [6])
            self.assertEqual(preserved_no_upsert, [1])


if __name__ == "__main__":
    unittest.main()
