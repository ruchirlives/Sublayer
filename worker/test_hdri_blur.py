import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class HdriBlurTests(unittest.TestCase):
    def test_primary_dome_survives_solo_override_of_upstream_primary(self):
        from pxr import Usd, UsdLux
        from usd_graph import apply_hdri

        path = '/Scene/OrchFlowHDRI'
        stage = Usd.Stage.CreateInMemory()
        apply_hdri(stage, {'intensity': 10}, {})
        apply_hdri(stage, {
            'enabled': True,
            'intensity': 1000,
            'textureDependencyId': 'new',
            'domes': [{'primPath': path, 'mode': 'override', 'enabled': False}],
        }, {'new': 'new.hdr'})

        dome = UsdLux.DomeLight.Get(stage, path)
        self.assertTrue(dome.GetPrim().IsActive())
        self.assertEqual(dome.GetIntensityAttr().Get(), 1000)
        self.assertEqual(dome.GetTextureFileAttr().Get().path, 'new.hdr')

    def test_radiance_accepts_128_byte_literals_and_blurs_the_dome_texture(self):
        import numpy as np
        from pxr import Usd, UsdLux
        from usd_graph import _read_radiance_hdr, apply_hdri

        header = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 8 +X 128\n"
        channel = bytes([128, *([16] * 64), *([240] * 64)])
        exponent = bytes([255, 132, 129, 132])
        row = bytes([2, 2, 0, 128]) + channel * 3 + exponent
        with tempfile.TemporaryDirectory() as directory, patch("tempfile.gettempdir", return_value=directory):
            source = Path(directory) / "environment.hdr"
            source.write_bytes(header + row * 8)
            decoded = _read_radiance_hdr(source)
            np.testing.assert_allclose(decoded[0, :, 0], [1.03125] * 64 + [15.03125] * 64)

            stage = Usd.Stage.CreateInMemory()
            apply_hdri(stage, {"textureDependencyId": "sky", "blur": 1}, {"sky": source.as_posix()})
            texture = UsdLux.DomeLight.Get(stage, "/Scene/OrchFlowHDRI").GetTextureFileAttr().Get().path
            self.assertNotEqual(Path(texture), source)
            blurred = _read_radiance_hdr(texture)
            self.assertGreater(blurred[0, 63, 0], decoded[0, 63, 0])
            self.assertLess(blurred[0, 64, 0], decoded[0, 64, 0])

            source.write_bytes(header + bytes([2, 2, 0, 128, 0]))
            with self.assertRaisesRegex(ValueError, "Invalid HDR RLE code: 0"):
                _read_radiance_hdr(source)

    def test_exr_blur_preserves_hdr_and_reuses_matching_texture(self):
        import numpy as np
        import OpenEXR
        from pxr import Usd, UsdLux
        from usd_graph import apply_hdri

        with tempfile.TemporaryDirectory() as directory, patch("tempfile.gettempdir", return_value=directory):
            source = Path(directory) / "environment.exr"
            rgb = np.zeros((64, 128, 3), dtype=np.float32)
            rgb[:, 32:96, :] = 8.0
            with OpenEXR.File({}, {"RGB": rgb}) as image:
                image.write(str(source))

            stage = Usd.Stage.CreateInMemory()
            files = {"environment": source.as_posix()}
            config = {"textureDependencyId": "environment"}
            apply_hdri(stage, config, files)
            texture = UsdLux.DomeLight.Get(stage, "/Scene/OrchFlowHDRI").GetTextureFileAttr()
            self.assertEqual(texture.Get().path, source.as_posix())

            apply_hdri(stage, {**config, "blur": 1.0}, files)
            blurred = texture.Get().path
            self.assertNotEqual(blurred, source.as_posix())
            with OpenEXR.File(blurred) as image:
                result = image.channels()["RGB"].pixels
            self.assertGreater(float(result.max()), 1.0)
            self.assertGreater(float(result[32, 31, 0]), 1.0)
            self.assertLess(float(result[32, 32, 0]), 7.0)

            apply_hdri(stage, {**config, "blur": 0.5}, files)
            self.assertNotEqual(texture.Get().path, blurred)
            apply_hdri(stage, {**config, "blur": 1.0}, files)
            self.assertEqual(texture.Get().path, blurred)
            apply_hdri(stage, config, files)
            self.assertEqual(texture.Get().path, source.as_posix())
