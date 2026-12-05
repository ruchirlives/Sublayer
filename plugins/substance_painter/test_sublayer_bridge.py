import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import sublayer_bridge as bridge


class TextureExportTests(unittest.TestCase):
    def test_wrong_project_is_rejected_before_export(self):
        project = SimpleNamespace(is_open=lambda: True, file_path=lambda: "clothes.spp")
        with tempfile.TemporaryDirectory() as folder, patch.object(bridge, "sp_project", project):
            destination = Path(folder) / "not-created"
            with self.assertRaisesRegex(ValueError, "Open this node's linked .spp"):
                bridge._handle_export_textures({
                    "exportDir": str(destination),
                    "expectedProjectPath": "makeup.spp",
                    "nodeId": "makeup",
                })
            self.assertFalse(destination.exists())

    def test_scoped_exports_keep_other_nodes_and_previous_revisions(self):
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder)
            active = destination / "makeup.spp"
            project = SimpleNamespace(is_open=lambda: True, file_path=lambda: str(active))

            def export(config):
                pattern = config["exportPresets"][0]["maps"][0]["fileName"]
                filename = pattern.replace("$textureSet", "Default").replace("(.$udim)", "") + ".png"
                texture = destination / filename
                texture.write_text(active.name, encoding="utf-8")
                return SimpleNamespace(status="success", textures={("Default", ""): [str(texture)]})

            exporter = SimpleNamespace(
                ExportStatus=SimpleNamespace(Success="success"),
                export_project_textures=export,
            )
            texture_sets = SimpleNamespace(all_texture_sets=lambda: [])
            with (
                patch.object(bridge, "sp_project", project),
                patch.object(bridge, "sp_export", exporter),
                patch.object(bridge, "sp_textureset", texture_sets),
            ):
                first = bridge._handle_export_textures({
                    "exportDir": folder, "expectedProjectPath": str(active), "nodeId": "makeup",
                })
                active = destination / "clothes.spp"
                second = bridge._handle_export_textures({
                    "exportDir": folder, "expectedProjectPath": str(active), "nodeId": "clothes",
                })
                third = bridge._handle_export_textures({
                    "exportDir": folder, "expectedProjectPath": str(active), "nodeId": "clothes",
                })

            self.assertNotEqual(first["manifestPath"], second["manifestPath"])
            self.assertEqual(second["manifestPath"], third["manifestPath"])
            files = [Path(result["manifest"]["exportedFiles"][0]) for result in (first, second, third)]
            self.assertEqual(len(set(files)), 3)
            self.assertEqual([path.read_text(encoding="utf-8") for path in files], [
                "makeup.spp", "clothes.spp", "clothes.spp",
            ])
