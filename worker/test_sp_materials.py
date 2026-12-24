import unittest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from sp_materials import build_sp_material_layer


class SubstancePainterMaterialsTest(unittest.TestCase):
    def test_extract_pbr_maps_from_usdz_for_painter(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from pxr import UsdUtils
        from sp_materials import _write_grayscale_png, extract_stage_pbr_maps

        with tempfile.TemporaryDirectory() as folder, patch("tempfile.gettempdir", return_value=folder):
            root = Path(folder)
            texture = root / "albedo.png"
            _write_grayscale_png(texture, 2, 2, bytes([187, 85, 23, 0]))
            stage = self.make_textured_stage(["Body"])
            image = UsdShade.Shader.Get(stage, "/Scene/Looks/Armor/PreviewImage")
            image.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./albedo.png"))
            source = root / "source.usda"
            stage.GetRootLayer().Export(source.as_posix())
            package = root / "source.usdz"
            self.assertTrue(UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(source.as_posix()), package.as_posix()))
            packaged_stage = Usd.Stage.Open(package.as_posix())
            before = package.read_bytes()
            maps = extract_stage_pbr_maps(packaged_stage)
            exported = Path(maps["Armor"]["baseColor"])
            self.assertEqual(exported.read_bytes(), texture.read_bytes())
            self.assertEqual(extract_stage_pbr_maps(packaged_stage), maps)
            self.assertEqual(package.read_bytes(), before)

    def compose_layer(self, upstream, result):
        edit_layer = Sdf.Layer.CreateAnonymous("sp_edit.usda")
        self.assertTrue(edit_layer.ImportFromString(result["layer"]))
        composed = Usd.Stage.Open(edit_layer)
        handoff = composed.GetPrimAtPath("/Handoff")
        handoff.GetReferences().AddReference(upstream.GetRootLayer().identifier, "/Scene")
        return composed

    def bound_material(self, stage, path):
        material, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path)).ComputeBoundMaterial()
        self.assertTrue(material)
        return material

    def make_textured_stage(self, mesh_names):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(stage, "/Scene")
        material = UsdShade.Material.Define(stage, "/Scene/Looks/Armor")
        stray = UsdShade.Shader.Define(stage, "/Scene/Looks/Armor/AA_UnusedReader")
        stray.CreateIdAttr("UsdPrimvarReader_float2")
        stray.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("unused")

        preview = UsdShade.Shader.Define(stage, "/Scene/Looks/Armor/Preview")
        preview.CreateIdAttr("UsdPreviewSurface")
        material.CreateSurfaceOutput().ConnectToSource(
            preview.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        )
        preview_reader = UsdShade.Shader.Define(stage, "/Scene/Looks/Armor/PreviewReader")
        preview_reader.CreateIdAttr("UsdPrimvarReader_float2")
        preview_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("UVMap")
        preview_image = UsdShade.Shader.Define(stage, "/Scene/Looks/Armor/PreviewImage")
        preview_image.CreateIdAttr("UsdUVTexture")
        preview_image.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            preview_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        )
        preview.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            preview_image.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        )

        mtlx = UsdShade.Shader.Define(stage, "/Scene/Looks/Armor/StandardSurface")
        mtlx.CreateIdAttr("ND_standard_surface_surfaceshader")
        material.CreateSurfaceOutput("mtlx").ConnectToSource(
            mtlx.CreateOutput("out", Sdf.ValueTypeNames.Token)
        )
        graph = UsdShade.NodeGraph.Define(stage, "/Scene/Looks/Armor/Textures")
        uv_name = graph.CreateInput("uvName", Sdf.ValueTypeNames.String)
        uv_name.Set("map1")
        mtlx_reader = UsdShade.Shader.Define(stage, "/Scene/Looks/Armor/Textures/Reader")
        mtlx_reader.CreateIdAttr("ND_geompropvalue_vector2")
        mtlx_reader.CreateInput("geomprop", Sdf.ValueTypeNames.String).ConnectToSource(uv_name)
        mtlx_image = UsdShade.Shader.Define(stage, "/Scene/Looks/Armor/Textures/Image")
        mtlx_image.CreateIdAttr("ND_image_color3")
        mtlx_image.CreateInput("texcoord", Sdf.ValueTypeNames.Float2).ConnectToSource(
            mtlx_reader.CreateOutput("out", Sdf.ValueTypeNames.Float2)
        )
        color = graph.CreateOutput("color", Sdf.ValueTypeNames.Color3f)
        color.ConnectToSource(mtlx_image.CreateOutput("out", Sdf.ValueTypeNames.Color3f))
        mtlx.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).ConnectToSource(color)

        for name in mesh_names:
            mesh = UsdGeom.Mesh.Define(stage, f"/Scene/{name}")
            primvars = UsdGeom.PrimvarsAPI(mesh)
            for uv in ("map1", "UVMap"):
                primvars.CreatePrimvar(uv, Sdf.ValueTypeNames.TexCoord2fArray).Set([Gf.Vec2f(0, 0)])
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        return stage

    def assert_texture_mapping(self, material, expected_path, mtlx_uv, preview_uv):
        for context, color_input, uv_input, name_input, expected_uv in (
            ("mtlx", "base_color", "texcoord", "geomprop", mtlx_uv),
            ("", "diffuseColor", "st", "varname", preview_uv),
        ):
            with self.subTest(context=context, texture=expected_path):
                surface, _, _ = material.ComputeSurfaceSource(context)
                image, _, _ = surface.GetInput(color_input).GetConnectedSource()
                self.assertEqual(image.GetInput("file").Get().path, expected_path)
                reader, _, _ = image.GetInput(uv_input).GetConnectedSource()
                self.assertEqual(reader.GetInput(name_input).Get(), expected_uv)

    def test_build_sp_material_layer_matches_material_and_authors_dual_context(self):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(stage, "/Scene")
        mesh = UsdGeom.Mesh.Define(stage, "/Scene/Hero")
        mesh.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])

        old_mat = UsdShade.Material.Define(stage, "/Scene/Looks/Armor")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(old_mat)

        manifest = {
            "schema": "sublayer.sp.manifest.v1",
            "textureSets": {
                "Armor": {
                    "channels": {
                        "baseColor": "C:/Textures/Armor_BaseColor.<UDIM>.png",
                        "roughness": "C:/Textures/Armor_Roughness.<UDIM>.png",
                        "metallic": "C:/Textures/Armor_Metallic.<UDIM>.png",
                        "normal": "C:/Textures/Armor_Normal.<UDIM>.png",
                    },
                    "udim": True,
                }
            },
        }

        result = build_sp_material_layer(stage, manifest)
        self.assertEqual(result["report"]["textureSetCount"], 1)
        self.assertEqual(result["report"]["boundPrimCount"], 1)
        self.assertEqual(result["report"]["unmatchedTextureSets"], [])

        composed = self.compose_layer(stage, result)
        bound_mat = self.bound_material(composed, "/Handoff/Hero")
        self.assertEqual(str(bound_mat.GetPath()), "/Handoff/Looks/SP_Armor")

        mtlx_surf, _, _ = bound_mat.ComputeSurfaceSource("mtlx")
        self.assertEqual(mtlx_surf.GetIdAttr().Get(), "ND_standard_surface_surfaceshader")
        prev_surf, _, _ = bound_mat.ComputeSurfaceSource()
        self.assertEqual(prev_surf.GetIdAttr().Get(), "UsdPreviewSurface")
        self.assert_texture_mapping(bound_mat, "C:/Textures/Armor_BaseColor.<UDIM>.png", "st", "st")

    def test_in_place_override_keeps_each_connected_uv_primvar(self):
        stage = self.make_textured_stage(["Hero"])
        original = stage.GetRootLayer().ExportToString()
        result = build_sp_material_layer(stage, {
            "textureSets": {"Armor": {"channels": {"baseColor": "armor.png"}}},
        })
        self.assertEqual(result["report"]["applied"][0]["mode"], "override_textures")
        composed = self.compose_layer(stage, result)
        bound_mat = self.bound_material(composed, "/Handoff/Hero")
        self.assertEqual(str(bound_mat.GetPath()), "/Handoff/Looks/Armor")
        self.assert_texture_mapping(bound_mat, "armor.png", "map1", "UVMap")
        self.assertEqual(stage.GetRootLayer().ExportToString(), original)

    def test_split_shared_material_keeps_uvs_and_each_texture_set(self):
        stage = self.make_textured_stage(["Hero", "Shield", "Unpainted"])
        original = stage.GetRootLayer().ExportToString()
        result = build_sp_material_layer(stage, {"textureSets": {
            "Hero": {"channels": {"baseColor": "hero.png"}},
            "Shield": {"channels": {"baseColor": "shield.png"}},
        }})
        self.assertEqual([item["mode"] for item in result["report"]["applied"]], ["new_material"] * 2)
        composed = self.compose_layer(stage, result)
        for name in ("Hero", "Shield"):
            bound_mat = self.bound_material(composed, f"/Handoff/{name}")
            self.assertEqual(str(bound_mat.GetPath()), f"/Handoff/Looks/SP_{name}")
            self.assert_texture_mapping(bound_mat, f"{name.lower()}.png", "map1", "UVMap")
        unpainted = self.bound_material(composed, "/Handoff/Unpainted")
        self.assertEqual(str(unpainted.GetPath()), "/Handoff/Looks/Armor")
        self.assertEqual(stage.GetRootLayer().ExportToString(), original)

    def test_two_painter_nodes_with_the_same_texture_set_keep_their_materials(self):
        stage = self.make_textured_stage(["Character", "Garment", "Unpainted"])
        makeup = {"textureSets": {"DefaultMaterial": {"channels": {"baseColor": "makeup.png"}}}}
        clothing = {"textureSets": {"DefaultMaterial": {"channels": {"baseColor": "clothing.png"}}}}
        with self.assertRaisesRegex(ValueError, "No Substance Painter texture sets matched uniquely"):
            build_sp_material_layer(stage, makeup, node_id="makeup")

        first = build_sp_material_layer(stage, makeup, selection=["/Scene/Character"], node_id="makeup")
        first_handoff = self.compose_layer(stage, first)
        first_scene = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(first_scene, "/Scene")
        root.GetPrim().GetReferences().AddReference(first_handoff.GetRootLayer().identifier, "/Handoff")

        second = build_sp_material_layer(
            first_scene, clothing, selection=["/Scene/Garment"], node_id="clothing",
        )
        self.assertEqual(second["report"]["applied"][0]["boundPrims"], ["/Scene/Garment"])
        output = self.compose_layer(first_scene, second)
        character = self.bound_material(output, "/Handoff/Character")
        garment = self.bound_material(output, "/Handoff/Garment")
        self.assertNotEqual(character.GetPath(), garment.GetPath())
        self.assert_texture_mapping(character, "makeup.png", "map1", "UVMap")
        self.assert_texture_mapping(garment, "clothing.png", "map1", "UVMap")
        self.assertEqual(str(self.bound_material(output, "/Handoff/Unpainted").GetPath()), "/Handoff/Looks/Armor")

    def test_same_material_name_on_distinct_objects_requires_a_unique_scope(self):
        stage = self.make_textured_stage(["Character", "Garment"])
        other = UsdShade.Material.Define(stage, "/Scene/OtherLooks/Armor")
        UsdShade.MaterialBindingAPI(stage.GetPrimAtPath("/Scene/Garment")).Bind(other)
        manifest = {"textureSets": {"Armor": {"channels": {"baseColor": "paint.png"}}}}
        with self.assertRaisesRegex(ValueError, "Ambiguous: Armor"):
            build_sp_material_layer(stage, manifest, node_id="paint")
        result = build_sp_material_layer(stage, manifest, selection=["/Scene/Garment"], node_id="paint")
        self.assertEqual(result["report"]["applied"][0]["boundPrims"], ["/Scene/Garment"])

    def test_opacity_uses_float_to_color3_and_skips_all_black_udims(self):
        import tempfile
        from pathlib import Path
        from sp_materials import _write_grayscale_png

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fray_1001 = root / "Cloth_Opacity.1001.png"
            fray_1002 = root / "Cloth_Opacity.1002.png"
            _write_grayscale_png(fray_1001, 2, 2, bytes([0, 0, 0, 0]))
            _write_grayscale_png(fray_1002, 2, 2, bytes([255, 128, 0, 255]))

            black_1001 = root / "Body_Opacity.1001.png"
            black_1002 = root / "Body_Opacity.1002.png"
            _write_grayscale_png(black_1001, 2, 2, bytes([0, 0, 0, 0]))
            _write_grayscale_png(black_1002, 2, 2, bytes([0, 0, 0, 0]))

            # New material path: Cloth has painted UDIM opacity, Body has all-black UDIM opacity
            stage = Usd.Stage.CreateInMemory()
            UsdGeom.Xform.Define(stage, "/Scene")
            for name in ("Cloth", "Body"):
                mesh = UsdGeom.Mesh.Define(stage, f"/Scene/{name}")
                mat = UsdShade.Material.Define(stage, f"/Scene/Looks/{name}")
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

            manifest = {
                "textureSets": {
                    "Cloth": {
                        "channels": {
                            "baseColor": (root / "Cloth_BaseColor.<UDIM>.png").as_posix(),
                            "opacity": (root / "Cloth_Opacity.<UDIM>.png").as_posix(),
                        },
                        "udim": True,
                    },
                    "Body": {
                        "channels": {
                            "baseColor": (root / "Body_BaseColor.<UDIM>.png").as_posix(),
                            "opacity": (root / "Body_Opacity.<UDIM>.png").as_posix(),
                        },
                        "udim": True,
                    },
                }
            }

            result = build_sp_material_layer(stage, manifest)
            composed = self.compose_layer(stage, result)

            cloth_mat = self.bound_material(composed, "/Handoff/Cloth")
            cloth_mtlx, _, _ = cloth_mat.ComputeSurfaceSource("mtlx")
            conv_api, _, _ = cloth_mtlx.GetInput("opacity").GetConnectedSource()
            conv = UsdShade.Shader(conv_api.GetPrim())
            self.assertEqual(conv.GetIdAttr().Get(), "ND_convert_float_color3")
            op_img_api, _, _ = conv.GetInput("in").GetConnectedSource()
            op_img = UsdShade.Shader(op_img_api.GetPrim())
            self.assertEqual(op_img.GetIdAttr().Get(), "ND_image_float")
            self.assertEqual(op_img.GetInput("file").Get().path, (root / "Cloth_Opacity.<UDIM>.png").as_posix())
            cloth_prev, _, _ = cloth_mat.ComputeSurfaceSource()
            prev_op_api, prev_out, _ = cloth_prev.GetInput("opacity").GetConnectedSource()
            prev_op = UsdShade.Shader(prev_op_api.GetPrim())
            self.assertEqual(prev_op.GetIdAttr().Get(), "UsdUVTexture")
            self.assertEqual(prev_out, "r")

            body_mat = self.bound_material(composed, "/Handoff/Body")
            body_mtlx, _, _ = body_mat.ComputeSurfaceSource("mtlx")
            body_mtlx_op = body_mtlx.GetInput("opacity")
            self.assertFalse(body_mtlx_op and body_mtlx_op.HasConnectedSource())
            body_prev, _, _ = body_mat.ComputeSurfaceSource()
            body_prev_op = body_prev.GetInput("opacity")
            self.assertFalse(body_prev_op and body_prev_op.HasConnectedSource())

            # In-place override path also uses ND_image_float -> ND_convert_float_color3
            textured = self.make_textured_stage(["Hero"])
            override_result = build_sp_material_layer(textured, {
                "textureSets": {
                    "Armor": {
                        "channels": {
                            "baseColor": (root / "Cloth_BaseColor.<UDIM>.png").as_posix(),
                            "opacity": (root / "Cloth_Opacity.<UDIM>.png").as_posix(),
                        },
                        "udim": True,
                    }
                }
            })
            self.assertEqual(override_result["report"]["applied"][0]["mode"], "override_textures")
            over_composed = self.compose_layer(textured, override_result)
            hero_mat = self.bound_material(over_composed, "/Handoff/Hero")
            hero_mtlx, _, _ = hero_mat.ComputeSurfaceSource("mtlx")
            over_conv_api, _, _ = hero_mtlx.GetInput("opacity").GetConnectedSource()
            over_conv = UsdShade.Shader(over_conv_api.GetPrim())
            self.assertEqual(over_conv.GetIdAttr().Get(), "ND_convert_float_color3")
            over_img_api, _, _ = over_conv.GetInput("in").GetConnectedSource()
            over_img = UsdShade.Shader(over_img_api.GetPrim())
            self.assertEqual(over_img.GetIdAttr().Get(), "ND_image_float")


if __name__ == "__main__":
    unittest.main()
