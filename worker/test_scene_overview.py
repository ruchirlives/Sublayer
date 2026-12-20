import pathlib,tempfile,unittest
import usd_worker
from pxr import Usd,UsdGeom
class SceneOverviewTests(unittest.TestCase):
 def test_prim_browser_matches_wildcards_without_changing_literal_search(self):
  from usd_graph import query_scene_children

  stage = Usd.Stage.CreateInMemory()
  for path in ('/Scene/Body', '/Scene/Bodyguard', '/Scene/Head', '/Other/Body'):
   UsdGeom.Xform.Define(stage, path)
  def paths(search, pattern=False):
   result = query_scene_children(stage, {'search': search, 'searchPattern': pattern})
   return [row['path'] for row in result['children']]

  self.assertEqual(paths('*/body', True), ['/Scene/Body', '/Other/Body'])
  self.assertEqual(paths('BODY*', True), ['/Scene/Body', '/Scene/Bodyguard', '/Other/Body'])
  self.assertEqual(paths('*/body'), [])
  self.assertEqual(paths('body'), ['/Scene/Body', '/Scene/Bodyguard', '/Other/Body'])

 def test_prim_browser_filters_by_prim_type_and_wildcard_exclusions(self):
  from usd_graph import query_scene_children

  stage = Usd.Stage.CreateInMemory()
  UsdGeom.Xform.Define(stage, '/Scene')
  UsdGeom.Mesh.Define(stage, '/Scene/Head')
  UsdGeom.Scope.Define(stage, '/Scene/Eyebrow_Groom')
  UsdGeom.BasisCurves.Define(stage, '/Scene/Eyebrow_Groom/Curves_a')
  UsdGeom.Scope.Define(stage, '/Scene/Eyelash_Groom')
  UsdGeom.BasisCurves.Define(stage, '/Scene/Eyelash_Groom/Curves_b')
  UsdGeom.BasisCurves.Define(stage, '/Scene/ScalpHair')

  def paths(**kwargs):
   result = query_scene_children(stage, kwargs)
   return [row['path'] for row in result['children']]

  self.assertEqual(
   paths(primType='BasisCurves'),
   ['/Scene/Eyebrow_Groom/Curves_a', '/Scene/Eyelash_Groom/Curves_b', '/Scene/ScalpHair'],
  )
  self.assertEqual(
   paths(primType='BasisCurves', search='*Eyebrow*', searchPattern=True),
   ['/Scene/Eyebrow_Groom/Curves_a'],
  )
  self.assertEqual(
   paths(primType='BasisCurves', search='*, !*Eyelash*', searchPattern=True),
   ['/Scene/Eyebrow_Groom/Curves_a', '/Scene/ScalpHair'],
  )
  with self.assertRaises(ValueError):
   query_scene_children(stage, {'primType': 'x' * 65})

 def test_hierarchy_children_include_instance_proxies_without_source_edits(self):
  with tempfile.TemporaryDirectory() as folder:
   asset=pathlib.Path(folder)/'asset.usda';s=Usd.Stage.CreateNew(str(asset));x=UsdGeom.Xform.Define(s,'/Asset');s.SetDefaultPrim(x.GetPrim());UsdGeom.Sphere.Define(s,'/Asset/Sphere');s.GetRootLayer().Save()
   root=pathlib.Path(folder)/'scene.usda';stage=Usd.Stage.CreateNew(str(root));p=stage.DefinePrim('/Instance');p.GetReferences().AddReference(str(asset));p.SetInstanceable(True);stage.GetRootLayer().Save();before=root.read_bytes()
   result=usd_worker.dispatch({'operation':'scene_children','path':str(root),'reload':True});self.assertTrue(result['children'][0]['instance'])
   child=usd_worker.dispatch({'operation':'scene_children','path':str(root),'parent':'/Instance'})['children'][0];self.assertTrue(child['instanceProxy']);self.assertEqual(child['path'],'/Instance/Sphere');self.assertEqual(root.read_bytes(),before)
   with self.assertRaises(ValueError):usd_worker.dispatch({'operation':'scene_children','path':str(root),'parent':'relative'})
 def test_graph_hierarchy_uses_same_composed_paths_as_preview(self):
  path=pathlib.Path(__file__).resolve().parents[1]/'samples/layered.usda'
  graph={'targetNodeId':'out','nodes':[{'id':'source','operation':'source','inputDependencyId':'usd'},{'id':'out','operation':'output'}],'edges':[{'id':'edge','source':'source','target':'out'}],'dependencies':[{'id':'usd','path':str(path)}]}
  result=usd_worker.dispatch({'operation':'scene_children','graph':graph});self.assertEqual(result['children'][0]['path'],'/Scene')
 def test_storm_selection_highlights_and_clears_without_mutating_stage(self):
  if not usd_worker.dispatch({'operation':'capabilities'})['viewport']:self.skipTest('Requires imaging')
  path=pathlib.Path(__file__).resolve().parents[1]/'samples/layered.usda';before=path.read_bytes();r={'operation':'render','path':str(path),'renderer':'HdStormRendererPlugin','width':320,'height':240}
  plain=usd_worker.dispatch(r)['image'];highlight=usd_worker.dispatch({**r,'selection':['/World']})['image'];self.assertNotEqual(plain,highlight);self.assertEqual(plain,usd_worker.dispatch({**r,'selection':[]})['image']);self.assertEqual(path.read_bytes(),before)
