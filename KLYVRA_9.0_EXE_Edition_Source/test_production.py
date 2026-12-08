import unittest,tempfile
from pathlib import Path
from developer_engine import DeveloperEngine
from production import Production,validate_plan

def rows():
 return [dict(id='a',role='audit',goal='audit',depends=[],criteria=['inspect']),dict(id='q',role='qa',goal='qa',depends=['a'],criteria=['browser'])]
class ProductionTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(); self.dev=DeveloperEngine(Path(self.tmp.name)/'game'); self.p=self.dev.root/'game.html'; self.p.write_text('<body>TODO</body>'); self.f=Production(self.dev,lambda c:{'tool':'inspect','done':True},lambda c:rows(),lambda p:'ok')
 def tearDown(self): self.tmp.cleanup()
 def test_dynamic(self):
  self.f.run(lambda s:None); self.assertEqual(self.f.data['tasks'][0]['status'],'review'); self.assertEqual(self.f.data['tasks'][1]['status'],'pending'); self.assertTrue(self.f.audit())
 def test_cycle(self):
  r=rows(); r[0]['depends']=['q']; self.assertRaises(ValueError,validate_plan,r)
 def test_role(self):
  self.f.role='qa'; self.f.base_choose=lambda c:{'tool':'edit'}; self.assertRaises(ValueError,self.f.route,{})
 def test_retry(self):
  self.f.base_choose=lambda c:{'tool':'blocked'}; self.f.run(lambda s:None); self.f.base_choose=lambda c:{'tool':'inspect','done':True}; self.f.run(lambda s:None); self.assertEqual(self.f.data['tasks'][0]['status'],'review'); self.assertEqual(self.f.data['tasks'][0]['retries'],1)
 def test_release(self):
  self.f.run(lambda s:None); self.f.approve('a'); self.f.run(lambda s:None); self.f.approve('q'); self.assertTrue(self.f.build().exists()); self.p.write_text('<body>changed</body>'); self.assertRaises(ValueError,self.f.build)
