import unittest,tempfile,zipfile
from pathlib import Path
from developer_engine import DeveloperEngine
from factory import Factory
class FactoryTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(); self.dev=DeveloperEngine(Path(self.tmp.name)/'game'); (self.dev.root/'game.html').write_text('<body>ok</body>'); self.f=Factory(self.dev,lambda c:{'tool':'inspect','done':True},lambda p:'ok')
 def tearDown(self): self.tmp.cleanup()
 def test_dependencies(self):
  self.f.run(lambda s:None); self.assertEqual([t['status'] for t in self.f.data['tasks']],['review','pending','pending','pending']); self.f.approve('audit'); self.f.run(lambda s:None); self.assertEqual(self.f.data['tasks'][1]['status'],'review')
 def test_resume(self):
  self.f.plan(); self.assertEqual(len(Factory(self.dev,lambda c:{}).plan()),4)
 def test_gate(self):
  with self.assertRaises(ValueError): self.f.build()
 def test_build(self):
  self.f.plan()
  for t in self.f.data['tasks']: t['status']='approved'
  with zipfile.ZipFile(self.f.build()) as z: self.assertEqual(z.namelist(),['game.html']); self.assertIsNone(z.testzip())
 def test_unrelated(self):
  self.f.agent.enqueue('unrelated'); self.f.run(lambda s:None); self.assertEqual(self.f.agent.data['tasks'][0]['status'],'pending')
