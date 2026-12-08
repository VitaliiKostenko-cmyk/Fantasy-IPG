import unittest,tempfile
from pathlib import Path
from PIL import Image
from full_agent import Tools
from autonomous import Autonomous
from developer_engine import DeveloperEngine
class FullTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)/'game'; self.dev=DeveloperEngine(self.root); self.tools=Tools(self.root); self.game=self.root/'game.html'; self.game.write_text('<body></body>'); im=Image.new('RGBA',(1024,1536)); im.paste((255,0,0,255),(10,10,40,40)); im.save(self.root/'item.png')
 def tearDown(self): self.tmp.cleanup()
 def test_verify(self): self.assertIn('bbox',self.tools.run({'tool':'verify_layer','source':'item.png'},self.game))
 def test_escape(self):
  with self.assertRaises(ValueError): self.tools.path('../outside.png')
 def test_align(self): self.assertTrue((self.root/self.tools.run({'tool':'align','source':'item.png','box':[20,20,50,50]},self.game)).exists())
 def test_approval(self):
  with self.assertRaises(ValueError): self.tools.run({'tool':'integrate','base':'item.png','base_confirmed':True,'layers':{}},self.game)
 def test_plan(self):
  a=Autonomous(self.dev,lambda c:{'tool':'plan','steps':['one','two']} if c['task']=='root' else {'tool':'inspect','done':True},lambda p:'ok'); a.enqueue('root'); a.run(); self.assertEqual(len(a.data['tasks']),3); self.assertTrue(all(t['status']=='review' for t in a.data['tasks']))
