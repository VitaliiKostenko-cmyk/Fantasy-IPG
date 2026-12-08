import tempfile, unittest, shutil
from pathlib import Path
from autonomous import Autonomous, browser_check
from developer_engine import DeveloperEngine
class AutoTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(); self.dev=DeveloperEngine(Path(self.tmp.name)/'game'); self.p=self.dev.root/'game.html'; self.p.write_text('<body><script>let x=1;</script></body>')
 def tearDown(self): self.tmp.cleanup()
 def test_resume(self):
  a=Autonomous(self.dev,lambda c:{}); a.enqueue('test'); a.data['tasks'][0]['status']='running'; a.save(); b=Autonomous(self.dev,lambda c:{'tool':'inspect','done':True},lambda p:'ok'); b.run(); self.assertEqual(b.data['tasks'][0]['status'],'review')
 @unittest.skipUnless(shutil.which('node'),'Node required')
 def test_repair(self):
  calls=[]
  def choose(c):
   calls.append(c); return {'tool':'edit','edits':[{'old':'x=1','new':'x=' if len(calls)==1 else 'x=2'}]}
  a=Autonomous(self.dev,choose,lambda p:'ok'); a.enqueue('test'); a.run(); self.assertEqual(len(calls),2); self.assertIn('x=2',self.p.read_text())
 @unittest.skipUnless(shutil.which('node'),'Node required')
 def test_rollback(self):
  def fail(p): raise ValueError('runtime error')
  a=Autonomous(self.dev,lambda c:{'tool':'edit','edits':[{'old':'x=1','new':'x=2'}]},fail); a.enqueue('test'); a.run(); self.assertIn('x=1',self.p.read_text()); self.assertEqual(a.data['tasks'][0]['status'],'blocked')
 def test_assets(self):
  a=Autonomous(self.dev,lambda c:{'tool':'assets'} if not c['feedback'] else {'tool':'inspect','done':True},lambda p:'ok'); a.enqueue('test'); a.run(); self.assertEqual(len(a.data['memory']),2)
