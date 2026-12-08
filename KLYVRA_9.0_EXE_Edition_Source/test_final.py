import unittest
import test_production

class FinalTests(test_production.ProductionTests):
 def test_report_persistence(self):
  self.f.run(lambda s:None); self.f.approve('a'); self.f.run(lambda s:None); self.f.approve('q'); self.f.build()
  import json
  self.assertTrue(json.loads(self.f.report())['release_ready'])
  self.p.write_text('<body>changed</body>'); self.assertFalse(json.loads(self.f.report())['release_ready'])
 def test_qa_recheck(self):
  self.f.run(lambda s:None); self.f.approve('a'); self.f.run(lambda s:None)
  def fail(p): raise ValueError('regression')
  self.f.check=fail
  self.assertRaises(ValueError,self.f.approve,'q')
  self.assertEqual(self.f.data['tasks'][-1]['status'],'review')
