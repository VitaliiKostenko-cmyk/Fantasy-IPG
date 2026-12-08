import unittest,tempfile,json
from pathlib import Path
from PIL import Image
from quality_agent import score,profile,improve
from full_agent import Tools
class QualityTests(unittest.TestCase):
 def test_score(self):
  self.assertEqual(score({'score':99,'acceptable':False}),-1)
  with self.assertRaises(ValueError):score({'score':float('nan')})
 def test_profile(self):
  self.assertEqual(profile({'gpu':[]})['device'],'cpu')
  self.assertEqual(profile({'gpu':[{'free_mib':8000}]})['candidates'],3)
 def test_candidates(self):
  with tempfile.TemporaryDirectory() as d:
   t=Tools(d); im=Image.new('RGBA',(1024,1536),'red'); mask=Image.new('L',im.size,0); mask.paste(255,(0,0,20,20)); im.save(Path(d)/'src.png'); mask.save(Path(d)/'mask.png')
   scores=iter([50,85]); r=json.loads(improve(t,{'source':'src.png','mask':'mask.png','prompt':'detail','count':2},ask=lambda p,q:{'score':next(scores),'acceptable':True},edit=lambda p,s:Image.new('RGBA',im.size,'blue')))
   self.assertEqual(len(r['candidates']),2); self.assertTrue(r['requires_human_review']); self.assertEqual(r['candidates'][0]['score'],85)
   with Image.open(t.path(r['best'])) as out:self.assertEqual(out.getpixel((100,100)),im.getpixel((100,100)))
