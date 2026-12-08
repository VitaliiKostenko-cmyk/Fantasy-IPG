import unittest,tempfile,json
from pathlib import Path
from PIL import Image
from full_agent import Tools
from vision_agent import run,pixel_box
class VisionTests(unittest.TestCase):
 def test_box(self): self.assertEqual(pixel_box([100,100,500,500],(100,100)),[10,10,40,40])
 def test_bad_box(self):
  with self.assertRaises(ValueError): pixel_box([500,0,100,100],(100,100))
 def test_review(self):
  with tempfile.TemporaryDirectory() as d:
   t=Tools(d); p=t.save(Image.new('RGBA',(20,20))); self.assertEqual(json.loads(run(t,{'tool':'vision_review','source':p},ask=lambda paths,prompt:{'issues':[]})),{'issues':[]})
 def test_edit(self):
  with tempfile.TemporaryDirectory() as d:
   t=Tools(d); im=Image.new('RGBA',(1024,1536),'red'); p=t.save(im); m=Image.new('L',im.size); m.paste(255,(10,10,20,20)); q=t.save(m); r=json.loads(run(t,{'tool':'masked_edit','source':p,'mask':q,'prompt':'repair seam'},ask=lambda *a:{},editor=lambda i:Image.new('RGBA',i.size,'blue'))); out=Image.open(t.path(r['candidate'])); self.assertEqual(out.getpixel((0,0)),im.getpixel((0,0))); self.assertEqual(out.getpixel((15,15)),(0,0,255,255))
