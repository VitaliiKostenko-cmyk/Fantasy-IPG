import unittest,tempfile,importlib.util
from PIL import Image,ImageDraw
from smart_layers import *
class SmartTests(unittest.TestCase):
 @unittest.skipUnless(importlib.util.find_spec("cv2"),"OpenCV required")
 def test_segment(self):
  im=Image.new('RGBA',(100,100),'white'); ImageDraw.Draw(im).rectangle((30,30,60,60),fill='red'); m=segment(im,(20,20,60,60)); self.assertEqual(m.getpixel((40,40)),255); self.assertEqual(m.getpixel((5,5)),0)
 def test_align(self):
  im=Image.new('RGBA',(10,10),'red'); self.assertEqual(align_layer(im,20,30,40,50).getbbox(),(20,30,60,80))
 def test_local(self):
  im=Image.new('RGBA',(10,10),'red'); m=Image.new('L',im.size); m.putpixel((5,5),255); out=local_edit(im,m,lambda i:Image.new('RGBA',i.size,'blue')); self.assertEqual(out.getpixel((0,0)),im.getpixel((0,0))); self.assertEqual(out.getpixel((5,5)),(0,0,255,255))
 @unittest.skipUnless(importlib.util.find_spec("cv2"),"OpenCV required")
 def test_restore(self):
  im=Image.new('RGBA',(10,10),'red'); m=Image.new('L',im.size); m.putpixel((5,5),255); self.assertEqual(restore(im,m).getpixel((0,0)),im.getpixel((0,0)))
 def test_invalid(self):
  with self.assertRaises(ValueError):align_layer(Image.new('RGBA',(2,2),'red'),-1,0,2,2)
