import unittest
import numpy as np
from PIL import Image,ImageDraw
from matte_fringe import trim_low_alpha_backdrop
class TestFringe(unittest.TestCase):
    def pair(self):
        raw=Image.new("RGBA",(240,240),(250,155,225,255))
        ImageDraw.Draw(raw).rectangle((70,40,170,200),fill=(40,55,80,255))
        alpha=Image.new("L",raw.size)
        d=ImageDraw.Draw(alpha);d.rectangle((70,40,170,200),fill=255);d.rectangle((69,70,69,150),fill=80)
        # Isolated pink-colored low alpha interior must not be removed.
        ImageDraw.Draw(raw).point((100,100),fill=(250,155,225,255)); d.point((100,100),fill=80)
        candidate=raw.copy();candidate.putalpha(alpha)
        return raw,candidate
    def test_fringe_only(self):
        raw,src=self.pair();out,a=trim_low_alpha_backdrop(raw,src)
        self.assertEqual(a["pixels_removed"],81)
        self.assertEqual(out.getpixel((69,70))[3],0)
        self.assertEqual(out.getpixel((100,100))[3],80)
        self.assertEqual(src.convert("RGB").tobytes(),out.convert("RGB").tobytes())
        self.assertTrue(np.array_equal(np.asarray(src)[:,:,3]>=128,np.asarray(out)[:,:,3]>=128))
    def test_contaminated_inset_rejected(self):
        raw,src=self.pair();ImageDraw.Draw(src).point((10,100),fill=(250,155,225,255))
        with self.assertRaises(ValueError):trim_low_alpha_backdrop(raw,src)
