import unittest
import numpy as np
from PIL import Image,ImageDraw
from matte_consensus import restore_supported_opacity
class ConsensusTests(unittest.TestCase):
    def setUp(self):
        self.raw=Image.new("RGBA",(256,320),(240,180,220,255))
        ImageDraw.Draw(self.raw).rectangle((64,20,192,300),fill=(244,242,236,255))
        ca=Image.new("L",self.raw.size);ImageDraw.Draw(ca).rectangle((64,20,192,300),fill=255)
        self.color=self.raw.copy();self.color.putalpha(ca)
        self.seg=self.color.copy();sa=ca.copy()
        ImageDraw.Draw(sa).rectangle((95,100,110,160),fill=95)
        ImageDraw.Draw(sa).rectangle((140,170,160,190),fill=180)
        # Enclosed backdrop-like gap must remain clear, not be restored.
        ImageDraw.Draw(self.raw).rectangle((106,60,120,73),fill=(240,180,220,255))
        ImageDraw.Draw(sa).rectangle((106,60,120,73),fill=0)
        self.color=self.raw.copy();self.color.putalpha(ca);self.seg=self.raw.copy();self.seg.putalpha(sa)
    def test_repair_keeps_background_and_rgb(self):
        out,r=restore_supported_opacity(self.raw,self.color,self.seg)
        self.assertEqual(out.getpixel((110,65))[3],0)
        self.assertEqual(out.getpixel((100,135))[3],255)
        self.assertEqual(out.getpixel((150,180))[3],255)
        self.assertEqual(out.convert("RGB").tobytes(),self.raw.convert("RGB").tobytes())
        self.assertGreater(r["low_alpha_restored"],0)
        self.assertTrue(r["review_only"])
    def test_reject_unverified_rgb_and_nonflat(self):
        self.seg.putpixel((1,1),(0,0,0,0))
        with self.assertRaisesRegex(ValueError,"provenance"):restore_supported_opacity(self.raw,self.color,self.seg)
        self.setUp()
        for im in (self.raw,self.color,self.seg):
            a=im.getchannel("A");ImageDraw.Draw(im).rectangle((0,0,255,30),fill=(0,0,0,255));im.putalpha(a)
        with self.assertRaises(ValueError):restore_supported_opacity(self.raw,self.color,self.seg)
