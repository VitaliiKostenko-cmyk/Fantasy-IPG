import unittest
from PIL import Image,ImageDraw
from matte_seeded import remove_seeded_hole
class SeedHoleTests(unittest.TestCase):
    def source(self):
        raw=Image.new('RGBA',(320,480),(240,170,210,255));d=ImageDraw.Draw(raw);d.rectangle((90,40,228,440),fill=(45,45,60,255));d.rectangle((147,190,166,209),fill=(240,170,210,255))
        matte=raw.copy();a=Image.new('L',raw.size);ImageDraw.Draw(a).rectangle((90,40,228,440),fill=255);matte.putalpha(a)
        return raw,matte
    def test_hole(self):
        r,m=self.source();out,a=remove_seeded_hole(r,m,(140,180,180,220),(155,200));self.assertEqual(a['pixels_removed'],400);self.assertEqual(out.getpixel((155,200))[3],0);self.assertEqual(out.getpixel((95,200)),m.getpixel((95,200)))
    def test_refuse_box_escape(self):
        r,m=self.source()
        with self.assertRaisesRegex(ValueError,'escapes'):remove_seeded_hole(r,m,(150,195,163,205),(155,200))
    def test_refuse_costume_seed(self):
        r,m=self.source()
        with self.assertRaisesRegex(ValueError,'Seed'):remove_seeded_hole(r,m,(140,180,180,220),(175,215))
