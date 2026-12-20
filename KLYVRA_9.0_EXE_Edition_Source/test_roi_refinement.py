import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from graphics_engine import GraphicsEngine
from PIL import Image
from roi_refinement import checked_box, make_mask, refine_region, region_color_evidence

class FakeEngine:
    def __init__(self):
        self.last_run={"mode":"mask"}
        self.calls=[]
    def render(self,prompt,status,**kwargs):
        self.calls.append(kwargs)
        # Deliberately paint the entire crop and alter alpha; guard must contain this.
        return Image.new("RGBA",kwargs["reference"].size,(255,0,0,50))

class RoiRefinementTests(unittest.TestCase):
    def setUp(self):
        self.src=Image.new("RGBA",(100,100))
        self.src.paste((90,70,100,255),(20,20,80,90))
        self.ref=Image.new("RGBA",(200,200),"purple")

    def test_locality_and_alpha(self):
        e=FakeEngine()
        out,mask,audit=refine_region(e,self.src,self.ref,crop_box=(10,10,90,90),
                 identity_box=(20,20,180,180),regions=[(35,30,50,42),(57,30,70,42)],
                 prompt="red eyes",feather=2)
        self.assertEqual(out.size,self.src.size)
        self.assertTrue(audit["alpha_unchanged"])
        self.assertEqual(audit["outside_mask_changed_pixels"],0)
        self.assertGreater(audit["changed_pixels"],0)
        self.assertEqual(out.getpixel((0,0)),self.src.getpixel((0,0)))
        self.assertEqual(out.getpixel((42,35))[:3],(255,0,0))
        self.assertEqual(e.calls[0]["reference"].size,(80,80))
        self.assertEqual(e.calls[0]["identity"].size,(160,160))
        self.assertFalse(audit["approved_for_training"])
        self.assertTrue(all(a==b for a,b,v in zip(self.src.getdata(),out.getdata(),mask.getdata()) if not v))

    def test_mask_never_on_transparent_pixels(self):
        mask=make_mask(self.src,(0,0,100,100),[(10,10,40,40)],feather=2)
        self.assertEqual(mask.getpixel((15,15)),0)
        self.assertGreater(mask.getpixel((25,25)),0)

    def test_protected_region_and_workflow_candidate(self):
        protected=Image.new("L",self.src.size)
        protected.paste(255,(35,30,45,42))
        opts=dict(crop_box=(10,10,90,90),identity_box=(20,20,180,180),
                  regions=[(35,30,50,42),(57,30,70,42)],prompt="gold braid",
                  feather=2,protected_mask=protected)
        result,mask,audit=refine_region(FakeEngine(),self.src,self.ref,**opts)
        self.assertEqual(audit["protected_mask_changed_pixels"],0)
        self.assertEqual(result.getpixel((40,35)),self.src.getpixel((40,35)))
        self.assertEqual(mask.getpixel((40,35)),0)
        with TemporaryDirectory() as tmp:
            p=GraphicsEngine(tmp).refine(FakeEngine(),self.src,self.ref,**opts)
            self.assertTrue(p.exists())
            self.assertTrue(p.with_suffix(".mask.png").exists())
            self.assertFalse(json.loads(p.with_suffix(".review.json").read_text())["approved_for_game"])

    def test_region_color_evidence(self):
        a=Image.new("RGB",(8,8),"black")
        b=Image.new("RGB",(8,8),"red")
        m=Image.new("L",(8,8),255)
        r=region_color_evidence(a,b,m,"red")
        self.assertEqual(r["before_pixels"],0)
        self.assertEqual(r["after_pixels"],64)
        self.assertEqual(r["after_fraction"],1.0)

    def test_invalid_regions(self):
        with self.assertRaises(ValueError): checked_box((0,0,101,100),self.src.size)
        with self.assertRaises(ValueError): make_mask(self.src,(20,20,70,70),[(0,0,40,40)])
        with self.assertRaises(ValueError): make_mask(self.src,(0,0,100,100),[(2,2,10,10)],feather=0)

if __name__=="__main__": unittest.main()
