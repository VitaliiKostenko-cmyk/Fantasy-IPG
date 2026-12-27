import unittest
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from pathlib import Path
from PIL import Image
from cel_design_lab import *
from test_original_design_lab import Tokenizer
from original_design_lab import design_conditioning,design_prompt
class CelDesignTest(unittest.TestCase):
    def test_checkpoint_pair_and_contract(self):
        a,b=TRIALS["cel-base"],TRIALS["cel-anime"]
        self.assertEqual((a[0],a[2]),(b[0],b[2]))
        self.assertNotEqual(a[1],b[1])
        for profile in CEL_PROMPTS:
            p=SimpleNamespace(tokenizer=Tokenizer(),tokenizer_2=Tokenizer())
            c=design_conditioning(p,profile,"cel")
            self.assertEqual(c["prompt"],c["prompt_2"])
            self.assertEqual(c["prompt"],design_prompt(profile,"cel"))
            self.assertIn("adult",c["prompt"])
            self.assertIn("weapon",c["negative_prompt"])
            self.assertIn("cel shading",c["prompt"])
            p.tokenizer_2.model_max_length=10
            with self.assertRaisesRegex(ValueError,"token budget"):cel_conditioning(p,profile)
    def test_independence_and_exact_model_evidence(self):
        class Fake:
            def __init__(self,model):self.model=model
            def render(self,*a,**k):
                profile=k["design_profile"]
                self.last_run={"family":"sdxl","model":self.model,"mode":"text","seed":k["seed"],"steps":STEPS,
                    "size":SIZE,"denoising_trace":[{}]*STEPS,"design_revision":REVISION,"design_variant":"cel",
                    "design_profile":profile,"scheduler":SCHEDULER,
                    "conditioning":dict(cel_conditioning(SimpleNamespace(tokenizer=Tokenizer(),tokenizer_2=Tokenizer()),profile),guidance_scale=GUIDANCE)}
                return Image.new("RGB",SIZE,"pink")
            def matte_candidate(self,raw):return raw.convert("RGBA"),"fake",{"passed":True},[]
        with TemporaryDirectory() as td:
            r=run_trial(Fake(ANIME),"cel-guard",td)
            self.assertEqual(r["source_family"],"klyvra_guard_design")
            self.assertFalse(r["approved_for_training"])
            self.assertFalse(r["rights_confirmed"])
            self.assertEqual(r["technical_status"],"needs_art_review")
        with TemporaryDirectory() as td:
            with self.assertRaisesRegex(RuntimeError,"actual SDXL"):run_trial(Fake(BASE),"cel-anime",td)
            self.assertFalse((Path(td)/"review.json").exists())

class AdaptiveMatteTest(unittest.TestCase):
    def test_gradient_with_clear_unclipped_subject(self):
        from cel_matte import row_gradient_matte
        from PIL import ImageDraw
        im=Image.new("RGB",(192,288))
        d=ImageDraw.Draw(im)
        for y in range(288):
            d.line((0,y,191,y),fill=(170+y//5,100+y//8,160+y//6))
        d.ellipse((77,22,116,76),fill=(85,43,21))
        d.rectangle((63,65,132,165),fill=(35,90,55))
        d.rectangle((65,155,91,263),fill=(42,34,22))
        d.rectangle((105,155,131,263),fill=(50,39,29))
        out,qc=row_gradient_matte(im)
        self.assertTrue(qc["passed"])
        self.assertEqual(out.convert("RGB").tobytes(),im.tobytes())
        self.assertEqual(out.getpixel((0,0))[3],0)
        self.assertEqual(out.getpixel((80,130))[3],255)
        d.rectangle((0,100,50,130),fill=(2,3,4))
        with self.assertRaises(ValueError):row_gradient_matte(im)
