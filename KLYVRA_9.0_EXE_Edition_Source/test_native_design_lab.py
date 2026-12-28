import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from PIL import Image, ImageDraw
from native_design_lab import *
from native_matte import evaluate_mattes
from original_design_lab import design_prompt, design_conditioning
from test_original_design_lab import Tokenizer
from local_engine import EngineConfig

def picture(size=(192,288)):
    im=Image.new("RGB",size,(230,140,180))
    d=ImageDraw.Draw(im);w,h=size
    d.ellipse((w*.35,h*.08,w*.65,h*.28),fill=(94,60,40))
    d.rectangle((w*.30,h*.26,w*.70,h*.63),fill=(36,64,91))
    d.rectangle((w*.32,h*.60,w*.45,h*.90),fill=(40,40,40))
    d.rectangle((w*.55,h*.60,w*.68,h*.90),fill=(40,40,40))
    return im

def exact_mask(im):
    return im.convert("RGB").point(lambda x:x).split()[0].point(lambda v:0 if v==230 else 255)

class NativeTests(unittest.TestCase):
    def test_native_contract(self):
        self.assertEqual(EngineConfig(scheduler=SCHEDULER).scheduler,SCHEDULER)
        for profile in PROMPTS:
            p=SimpleNamespace(tokenizer=Tokenizer(),tokenizer_2=Tokenizer())
            cond=design_conditioning(p,profile,VARIANT)
            self.assertEqual(cond["prompt"],design_prompt(profile,VARIANT))
            self.assertIn("adult",cond["prompt"])
            self.assertIn("masterpiece",cond["prompt"])
            self.assertNotIn("game sprite",cond["prompt"])
            self.assertIn("pixel art",cond["negative_prompt"])
            p.tokenizer_2.model_max_length=10
            with self.assertRaises(ValueError):conditioning(p,profile)

    def test_release_before_segmentation_and_exact_evidence(self):
        class Fake:
            released=False
            def render(self,*a,**kw):
                p=kw["design_profile"]
                self.last_run=dict(family="sdxl",model=ANIME,mode="text",seed=kw["seed"],size=kw["size"],steps=STEPS,
                     denoising_trace=[{}]*STEPS,scheduler=SCHEDULER,scheduler_class="EulerAncestralDiscreteScheduler",
                     design_revision=REVISION,design_variant=VARIANT,design_profile=p,
                     conditioning=dict(conditioning(SimpleNamespace(tokenizer=Tokenizer(),tokenizer_2=Tokenizer()),p),guidance_scale=CFG))
                return picture(kw["size"])
            def release(self):self.released=True
        e=Fake()
        def seg(raw):
            self.assertTrue(e.released)
            return exact_mask(raw)
        with tempfile.TemporaryDirectory() as td:
            r=run_trial(e,"native-guard",td,segmenter=seg)
            self.assertFalse(r["approved_for_game"])
            self.assertFalse(r["approved_for_training"])
            self.assertTrue(r["matte_audit"]["segmentation_executed"])
            self.assertEqual(r["actual"]["size"],(832,1216))
            self.assertTrue((Path(td)/"isnet.png").exists())

    def test_independent_matte_required_and_rgb_preserved(self):
        im=picture()
        with tempfile.TemporaryDirectory() as td:
            c,m,q,a=evaluate_mattes(im,td,segmenter=exact_mask)
            self.assertEqual(c.convert("RGB").tobytes(),im.tobytes())
            self.assertTrue(a["segmentation_executed"])
            self.assertGreater(a["mask_iou"],.99)
            self.assertTrue(q["passed"])
        def fail(raw):raise ImportError("rembg absent")
        with tempfile.TemporaryDirectory() as td:
            c,m,q,a=evaluate_mattes(im,td,segmenter=fail)
            self.assertFalse(q["passed"])
            self.assertIn("independent_matte_unavailable",q["issues"])

    def test_recovery_keeps_cloth_and_never_promotes_conflict(self):
        from native_matte import recover_flat_foreground
        im=picture().convert("RGBA")
        # Mask has a significant hole inside the tunic; original is intact.
        mask=exact_mask(im)
        ImageDraw.Draw(mask).rectangle((70,90,120,145),fill=0)
        seg=im.copy();seg.putalpha(mask)
        repaired,audit=recover_flat_foreground(im,seg)
        self.assertGreater(audit["restored_pixels"],1000)
        self.assertEqual(repaired.getchannel("A").getpixel((90,110)),255)
        self.assertEqual(repaired.getchannel("A").getpixel((5,5)),0)
        self.assertEqual(repaired.convert("RGB").tobytes(),im.convert("RGB").tobytes())
        self.assertTrue(audit["manual_review_required"])

    def test_enclosed_recovery_agrees_but_background_gap_stays_transparent(self):
        im=picture().convert("RGBA")
        # Independent segmenter loses a large opaque interior of the tunic.
        def segment(raw):
            mask=exact_mask(raw)
            ImageDraw.Draw(mask).rectangle((68,83,120,150),fill=0)
            return mask
        with tempfile.TemporaryDirectory() as td:
            c,m,q,a=evaluate_mattes(im,td,segmenter=segment)
            self.assertEqual(m,"isnet_enclosed_color_recovery")
            self.assertTrue(q["passed"])
            self.assertTrue(a["enclosed_recovery"]["manual_review_required"])
            self.assertGreater(a["enclosed_recovery"]["pixels_restored"],1000)
            self.assertGreater(a["enclosed_recovery"]["iou_after"],.99)
            self.assertEqual(c.getchannel("A").getpixel((85,100)),255)
            self.assertEqual(c.getchannel("A").getpixel((96,240)),0)
            self.assertEqual(c.convert("RGB").tobytes(),im.convert("RGB").tobytes())

    def test_enclosed_recovery_corrects_ghosted_opaque_interior(self):
        im=picture().convert("RGBA")
        def segment(raw):
            mask=exact_mask(raw)
            d=ImageDraw.Draw(mask)
            d.rectangle((68,83,120,145),fill=0)
            d.rectangle((71,151,103,172),fill=180)
            return mask
        with tempfile.TemporaryDirectory() as td:
            c,m,q,a=evaluate_mattes(im,td,segmenter=segment)
            self.assertEqual(m,"isnet_enclosed_color_recovery")
            self.assertGreater(a["enclosed_recovery"]["interior_soft_alpha_corrected"],100)
            self.assertEqual(c.getchannel("A").getpixel((85,160)),255)
            self.assertEqual(c.getchannel("A").getpixel((96,240)),0)
            self.assertTrue(q["passed"])
            self.assertEqual(c.convert("RGB").tobytes(),im.convert("RGB").tobytes())

    def test_enclosed_recovery_rejects_edge_loss(self):
        from native_matte import restore_enclosed_color_gaps
        im=picture().convert("RGBA")
        color=im.copy();color.putalpha(exact_mask(im))
        seg=color.copy();mask=seg.getchannel("A")
        ImageDraw.Draw(mask).rectangle((40,80,95,150),fill=0)
        seg.putalpha(mask)
        with self.assertRaises(ValueError):restore_enclosed_color_gaps(im,color,seg)

    def test_disagreement_is_not_auto_approved(self):
        im=picture()
        def disagree(raw):
            mask=exact_mask(raw)
            ImageDraw.Draw(mask).rectangle((29,80,57,169),fill=255)
            return mask
        with tempfile.TemporaryDirectory() as td:
            c,m,q,a=evaluate_mattes(im,td,segmenter=disagree)
            self.assertLess(a["mask_iou"],.92)
            self.assertFalse(q["passed"])
            self.assertIn("matte_disagreement",q["issues"])

if __name__=="__main__":
    unittest.main()
