import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from PIL import Image,ImageDraw
import numpy as np
from guard_face_lab import *
from guard_view_lab import FACE_TRIALS, conditioning, REVISION
from test_original_design_lab import Tokenizer

class FaceTests(unittest.TestCase):
    def sample(self):
        a=Image.new("RGBA",FRAME,(100,100,100,255))
        ImageDraw.Draw(a).rectangle((0,0,345,175),fill=(255,0,255,0))
        return a
    def test_bounded_compose(self):
        src=self.sample()
        out,mask,audit=compose(src,Image.new("RGB",(512,512),(50,80,200)))
        self.assertEqual(audit["outside_mask_changed_pixels"],0)
        self.assertTrue(audit["alpha_unchanged"])
        self.assertGreater(audit["changed_pixels"],100)
        self.assertEqual(out.getpixel((343,165)),src.getpixel((343,165)))
        self.assertEqual(out.getpixel((382,700)),src.getpixel((382,700)))
        self.assertEqual(out.getpixel((405,70)),src.getpixel((405,70)))
    def test_trace_and_matched_comparison(self):
        a,b=FACE_TRIALS["guard-face-gentle"],FACE_TRIALS["guard-face-strong"]
        self.assertEqual({k:v for k,v in a.items() if k!="strength"},{k:v for k,v in b.items() if k!="strength"})
        for trial,spec in FACE_TRIALS.items():
            class Fake:
                released=False
                def render(self,prompt,status,**kw):
                    self.last_run=dict(family="sdxl",model=ANIME,mode="edit",seed=spec["seed"],size=spec["size"],
                      steps=spec["steps"],denoising_trace=[{}]*int(spec["steps"]*spec["strength"]),
                      scheduler=SCHEDULER,scheduler_class="EulerAncestralDiscreteScheduler",guard_trial=trial,guard_revision=REVISION,
                      conditioning=dict(conditioning(SimpleNamespace(tokenizer=Tokenizer(),tokenizer_2=Tokenizer()),trial),guidance_scale=CFG),
                      reference_pixel_sha256=pixel_sha(kw["reference"]),identity_pixel_sha256=None,img2img_strength=spec["strength"],
                      adapter_scales={"identity":None},ip_variant=None)
                    return Image.new("RGB",spec["size"],(10,50,100))
                def release(self):self.released=True
            with tempfile.TemporaryDirectory() as td:
                e=Fake();src=self.sample();r=run(e,trial,td,(src.convert("RGB"),src))
                self.assertTrue(e.released);self.assertTrue(r["alpha_unchanged"]);self.assertFalse(r["approved_for_training"])
                self.assertFalse(r["identity_verified"])
    def test_neutral_eyes_leave_mouth_and_nose_unchanged(self):
        src=self.sample();out,mask,a=compose(src,Image.new("RGB",(512,512),(40,90,100)),REGIONS[:2])
        for xy in ((385,199),(385,212)):
            self.assertEqual(mask.getpixel(xy),0)
            self.assertEqual(out.getpixel(xy),src.getpixel(xy))
        self.assertTrue(a["alpha_unchanged"])

    def test_bad_source_or_crop_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);self.sample().save(p/"candidate.png");self.sample().save(p/"raw.png")
            with self.assertRaisesRegex(ValueError,"hash"):load_source(p)
        with self.assertRaises(ValueError):compose(self.sample(),Image.new("RGB",(20,20)))
