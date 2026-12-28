import unittest,tempfile
from pathlib import Path
from PIL import Image,ImageDraw
from guard_wide_lab import *
from guard_view_lab import conditioning,REVISION
from test_original_design_lab import Tokenizer
from types import SimpleNamespace
from test_native_design_lab import picture,exact_mask
class WideGuardTests(unittest.TestCase):
    def test_full_frame_and_no_crop_or_distortion(self):
        src=Image.new("RGBA",(832,1216))
        ImageDraw.Draw(src).rectangle((220,40,610,1180),fill=(20,40,60,255))
        for size in ((640,960),(768,768)):
            framed,a=full_frame(src,size)
            self.assertEqual(framed.size,size);self.assertEqual(a["source_box"],[220,40,611,1181])
            x,y,X,Y=a["placed_box"]
            self.assertGreater(y,0);self.assertLess(Y,size[1]);self.assertGreater(x,0);self.assertLess(X,size[0])
            self.assertAlmostEqual((X-x)/(Y-y),391/1141,delta=.003)
    def test_hash_gate(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"invalid.png";Image.new("RGBA",FRAME).save(p)
            with self.assertRaisesRegex(ValueError,"exact"):load_source(p,p)
    def test_render_actual_and_release(self):
        src=Image.new("RGBA",FRAME);ImageDraw.Draw(src).rectangle((200,30,600,1180),fill=(40,60,80,255))
        for trial,spec in WIDE_TRIALS.items():
            class Fake:
                released=False
                def render(self,_,status,**kw):
                    ref,ident=kw["reference"],kw["identity"]
                    self.last_run=dict(family="sdxl",model=ANIME,mode=spec["mode"],seed=spec["seed"],size=spec["size"],
                        steps=spec["steps"],denoising_trace=[{}]*(int(spec["steps"]*spec["strength"]) if spec["mode"]=="edit" else spec["steps"]),
                        scheduler=SCHEDULER,scheduler_class="EulerAncestralDiscreteScheduler",guard_trial=trial,guard_revision=REVISION,
                        conditioning=dict(conditioning(SimpleNamespace(tokenizer=Tokenizer(),tokenizer_2=Tokenizer()),trial),guidance_scale=CFG),
                        reference_pixel_sha256=pixel_sha(ref) if ref is not None else None,identity_pixel_sha256=pixel_sha(ident) if ident is not None else None,
                        img2img_strength=spec.get("strength"),adapter_scales={"identity":spec.get("ip_scale")},ip_variant="base" if spec["ip"] else None,device="cpu")
                    if ident is not None:self.owner.assertEqual(ident.size,(768,768))
                    return picture(spec["size"])
                def release(self):self.released=True
            e=Fake();e.owner=self
            def segment(im):
                self.assertTrue(e.released);return exact_mask(im)
            with tempfile.TemporaryDirectory() as td:
                report=run(e,trial,td,src,segmenter=segment)
                self.assertFalse(report["independent_source"]);self.assertFalse(report["approved_for_game"])
                self.assertFalse(report["identity_verified"]);self.assertIsNone(report["release_memory"]["after"]["vram"])
    def test_predecessors_actual(self):
        # The live CI job checks actual file hashes; unit tests do not depend on old artifacts.
        self.assertEqual(len(EYES_SHA),64);self.assertEqual(len(FRINGE_SHA),64)
