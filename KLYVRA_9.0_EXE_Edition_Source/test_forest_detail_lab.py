import json, unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from PIL import Image, ImageChops
from forest_detail_lab import refine, load_prior, independent_manifest, SIZE, REGION

class ForestDetail(unittest.TestCase):
    def test_retouch_keeps_alpha_and_outside(self):
        class Fake:
            def render(self,*args,**opts):
                self.last_run={"family":"sdxl","mode":"edit","seed":211,"img2img_strength":.64,
                    "denoising_trace":[{"step":1}],"size":SIZE}
                self.options=opts
                return Image.new("RGB",opts["reference"].size,(100,120,90))
        raw=Image.new("RGB",(512,768),(240,230,210))
        matte=Image.new("RGBA",raw.size)
        from PIL import ImageDraw
        ImageDraw.Draw(matte).rectangle((180,83,330,669),fill=(80,90,70,255))
        with TemporaryDirectory() as tmp:
            fake=Fake();row=refine(fake,raw,matte,tmp)
            self.assertEqual(fake.options["reference"].size,SIZE)
            self.assertFalse(row["approved_for_training"])
            self.assertFalse(row["independent_source"])
            with Image.open(Path(tmp)/"candidate.png") as im,Image.open(Path(tmp)/"mask.png") as mask:
                self.assertEqual(im.getchannel("A").tobytes(),matte.getchannel("A").tobytes())
                self.assertEqual(im.crop((0,432,512,768)).tobytes(),matte.crop((0,432,512,768)).tobytes())
                self.assertTrue(mask.getbbox())
    def test_prior_tamper_rejected(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(OSError):load_prior(tmp)
    def test_missing_trace_rejected(self):
        class Fake:
            last_run={"family":"sdxl","mode":"edit","seed":211,"img2img_strength":.64}
            def render(self,*a,**k):return Image.new("RGB",SIZE)
        with TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):refine(Fake(),Image.new("RGB",(512,768)),Image.new("RGBA",(512,768)),tmp)
            self.assertTrue((Path(tmp)/"detail_raw.png").is_file())
            self.assertTrue((Path(tmp)/"actual.json").is_file())
            self.assertFalse((Path(tmp)/"review.json").exists())
    def test_independent_textwide_config(self):
        row=independent_manifest("bfloat16")["cases"][0]
        self.assertEqual(row["seeds"],[431])
        self.assertFalse(row["options"]["draft"])
        self.assertEqual(row["options"]["size"],[512,896])
        self.assertNotIn("strength",row["options"])
        self.assertFalse(set(row["options"])&{"reference","control","identity","mask"})

    def test_offload_hooks_bind_to_selected_gpu(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock
        from local_engine import LocalEngine,EngineConfig
        for policy,method in (("offload","enable_model_cpu_offload"),("sequential","enable_sequential_cpu_offload"),("cuda","to")):
            pipe=Mock()
            d=SimpleNamespace(StableDiffusionXLPipeline=SimpleNamespace(from_pretrained=lambda *a,**k:pipe))
            t=SimpleNamespace(cuda=SimpleNamespace(current_device=lambda:2),float16="fp16")
            e=LocalEngine(EngineConfig(),t)
            with patch.dict(sys.modules,{"diffusers":d}),patch("local_engine.configure_scheduler"),patch("local_engine.check_offload_memory"):
                e._build("text",False,False,policy)
            if policy=="cuda":pipe.to.assert_called_once_with(device="cuda:2",dtype="fp16")
            else:getattr(pipe,method).assert_called_once_with(gpu_id=2)
