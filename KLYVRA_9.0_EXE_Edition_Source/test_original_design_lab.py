import unittest
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from pathlib import Path
from PIL import Image
from original_design_lab import *
class Tokenizer:
    model_max_length=77
    def num_special_tokens_to_add(self,pair=False):return 2
    def encode(self,s,add_special_tokens=False):return s.replace(","," ,").split()
class DesignLab(unittest.TestCase):
    def test_conditioning(self):
        p=SimpleNamespace(tokenizer=Tokenizer(),tokenizer_2=Tokenizer())
        a=design_conditioning(p,"forest_elf","shared")
        b=design_conditioning(p,"forest_elf","split")
        self.assertEqual(a["prompt"],a["prompt_2"])
        self.assertNotEqual(b["prompt"],b["prompt_2"])
        self.assertIn("leather boots",b["prompt_2"])
        p.tokenizer.model_max_length=10
        with self.assertRaisesRegex(ValueError,"budget"):design_conditioning(p,"forest_elf","split")
    def test_evidence_and_same_family(self):
        class Fake:
            def render(self,*a,**k):
                self.last_run={"family":"sdxl","mode":"text","seed":k["seed"],"steps":k["steps"],"size":SIZE,
                    "denoising_trace":[{}]*STEPS,"design_revision":REVISION,"design_variant":k["design_variant"],
                    "conditioning":{"guidance_scale":GUIDANCE}}
                return Image.new("RGB",SIZE,"white")
            def matte_candidate(self,raw):return raw.convert("RGBA"),"test",{"passed":False},[]
        with TemporaryDirectory() as td:
            r=run_trial(Fake(),"design-split",td)
            self.assertFalse(r["independent_source"])
            self.assertFalse(r["approved_for_training"])
            self.assertEqual(r["technical_status"],"rejected")
            self.assertTrue((Path(td)/"raw.png").exists())
    def test_missing_trace_rejected(self):
        class Fake:
            last_run={}
            def render(self,*a,**kw):return Image.new("RGB",SIZE)
        with TemporaryDirectory() as td:
            with self.assertRaisesRegex(RuntimeError,"actual SDXL"):run_trial(Fake(),"design-shared",td)
            self.assertFalse((Path(td)/"review.json").exists())

class PipelinePolicy(unittest.TestCase):
    def test_legacy_pipeline_reuses_cpu_until_cuda_capacity_recovers(self):
        from local_engine import LocalEngine,EngineConfig
        from test_graphics_generation import Factory,FakeGenerator,FakeCuda
        cuda=FakeCuda(0);factory=Factory()
        engine=LocalEngine(EngineConfig(),SimpleNamespace(cuda=cuda,Generator=FakeGenerator),factory)
        cpu=engine.get_pipeline(lambda s:None)
        cuda.gib=4
        self.assertIs(engine.get_pipeline(lambda s:None),cpu)
        cuda.gib=16
        self.assertIsNot(engine.get_pipeline(lambda s:None),cpu)
        self.assertEqual([k[3] for k in factory.builds],["cpu","cuda"])
