import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from PIL import Image,ImageDraw
from forest_anatomy_lab import load_parent,proportion_guide,run_trial,TRIALS,LOWER_REGION

def fixture():
    im=Image.new("RGBA",(512,768))
    d=ImageDraw.Draw(im)
    d.ellipse((210,83,302,190),fill=(190,150,90,255))
    d.rectangle((184,190,328,410),fill=(108,128,75,255))
    d.rectangle((190,410,238,660),fill=(64,49,40,255))
    d.rectangle((274,410,322,660),fill=(64,49,40,255))
    return im

class AnatomyTrial(unittest.TestCase):
    def test_guide_is_deterministic_and_changes_silhouette(self):
        im=fixture();guide=proportion_guide(im)
        self.assertEqual(guide.mode,"RGBA");self.assertEqual(guide.size,im.size)
        self.assertNotEqual(guide.getchannel("A").tobytes(),im.getchannel("A").tobytes())
        self.assertEqual(guide.tobytes(),proportion_guide(im).tobytes())
        self.assertGreater(guide.getchannel("A").getbbox()[1],im.getchannel("A").getbbox()[1])
        self.assertEqual(guide.getpixel((0,0))[3],0)

    def test_prior_hash(self):
        with TemporaryDirectory() as td:
            fixture().save(Path(td)/"candidate.png")
            with self.assertRaisesRegex(ValueError,"digest mismatch"):load_parent(td)

    def test_both_trials_save_unapproved_actual_evidence(self):
        class Fake:
            def render(self,*a,**kw):
                self.last_run={"family":"sdxl","mode":"edit","seed":kw["seed"],"size":kw["size"],
                    "img2img_strength":kw["strength"],"denoising_trace":[{"step":1}]}
                self.ref=kw["reference"]
                return Image.new("RGB",kw["size"],(101,130,91))
            def matte_candidate(self,raw):
                return raw.convert("RGBA"),"fake",{"passed":False,"issues":["test"]},[]
        im=fixture();guide=proportion_guide(im)
        for trial in TRIALS:
            with TemporaryDirectory() as td:
                fake=Fake();r=run_trial(fake,im,trial,td)
                self.assertEqual(fake.ref.size,TRIALS[trial]["size"])
                self.assertFalse(r["independent_source"]);self.assertFalse(r["approved_for_training"])
                self.assertTrue((Path(td)/"actual.json").exists())
                if trial=="forest-limbs":
                    with Image.open(Path(td)/"candidate.png") as out:
                        self.assertEqual(out.getchannel("A").tobytes(),guide.getchannel("A").tobytes())
                        y=LOWER_REGION["box"][1]
                        self.assertEqual(out.crop((0,0,512,y)).tobytes(),guide.crop((0,0,512,y)).tobytes())
                else:self.assertEqual(r["technical_status"],"rejected")

    def test_invalid_evidence_preserves_raw(self):
        class Fake:
            last_run={}
            def render(self,*a,**kw):return Image.new("RGB",kw["size"])
        with TemporaryDirectory() as td:
            with self.assertRaisesRegex(RuntimeError,"actual SDXL"):run_trial(Fake(),fixture(),"forest-anatomy",td)
            self.assertTrue((Path(td)/"raw.png").exists())
            self.assertFalse((Path(td)/"review.json").exists())


class PromotionAndProvenance(unittest.TestCase):
    def test_render_promotes_cpu_when_cuda_capacity_recovers(self):
        from local_engine import LocalEngine,EngineConfig
        from test_graphics_generation import Factory,FakeGenerator,FakeCuda
        from types import SimpleNamespace
        cuda=FakeCuda(0);factory=Factory()
        e=LocalEngine(EngineConfig(),SimpleNamespace(cuda=cuda,Generator=FakeGenerator),factory)
        e.render("original clothed elf",size=(512,768),steps=2,seed=2)
        self.assertEqual(e.last_run["device"],"cpu")
        cuda.gib=4
        e.render("original clothed elf",size=(512,768),steps=2,seed=2)
        self.assertEqual(e.last_run["device"],"cpu")
        self.assertFalse(e.last_run["vram"]["cpu_promoted"])
        cuda.gib=16
        e.render("original clothed elf",size=(512,768),steps=2,seed=2)
        self.assertTrue(e.last_run["vram"]["cpu_promoted"])
        self.assertEqual(e.last_run["device"],"cuda")
        self.assertEqual(e.last_run["size"],(512,768))
        self.assertEqual([k[3] for k in factory.builds],["cpu","cuda"])

    def test_cpu_fallback_after_gpu_oom_is_not_reloaded_each_turn(self):
        from local_engine import LocalEngine,EngineConfig
        from test_graphics_generation import Factory,FakeGenerator,FakeCuda
        from types import SimpleNamespace
        cuda=FakeCuda(16);factory=Factory({k:"CUDA out of memory" for k in ("cuda","offload","sequential")})
        e=LocalEngine(EngineConfig(),SimpleNamespace(cuda=cuda,Generator=FakeGenerator),factory)
        e.render("original clothed elf",size=(512,768),steps=2,seed=2)
        self.assertEqual(e.last_run["device"],"cpu")
        initial=len(factory.builds)
        for _ in range(2):
            e.render("original clothed elf",size=(512,768),steps=2,seed=2)
            self.assertEqual(e.last_run["device"],"cpu")
            self.assertFalse(e.last_run["vram"]["cpu_promoted"])
        self.assertEqual(len(factory.builds),initial)

    def test_derivative_cannot_bypass_readiness_or_direct_planner(self):
        from test_lora_readiness import ReadinessTest
        from lora_readiness import readiness
        from lora_dataset import plan_dataset
        test=ReadinessTest();test.setUp()
        try:
            rows=test.records
            rows[1]["independent_source"]=False
            result=readiness(rows,test.root)
            self.assertFalse(result["ready_for_training"])
            self.assertIn("derivative_not_independent",result["reviews"][1]["blockers"])
            with self.assertRaisesRegex(ValueError,"Derivative"):
                plan_dataset([dict(rows[1],group="forest",caption="clothed elf"),dict(rows[0],group="elf",caption="clothed elf")],test.root)
        finally:test.doCleanups()
