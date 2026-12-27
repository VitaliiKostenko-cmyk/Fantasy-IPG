import unittest
from PIL import Image,ImageChops
from costume_region_lab import source,REGIONS,regional_mask,apply_edit

class RegionTrialTest(unittest.TestCase):
    def test_both_masks_lock_alpha_and_outside(self):
        original=source()
        for name,reg in REGIONS.items():
            with self.subTest(name=name):
                crop=original.crop(reg["box"])
                result,mask,metrics=apply_edit(original,Image.new("RGB",crop.size,"#cfaa83"),reg)
                self.assertEqual(result.getchannel("A").tobytes(),original.getchannel("A").tobytes())
                self.assertTrue(metrics["unchanged_outside_mask"])
                self.assertGreater(metrics["changed_rgb_pixels"],100)
                self.assertTrue(metrics["metrics_are_advisory_only"])
                self.assertTrue(mask.getbbox()[0]>=reg["box"][0])
                self.assertTrue(mask.getbbox()[2]<=reg["box"][2])
                self.assertIsNone(ImageChops.multiply(regional_mask(original,reg),crop.getchannel("A").point(lambda v:255 if v<245 else 0)).getbbox())
    def test_reject_empty_output(self):
        original=source();reg=REGIONS["face"]
        with self.assertRaises(RuntimeError):apply_edit(original,original.crop(reg["box"]),reg)
        with self.assertRaises(ValueError):apply_edit(original,Image.new("RGB",(64,64)),reg)

    def test_gpu_disappearance_releases_stale_policy(self):
        from local_engine import LocalEngine, EngineConfig
        from test_graphics_generation import FakeCuda, FakeGenerator, Factory
        from types import SimpleNamespace
        for capacity,policy in ((16,"cuda"),(8,"offload")):
            with self.subTest(policy=policy):
                c=FakeCuda(capacity);f=Factory()
                e=LocalEngine(EngineConfig(),SimpleNamespace(cuda=c,Generator=FakeGenerator),f)
                e.render("original adult fantasy traveler",sprite=False,size=(64,64),steps=2,seed=1)
                self.assertEqual(f.builds[-1][-1],policy)
                c.gib=0
                e.render("original adult fantasy traveler",sprite=False,size=(64,64),steps=2,seed=1)
                self.assertEqual(f.builds[-1][-1],"cpu")
                self.assertTrue(e.last_run["vram"]["device_lost_released"])
                self.assertEqual(e.last_run["size"],(64,64))
                self.assertIsNone(e.last_run["vram"]["after"])

    def test_gpu_switch_clears_old_allocator(self):
        from local_engine import LocalEngine, EngineConfig
        from test_graphics_generation import FakeCuda,FakeGenerator,Factory
        from types import SimpleNamespace
        from contextlib import contextmanager
        class MultiCuda(FakeCuda):
            index=0
            def __init__(self):
                super().__init__(16);self.clears=[]
            def current_device(self):return self.index
            def get_device_name(self,n):return "fake GPU "+str(n)
            def empty_cache(self):self.clears.append(self.index)
            @contextmanager
            def device(self,index):
                old=self.index;self.index=index
                try:yield
                finally:self.index=old
        for cap,policy in ((16,"cuda"),(8,"offload")):
            c=MultiCuda();c.gib=cap;f=Factory()
            e=LocalEngine(EngineConfig(),SimpleNamespace(cuda=c,Generator=FakeGenerator),f)
            e.render("original adult fantasy traveler",sprite=False,size=(64,64),steps=2,seed=1)
            self.assertEqual(f.builds[-1][-1],policy)
            c.clears.clear();c.index=1
            e.render("original adult fantasy traveler",sprite=False,size=(64,64),steps=2,seed=1)
            self.assertEqual(c.index,1)
            self.assertIn(0,c.clears)
            self.assertEqual(len(f.builds),2)
            self.assertTrue(e.last_run["vram"]["device_changed_released"])
            self.assertEqual(e.last_run["vram"]["device_index"],1)
            self.assertEqual(e.diagnostics()["name"],"fake GPU 1")

    def test_legacy_get_pipeline_releases_stale_device(self):
        from local_engine import LocalEngine,EngineConfig
        from test_graphics_generation import FakeCuda,FakeGenerator,Factory
        from types import SimpleNamespace
        c=FakeCuda(16);f=Factory()
        e=LocalEngine(EngineConfig(),SimpleNamespace(cuda=c,Generator=FakeGenerator),f)
        a=e.get_pipeline(lambda s:None)
        c.gib=10
        self.assertIs(a,e.get_pipeline(lambda s:None))
        self.assertEqual(len(f.builds),1)
        c.gib=0
        cpu=e.get_pipeline(lambda s:None)
        self.assertIsNot(a,cpu)
        self.assertEqual(f.builds[-1][-1],"cpu")
        c.gib=16
        self.assertIsNot(cpu,e.get_pipeline(lambda s:None))
        self.assertEqual(f.builds[-1][-1],"cuda")
