"""Offline contract tests. Fake inference is not a GPU/model quality test."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
from local_engine import EngineConfig, LocalEngine, generation_settings, fit_box, cuda_failure, art_prompt, STYLE_ID, bounded_prompts, latent_health
from graphics_engine import GraphicsEngine
from cpu_preflight import choose_dtype


class FakeCuda:
    def __init__(self, gib=16, broken=False):
        self.gib, self.broken = gib, broken
    def is_available(self):
        return bool(self.gib)
    def mem_get_info(self):
        if self.broken:
            raise RuntimeError("CUDA unknown error")
        return self.gib * 2**30, self.gib * 2**30
    def get_device_name(self, n):
        return "fake GPU"
    def empty_cache(self):
        pass


class FakeGenerator:
    def __init__(self, device):
        assert device == "cpu"
    def manual_seed(self, seed):
        self.seed = seed
        return self


class Factory:
    def __init__(self, failures=None):
        self.builds = []
        self.calls = []
        self.failures = failures or {}
    def __call__(self, mode, control, ip, policy):
        self.builds.append((mode, control, ip, policy))
        def run(**kw):
            self.calls.append(kw)
            if policy in self.failures:
                raise RuntimeError(self.failures[policy])
            if mode == "edit" and not control:
                assert "width" not in kw and "height" not in kw
                size = kw["image"].size
            else:
                size = kw["width"], kw["height"]
            kw["callback_on_step_end"](None, 0, None, {})
            return SimpleNamespace(images=[Image.new("RGB", size, "red")])
        return run


def engine(factory, gib=16, broken=False, **conf):
    return LocalEngine(EngineConfig(**conf), SimpleNamespace(cuda=FakeCuda(gib, broken), Generator=FakeGenerator), factory)


class GraphicsTests(unittest.TestCase):
    def test_style_profile_and_plain_mode(self):
        positive, negative = art_prompt("original adult courier in opaque blue coat")
        self.assertIn("two-tone cel shading", positive)
        self.assertIn("3d render", negative)
        self.assertIn("opaque blue coat", positive)
        self.assertEqual(art_prompt("landscape", False)[0], "landscape")
        f = Factory()
        e = engine(f)
        e.render("original adult courier", seed=42)
        self.assertEqual(e.last_run["style_profile"], STYLE_ID)
        e.render("landscape", sprite=False)
        self.assertIsNone(e.last_run["style_profile"])

    def test_token_budget_dual_encoders(self):
        class Tok:
            model_max_length=12
            def num_special_tokens_to_add(self,pair=False): return 2
            def encode(self,text,add_special_tokens=False): return text.split()
            def decode(self,ids,skip_special_tokens=True): return " ".join(ids)
        p=bounded_prompts(SimpleNamespace(tokenizer=Tok(),tokenizer_2=Tok()),
                          "original adult elf in opaque coat with gold trim and gloves",True)
        self.assertTrue(p["prompt"].startswith("original adult elf"))
        self.assertTrue(p["prompt_2"].startswith("hand-drawn 2D RPG"))
        self.assertTrue(all(len(x.split())<=10 for x in p.values()))

    def test_cpu_smoke_precision_budget(self):
        self.assertEqual(choose_dtype(10,True),"bfloat16")
        self.assertEqual(choose_dtype(16,False),"float32")
        for ram,native in ((8,True),(12,False)):
            with self.assertRaisesRegex(RuntimeError,"GPU runner"):
                choose_dtype(ram,native)
        self.assertEqual(EngineConfig(model_variant="fp16").model_variant,"fp16")
        with self.assertRaises(ValueError):
            EngineConfig(model_variant="unsupported")

    def test_single_character_conditioning(self):
        f=Factory();e=engine(f)
        e.render("adult elf in opaque clothing",seed=42,single_character=True,size=(64,64),steps=2)
        self.assertIn("one character only",f.calls[-1]["prompt"])
        self.assertIn("multiple views",f.calls[-1]["negative_prompt"])
        self.assertIn("decorative border",f.calls[-1]["negative_prompt"])
        self.assertIn("plain solid background",f.calls[-1]["prompt"])
        self.assertTrue(e.last_run["single_character"])
        e.render("character lineup",seed=42,size=(64,64),steps=2)
        self.assertNotIn("one character only",f.calls[-1]["prompt"])
        with self.assertRaises(ValueError):
            e.render("adult courier",single_character="yes")

    def test_numeric_latent_guard(self):
        class Scalar:
            def __init__(self,value): self.value=value
            def detach(self): return self
            def abs(self): return self
            def amax(self): return self
            def item(self): return self.value
        self.assertEqual(latent_health(Scalar(2.0)),2.)
        self.assertIsNone(latent_health(None))
        for value in (float("nan"),float("inf")):
            with self.assertRaisesRegex(FloatingPointError,"Non-finite"):
                latent_health(Scalar(value))
        e=engine(Factory())
        e.render("original adult courier",size=(64,64),steps=2,seed=42)
        self.assertEqual(len(e.last_run["denoising_trace"]),1)
        self.assertGreaterEqual(e.last_run["timing"]["inference_seconds"],0)

    def test_sampler_and_guidance_options(self):
        with self.assertRaisesRegex(ValueError,"scheduler"):
            EngineConfig(scheduler="invalid")
        f=Factory()
        e=engine(f,scheduler="dpmpp_2m_karras")
        e.render("original adult courier",seed=42,guidance_scale=5.5,size=(64,64),steps=3)
        self.assertEqual(f.calls[-1]["guidance_scale"],5.5)
        self.assertEqual(e.last_run["scheduler"],"dpmpp_2m_karras")
        for value in (0,16,float("nan"),True):
            with self.assertRaisesRegex(ValueError,"Guidance"):
                e.render("original adult courier",guidance_scale=value)

    def test_default_sdxl(self):
        self.assertEqual(EngineConfig().family, "sdxl")
        self.assertEqual(generation_settings(12, "portrait", "sdxl")["height"], 1152)
        self.assertEqual(generation_settings(4, "sprite", "sdxl")["width"], 512)
    def test_sizes_multiple_of_64(self):
        for family in ("sdxl", "sd15"):
            for vram in (0, 4, 6, 12):
                for orientation in ("portrait", "landscape", ""):
                    s = generation_settings(vram, orientation, family)
                    self.assertEqual(s["width"] % 64 + s["height"] % 64, 0)
    def test_config_validation(self):
        for conf in (dict(family="other"), dict(ip_scale=2), dict(lora="bad.bin")):
            with self.assertRaises(ValueError):
                EngineConfig(**conf)
    def test_cache_and_seed(self):
        f = Factory()
        e = engine(f)
        e.render("sprite", seed=17)
        e.render("sprite", seed=17)
        self.assertEqual(len(f.builds), 1)
        self.assertEqual([x["generator"].seed for x in f.calls], [17, 17])
    def test_oom_recovery(self):
        f = Factory({"cuda": "CUDA out of memory"})
        e = engine(f)
        e.render("sprite", seed=8)
        self.assertEqual([k[-1] for k in f.builds], ["cuda", "offload"])
        self.assertEqual([x["generator"].seed for x in f.calls], [8, 8])
        self.assertEqual(e.last_run["device"], "offload")
        self.assertLess(f.calls[1]["height"], f.calls[0]["height"])
    def test_oom_sequential(self):
        f = Factory({"cuda": "CUDA out of memory", "offload": "CUDA out of memory"})
        e = engine(f)
        e.render("sprite")
        self.assertEqual([k[-1] for k in f.builds], ["cuda", "offload", "sequential"])
    def test_unknown_cuda_quarantine(self):
        f = Factory({"cuda": "CUDA unknown error"})
        e = engine(f)
        e.render("sprite")
        self.assertEqual([k[-1] for k in f.builds], ["cuda", "cpu"])
        self.assertEqual(e.diagnostics()["device"], "cpu")
        e.render("sprite")
        self.assertEqual(len(f.builds), 2)
    def test_broken_probe(self):
        f = Factory()
        e = engine(f, broken=True)
        e.render("sprite")
        self.assertEqual(f.builds[0][-1], "cpu")
    def test_no_cpu_fallback(self):
        f = Factory({"cuda":"CUDA unknown error"})
        with self.assertRaisesRegex(RuntimeError, "GPU generation failed"):
            engine(f, cpu_fallback=False).render("sprite")
        self.assertEqual(len(f.builds), 1)
    def test_non_cuda_error_not_retried(self):
        f = Factory({"cuda":"bad model config"})
        with self.assertRaisesRegex(RuntimeError, "bad model"):
            engine(f).render("sprite")
        self.assertEqual(len(f.builds), 1)
    def test_cache_changes_for_adapter(self):
        f = Factory()
        e = engine(f)
        e.render("sprite")
        e.render("sprite", identity=Image.new("RGB",(20,30)))
        self.assertEqual([k[2] for k in f.builds], [False, True])
        self.assertIn("ip_adapter_image", f.calls[-1])
    def test_mask_keeps_untouched_pixels_and_alpha(self):
        f = Factory()
        e = engine(f)
        im = Image.new("RGBA", (40,60), (0,0,255,173))
        m = Image.new("L", im.size)
        m.paste(255,(10,10,30,30))
        result = e.render("new coat", reference=im, mask=m, seed=3)
        self.assertEqual(result.size, im.size)
        self.assertEqual(result.getpixel((0,0)), im.getpixel((0,0)))
        self.assertEqual(result.getpixel((20,20)), (255,0,0,173))
        self.assertEqual(result.getchannel("A").tobytes(), im.getchannel("A").tobytes())
        self.assertEqual(f.builds[0][0], "mask")
    def test_plain_edit_dimensions(self):
        f = Factory()
        out = engine(f).render("coat", reference=Image.new("RGBA", (53,71), (0,0,0,255)))
        self.assertEqual(out.size, (53,71))
    def test_control_text_vs_edit(self):
        f = Factory()
        e = engine(f)
        guide = Image.new("RGB", (30,40))
        e.render("sprite", control=guide)
        self.assertIn("image", f.calls[-1])
        self.assertNotIn("control_image", f.calls[-1])
        e.render("sprite", reference=guide, control=guide)
        self.assertIn("control_image", f.calls[-1])
    def test_mask_validation(self):
        e = engine(Factory())
        with self.assertRaises(ValueError):
            e.render("coat", mask=Image.new("L",(10,10)))
        with self.assertRaises(ValueError):
            e.render("coat", reference=Image.new("RGB",(20,20)), mask=Image.new("L",(10,10),255))
        with self.assertRaises(ValueError):
            e.render("coat", reference=Image.new("RGB",(20,20)), mask=Image.new("L",(20,20)))
    def test_candidate_no_game_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            game = Path(tmp)/"Fantasy_IPG_2_Alpha_004.html"
            game.write_text("unchanged")
            e = engine(Factory())
            p = GraphicsEngine(tmp).edit(e, Image.new("RGBA",(32,64)), "coat")
            self.assertEqual(game.read_text(), "unchanged")
            self.assertTrue(p.is_file())
            with Image.open(p) as im:
                self.assertEqual(im.size, (32,64))
    def test_generate_file(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"KLYVRA_GRAPHICS_OUTPUT":tmp}):
            path = engine(Factory(), gib=0).generate("sprite", seed=21)
            self.assertTrue(path.is_file())
    def test_fit_box(self):
        self.assertEqual(fit_box((100,200),(512,512)), (128,0,384,512))
    def test_error_classification(self):
        self.assertEqual(cuda_failure(RuntimeError("CUDA unknown error")), "cuda")
        self.assertEqual(cuda_failure(RuntimeError("CUDA out of memory")), "oom")
        self.assertIsNone(cuda_failure(RuntimeError("invalid checkpoint")))


if __name__ == "__main__":
    unittest.main()
