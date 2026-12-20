import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from PIL import Image
from local_engine import EngineConfig
from reference_metrics import compare_reference
from reference_review import inspect_results
from graphics_benchmark import run_manifest
from reference_trial import preview_manifest, quality_manifest
from lora_dataset import plan_dataset
from test_graphics_generation import Factory, engine

def sprite(color, box=(20, 10, 44, 86)):
    im = Image.new("RGBA", (64, 96))
    im.paste(color, box)
    return im

class ScaleFactory(Factory):
    def __init__(self):
        super().__init__()
        self.scales = []
    def __call__(self, *args):
        run = super().__call__(*args)
        run.set_ip_adapter_scale = self.scales.append
        return run

class ReferenceMetricsTests(unittest.TestCase):
    def test_metrics_distinguish_geometry_and_palette(self):
        a = sprite("purple")
        self.assertEqual(compare_reference(a, a)["technical_reference_fit"], 1)
        c = compare_reference(a, sprite("red"))
        self.assertEqual(c["silhouette_iou"], 1)
        self.assertEqual(c["foreground_palette_intersection"], 0)
        self.assertLess(compare_reference(a, sprite("purple", (3, 10, 27, 86)))["silhouette_iou"], .5)
        with self.assertRaises(ValueError):
            compare_reference(a, Image.new("RGBA", a.size))
    def test_reuse_scale_only(self):
        f = ScaleFactory(); e = engine(f)
        im = sprite("purple")
        opts = dict(identity=im, control=im, size=(64,64), steps=2, seed=137)
        e.render("elf", **opts)
        self.assertTrue(e.reconfigure_scales(replace(e.config, ip_scale=.85, control_scale=.95)))
        e.render("elf", **opts)
        self.assertEqual(len(f.builds), 1)
        self.assertEqual(f.scales, [.85])
        self.assertEqual(e.last_run["adapter_scales"], {"identity":.85,"control":.95,"lora":None})
        self.assertTrue(e.last_run["timing"]["pipeline_reused"])
        self.assertFalse(e.reconfigure_scales(replace(e.config, scheduler="dpmpp_2m_karras")))
    def test_unsupported_scale_update_rebuilds(self):
        f = Factory(); e = engine(f)
        im = sprite("purple")
        options = dict(identity=im, size=(64,64), steps=2)
        e.render("elf", **options)
        self.assertTrue(e.reconfigure_scales(replace(e.config, ip_scale=.85)))
        e.render("elf", **options)
        self.assertEqual(len(f.builds), 2)
        self.assertFalse(e.last_run["timing"]["pipeline_reused"])
    def test_manifest_multi_profile_reuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sprite("purple").save(root/"a.png")
            spec = {"reuse_scales": True, "profiles":[{"id":"a"}, {"id":"b","config":{"ip_scale":.85}}],
                    "cases":[{"id":"elf","prompt":"elf","options":{"identity":"a.png","size":[64,64],"steps":2}}]}
            p=root/"manifest.json"; p.write_text(json.dumps(spec))
            f = ScaleFactory(); engines = []
            def make(cfg):
                e = engine(f, gib=0, **vars(cfg)); engines.append(e); return e
            rows = run_manifest(p, root/"out", factory=make, status=lambda _:None)
            self.assertEqual(len(engines), 1)
            self.assertEqual(len(f.builds), 1)
            self.assertTrue(rows[1]["actual"]["timing"]["pipeline_reused"])
    def test_pair_refined_manifest(self):
        spec = preview_manifest("baseline,identity", refined=True)
        self.assertEqual(len(spec["profiles"]), 2)
        self.assertTrue(spec["reuse_scales"])
        self.assertIn("gold braid", spec["cases"][0]["prompt"])
        self.assertEqual(spec["cases"][0]["options"]["steps"],18)
    def test_quality_manifest_and_negative_conditioning(self):
        spec = quality_manifest()
        case = spec["cases"][0]
        self.assertEqual(case["options"]["size"], [640,960])
        self.assertEqual(case["options"]["steps"], 24)
        self.assertEqual(case["seeds"], [137,42])
        self.assertEqual(spec["profiles"][0]["config"]["control_scale"], .95)
        f=ScaleFactory(); e=engine(f)
        e.render("elf", size=(64,64), steps=2, single_character=True,
                 negative_detail=case["options"]["negative_detail"])
        neg=f.calls[-1]["negative_prompt"]
        self.assertIn("golden breastplate", neg)
        self.assertIn("pink skin", neg)
        self.assertIn("multiple characters", neg)
        self.assertLess(neg.index("golden breastplate"), neg.index("blurry"))
        with self.assertRaises(ValueError):
            e.render("elf", negative_detail=7)
    def test_registered_bands_localize_palette_change(self):
        a=sprite("purple"); b=a.copy()
        b.paste("yellow", (20,61,44,86))
        r=compare_reference(a,b)["registered_vertical_palette_bands"]
        self.assertEqual(r["upper"], 1)
        self.assertEqual(r["middle"], 1)
        self.assertLess(r["lower"], .1)
    def test_lora_related_source_family_cannot_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name,color in (("a","purple"),("b","red")):
                Image.new("RGB",(128,192),color).save(root/(name+".png"))
            rows=[{"file":n+".png","group":n,"source_family":"same_source","caption":"adult elf",
                   "rights":"owned","permission_note":"example test"} for n in ("a","b")]
            with self.assertRaisesRegex(ValueError,"one dataset group"):
                plan_dataset(rows,root)
            rows[1]["source_family"]="different_source"
            self.assertEqual(len(plan_dataset(rows,root)),2)

    def test_review_queue_hash_gate_and_no_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); img=root/"a.png"; sprite("purple").save(img)
            h=hashlib.sha256(img.read_bytes()).hexdigest()
            row={"profile":"base","case":"elf","seed":1,"purpose":"art_candidate","image":"a.png","image_sha256":h,
                 "matte":{"image":"a.png","source_sha256":h,"candidate_sha256":h}}
            p=root/"results.json"; p.write_text(json.dumps([row]))
            report=inspect_results(img,[p])
            self.assertEqual(report["technical_leader"], "base")
            self.assertEqual(report["training_count"], 0)
            self.assertFalse(report["candidates"][0]["approved_for_training"])
            row["matte"]["candidate_sha256"]="bad"; p.write_text(json.dumps([row]))
            report=inspect_results(img,[p])
            self.assertIsNone(report["technical_leader"])
            self.assertEqual(report["candidates"][0]["reason"], "Artifact hash mismatch")

if __name__ == "__main__":
    unittest.main()
