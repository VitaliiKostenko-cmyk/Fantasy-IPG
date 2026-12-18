import json
import hashlib
from pathlib import Path
import tempfile
import unittest
from PIL import Image
from sprite_quality import compare_pixels, inspect_sprite, review, RUBRIC, validate_landmarks
from sprite_layers import export_layers, recomposite
from lora_dataset import prepare, plan_dataset
from graphics_benchmark import run_manifest
from local_engine import LocalEngine
from test_graphics_generation import Factory
from types import SimpleNamespace
from test_graphics_generation import FakeCuda, FakeGenerator


class SpriteTools(unittest.TestCase):
    def test_metrics(self):
        a = Image.new("RGBA",(10,10))
        a.paste((32,40,55,255),(2,2,8,8))
        report=inspect_sprite(a)
        self.assertEqual(report["foreground_box"],[2,2,8,8])
        self.assertEqual(report["transparent_fraction"],.64)
        b=a.copy();b.putpixel((1,1),(255,0,0,255))
        m=Image.new("L",a.size);m.putpixel((2,2),255)
        r=compare_pixels(a,b,m)
        self.assertEqual(r["changed_outside_mask_pixels"],1)
        self.assertFalse(r["alpha_identical"])
    def test_empty_and_opaque(self):
        self.assertIn("no_visible_foreground",inspect_sprite(Image.new("RGBA",(5,5)))["warnings"])
        self.assertIn("no_transparent_background",inspect_sprite(Image.new("RGB",(5,5)))["warnings"])
    def test_review(self):
        self.assertTrue(review(dict.fromkeys(RUBRIC,4))["accepted"])
        self.assertFalse(review({**dict.fromkeys(RUBRIC,4),"anatomy":2})["accepted"])
        with self.assertRaises(ValueError): review({"anatomy":5})
    def test_landmarks(self):
        p={"crown":(.5,.1),"chin":(.5,.2),"left_shoulder":(.4,.25),"right_shoulder":(.6,.25),
           "left_ankle":(.4,.8),"right_ankle":(.6,.8)}
        self.assertEqual(validate_landmarks(p,(600,900))["crown_to_ankle_head_lengths"],7)
    def test_layer_round_trip(self):
        src=Image.new("RGBA",(8,8),(21,30,45,173))
        m=Image.new("L",src.size);m.paste(255,(2,2,6,6))
        with tempfile.TemporaryDirectory() as t:
            folder=Path(t)/"out"
            export_layers(src,{"coat":m},folder)
            self.assertEqual(recomposite(folder).tobytes(),src.tobytes())
    def test_reject_overlapping_masks(self):
        src=Image.new("RGBA",(8,8),(21,30,45,255))
        m=Image.new("L",src.size,255)
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(ValueError): export_layers(src,{"coat":m,"belt":m},Path(t)/"out")
            self.assertFalse((Path(t)/"out").exists())
    def test_dataset_split_and_metadata(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); rows=[]
            for i in range(4):
                file=f"{i}.png"
                Image.new("RGB",(128,256),(i,30,40)).save(root/file)
                rows.append({"file":file,"caption":f"original sprite {i}","group":str(i//2),"rights":"owned","permission_note":"Synthetic unit-test fixture"})
            path=root/"manifest.json";path.write_text(json.dumps(rows))
            report=prepare(path,root/"out",resolution=512)
            self.assertEqual(report["counts"],{"train":2,"validation":2})
            group_sets={s:{x["group"] for x in report["entries"] if x["split"]==s} for s in ("train","validation")}
            self.assertFalse(group_sets["train"] & group_sets["validation"])
            self.assertEqual(len((root/"out/train/metadata.jsonl").read_text().splitlines()),2)
    def test_dataset_rights_and_duplicate(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);Image.new("RGB",(128,128)).save(root/"a.png")
            e={"file":"a.png","caption":"test","group":"one","rights":"owned","permission_note":"test fixture"}
            with self.assertRaisesRegex(ValueError,"Duplicate"):
                plan_dataset([e,{**e,"group":"two"}],root)
            with self.assertRaisesRegex(ValueError,"rights"):
                plan_dataset([{**e,"rights":"unknown"},e],root)
    def test_benchmark_contract(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);spec={"profiles":[{"id":"test"}],"cases":[{"id":"elf","prompt":"original adult elf","seeds":[1,2],"options":{"size":[64,64],"steps":2}}]}
            manifest=root/"bench.json";manifest.write_text(json.dumps(spec))
            def factory(cfg): return LocalEngine(cfg,SimpleNamespace(cuda=FakeCuda(0),Generator=FakeGenerator),Factory())
            rows=run_manifest(manifest,root/"out",factory,status=lambda s:None)
            self.assertEqual(len(rows),2)
            self.assertTrue(all("image" in x for x in rows))
            self.assertTrue((root/"out/comparison.png").exists())
            self.assertEqual(rows[0]["actual"]["steps"],2)
            progress=json.loads((root/"out/progress.json").read_text())
            self.assertEqual(progress["state"],"completed")
            self.assertEqual(progress["success"],2)
            self.assertIn("two-tone cel shading",rows[0]["actual"]["conditioning"]["prompt"])
            self.assertEqual(rows[0]["image_sha256"],hashlib.sha256((root/"out"/rows[0]["image"]).read_bytes()).hexdigest())
            self.assertEqual(rows[0]["review"],dict.fromkeys(RUBRIC,None))


if __name__=="__main__": unittest.main()
