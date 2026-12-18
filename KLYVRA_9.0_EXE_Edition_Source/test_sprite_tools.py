import json
import hashlib
from pathlib import Path
import tempfile
import unittest
from PIL import Image
from sprite_quality import compare_pixels, inspect_sprite, review, RUBRIC, validate_landmarks
from sprite_layers import export_layers, recomposite
from sprite_matte import matte_plain_background, save_candidate, apply_subject_mask
from sprite_layout import align_sprite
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
    def test_plain_matte_preserves_enclosed_white_details(self):
        im=Image.new("RGB",(64,64),"white")
        im.paste("navy",(10,6,54,58))
        im.paste("white",(20,20,44,40))
        out,report=matte_plain_background(im)
        self.assertEqual(out.getpixel((0,0))[3],0)
        self.assertEqual(out.getpixel((30,30)),(255,255,255,255))
        self.assertEqual(report["substantial_regions"],1)
        self.assertEqual(out.size,im.size)
        self.assertEqual(out.convert("RGB").tobytes(),im.tobytes())
    def test_matte_two_regions_and_reject_complex(self):
        im=Image.new("RGB",(64,64),"white")
        im.paste("navy",(8,8,26,56));im.paste("navy",(38,8,56,56))
        _,report=matte_plain_background(im)
        self.assertEqual(report["substantial_regions"],2)
        im.paste("red",(0,0,32,64))
        with self.assertRaisesRegex(ValueError,"uniform"):
            matte_plain_background(im)
        with self.assertRaises(ValueError):
            matte_plain_background(Image.new("RGBA",(64,64)))
    def test_framed_scene_is_not_a_sprite(self):
        im=Image.new("RGB",(100,150),"white")
        im.paste("navy",(5,5,95,145))
        im.paste("beige",(10,10,90,140))
        out,report=matte_plain_background(im)
        self.assertIn("possible_framed_scene",report["warnings"])
        self.assertEqual(report["substantial_regions"],1)
        with self.assertRaisesRegex(ValueError,"framed scene"):
            align_sprite(out)

    def test_explicit_mask_preserves_source_pixels(self):
        im=Image.new("RGB",(64,96),"beige")
        im.paste("navy",(24,10,40,85))
        mask=Image.new("L",im.size)
        mask.paste(255,(24,10,40,85))
        mask.putpixel((23,20),127)
        out,report=apply_subject_mask(im,mask)
        self.assertEqual(out.convert("RGB").tobytes(),im.tobytes())
        self.assertEqual(out.getchannel("A").tobytes(),mask.tobytes())
        self.assertEqual(report["substantial_regions"],1)
        self.assertEqual(report["method"],"explicit_subject_mask")
        with self.assertRaisesRegex(ValueError,"dimensions"):
            apply_subject_mask(im,Image.new("L",(32,32)))
        with self.assertRaisesRegex(ValueError,"transparent"):
            apply_subject_mask(im,Image.new("L",im.size,255))
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            src,mp,dst=[root/n for n in ("src.png","mask.png","out.png")]
            im.save(src);mask.save(mp)
            report=save_candidate(src,dst,mask=mp)
            self.assertEqual(report["mask_sha256"],hashlib.sha256(mp.read_bytes()).hexdigest())
            self.assertTrue(dst.exists())

    def test_matte_output_keeps_source(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);src=root/"source.png";dst=root/"matte.png"
            im=Image.new("RGB",(64,64),"white");im.paste("navy",(10,8,54,56));im.save(src)
            before=src.read_bytes()
            report=save_candidate(src,dst)
            self.assertEqual(src.read_bytes(),before)
            self.assertEqual(report["source_sha256"],hashlib.sha256(before).hexdigest())
            self.assertTrue(dst.with_suffix(".matte.json").is_file())
            with self.assertRaises(FileExistsError):save_candidate(src,dst)

    def test_layout_explicit_region_and_baseline(self):
        im=Image.new("RGBA",(100,100))
        im.paste((10,20,30,255),(5,5,30,90))
        im.paste((10,20,30,255),(60,5,95,90))
        with self.assertRaisesRegex(ValueError,"one substantial"):
            align_sprite(im)
        out,report=align_sprite(im,crop=(0,0,50,100),canvas=(128,192),margin=8,baseline=180)
        self.assertEqual(out.size,(128,192))
        self.assertEqual(report["placement"][3],180)
        self.assertEqual(report["source_crop"],[0,0,50,100])
        self.assertFalse(report["warnings"])
        with self.assertRaisesRegex(ValueError,"boundary"):
            align_sprite(im,crop=(10,0,50,100))
        with self.assertRaisesRegex(ValueError,"outside"):
            align_sprite(im,crop=(0,0,120,100))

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
            root=Path(t);spec={"profiles":[{"id":"test"}],"cases":[{"id":"elf","prompt":"original adult elf","seeds":[1,2],"matte":True,"layout":True,"options":{"size":[64,64],"steps":2}}]}
            manifest=root/"bench.json";manifest.write_text(json.dumps(spec))
            def factory(cfg): return LocalEngine(cfg,SimpleNamespace(cuda=FakeCuda(0),Generator=FakeGenerator),Factory())
            rows=run_manifest(manifest,root/"out",factory,status=lambda s:None)
            self.assertEqual(len(rows),2)
            self.assertTrue(all("image" in x for x in rows))
            self.assertTrue(all("matte_error" in x for x in rows))
            self.assertTrue(all(x["requested_postprocess"]=={"matte":True,"layout":True} for x in rows))
            self.assertTrue((root/"out/comparison.png").exists())
            self.assertEqual(rows[0]["actual"]["steps"],2)
            progress=json.loads((root/"out/progress.json").read_text())
            self.assertEqual(progress["state"],"completed")
            self.assertEqual(progress["success"],2)
            self.assertIn("two-tone cel shading",rows[0]["actual"]["conditioning"]["prompt"])
            self.assertEqual(rows[0]["image_sha256"],hashlib.sha256((root/"out"/rows[0]["image"]).read_bytes()).hexdigest())
            self.assertEqual(rows[0]["review"],dict.fromkeys(RUBRIC,None))


if __name__=="__main__": unittest.main()
