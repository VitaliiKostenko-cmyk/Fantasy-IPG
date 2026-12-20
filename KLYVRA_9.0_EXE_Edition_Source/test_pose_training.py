import json
from pathlib import Path
import tempfile
import unittest
from PIL import Image
from pose_guides import joints, bone_lengths, draw_guide, prepare, POSES, POSE_MODEL
from lora_dataset import prepare as prepare_dataset
from lora_train_plan import make_plan
from lora_review import make_manifest, ART_DIMENSIONS, digest, review_template, training_candidate
from sprite_matte import save_candidate
from sprite_layout import save_layout
from original_lora_intake import draft, approve
from sprite_quality import RUBRIC
from local_engine import STYLE_ID


class PoseTrainingTests(unittest.TestCase):
    def test_same_bones_all_poses(self):
        base=bone_lengths(joints("neutral"))
        for pose in POSES:
            self.assertEqual(base,bone_lengths(joints(pose)))
            self.assertEqual(draw_guide(pose).size,(768,1152))
    def test_different_poses_and_canvas(self):
        self.assertNotEqual(draw_guide("neutral").tobytes(),draw_guide("alert").tobytes())
        with self.assertRaises(ValueError): draw_guide("bad")
        with self.assertRaises(ValueError): draw_guide("neutral",(123,512))
    def test_pose_manifest(self):
        with tempfile.TemporaryDirectory() as t:
            base=Path(t)
            ref=base/"ref.png";Image.new("RGBA",(128,256),(20,40,60,255)).save(ref)
            manifest=prepare(base/"guides","original adult elf in opaque travel outfit",ref)
            data=json.loads(manifest.read_text())
            self.assertEqual(data["profiles"][0]["config"]["control_model"],POSE_MODEL)
            self.assertEqual(len(data["cases"]),3)
            for row in data["cases"]:
                self.assertEqual(row["options"]["identity"],"identity.png")
                self.assertTrue((manifest.parent/row["options"]["control"]).is_file())
    def test_lora_pose_comparison(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); lora=root/"example.safetensors"; lora.write_bytes(b"fixture")
            data=json.loads(prepare(root/"comparison","original adult courier",lora=lora,
                                    compare_lora=True).read_text())
            profiles=data["profiles"]
            self.assertEqual(len(profiles),4)
            self.assertNotIn("lora",profiles[0]["config"])
            self.assertEqual([p["config"]["lora_scale"] for p in profiles[1:]],[.5,.8,1.])
            self.assertTrue(all(p["config"]["control_model"]==POSE_MODEL for p in profiles))
            self.assertTrue(all(c["prompt"].startswith("Full body,") for c in data["cases"]))
            self.assertEqual(len(data["cases"]),3)
            with self.assertRaises(ValueError):
                prepare(root/"bad","original adult courier",compare_lora=True)

    def test_review_template_no_automatic_approval(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); image=root/"sprite.png"
            Image.new("RGB",(128,256),"navy").save(image)
            data=[{"image":image.name,"actual":{"style_profile":STYLE_ID},"image_sha256":digest(image)},
                  {"error":"failed"}, {"image":"unrelated.png","actual":{"style_profile":None}}]
            results=root/"results.json";results.write_text(json.dumps(data))
            output=root/"review.json";rows=review_template(results,output)
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]["decision"],"pending")
            self.assertIsNone(rows[0]["rights"])
            self.assertTrue(all(v is None for v in rows[0]["art_scores"].values()))
            with self.assertRaisesRegex(ValueError,"decision"):
                make_manifest(results,output,root/"manifest.json")
            with self.assertRaises(FileExistsError):
                review_template(results,output)

    def test_smoke_cannot_enter_lora_training(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); image=root/"smoke.png"
            Image.new("RGB",(128,256),"white").save(image)
            rows=[{"image":image.name,"purpose":"smoke","actual":{"style_profile":STYLE_ID}}]
            results=root/"results.json";results.write_text(json.dumps(rows))
            decisions=root/"decisions.json"
            self.assertEqual(review_template(results,root/"template.json"),[])
            decisions.write_text(json.dumps([{"file":image.name,"decision":"approved"}]))
            with self.assertRaisesRegex(ValueError,"smoke"):
                make_manifest(results,decisions,root/"approved.json")

    def test_reviewed_dataset_filters_and_binds_images(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); rows=[]; approvals=[]
            for i in range(3):
                image=root/f"{i}.png"
                Image.new("RGB",(128,256),(i,20,30)).save(image)
                rows.append({"image":image.name,"actual":{"style_profile":STYLE_ID,"size":[128,256]},
                             "profile":"sdxl","case":str(i),"seed":42,"image_sha256":digest(image)})
                approvals.append({"file":image.name,"sha256":digest(image),
                                  "decision":"approved" if i<2 else "rejected",
                                  "rights":"owned","permission_note":"synthetic test fixture",
                                  "reviewer":"fixture","group":str(i),"caption":"test",
                                  "scores":dict.fromkeys(RUBRIC,4),"art_scores":dict.fromkeys(ART_DIMENSIONS,4)})
            results=root/"results.json";results.write_text(json.dumps(rows))
            decisions=root/"decisions.json";decisions.write_text(json.dumps(approvals))
            manifest=root/"manifest.json"
            self.assertEqual(len(make_manifest(results,decisions,manifest)),2)
            self.assertEqual(prepare_dataset(manifest,root/"dataset",resolution=512)["counts"],
                             {"train":1,"validation":1})
            Image.new("RGB",(128,256),(90,20,30)).save(root/"0.png")
            with self.assertRaisesRegex(ValueError,"changed"):
                make_manifest(results,decisions,root/"second.json")
            with self.assertRaisesRegex(ValueError,"changed"):
                prepare_dataset(manifest,root/"dataset2",resolution=512)
            approvals[0]["sha256"]=digest(root/"0.png")
            decisions.write_text(json.dumps(approvals))
            with self.assertRaisesRegex(ValueError,"since generation"):
                make_manifest(results,decisions,root/"replaced.json")
            rows[0]["image_sha256"]=approvals[0]["sha256"]
            results.write_text(json.dumps(rows))
            approvals[0]["art_scores"]["proportions"]=2
            decisions.write_text(json.dumps(approvals))
            with self.assertRaisesRegex(ValueError,"criterion"):
                make_manifest(results,decisions,root/"third.json")

    def test_training_requires_verified_final_sprite(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); raw=root/"raw.png"
            im=Image.new("RGB",(128,256),"white")
            im.paste("navy",(48,16,80,240));im.save(raw)
            row={"image":raw.name,"image_sha256":digest(raw),"actual":{"style_profile":STYLE_ID,"size":[128,256]},
                 "profile":"sdxl","case":"fixture","seed":42,
                 "requested_postprocess":{"matte":True,"layout":True}}
            results=root/"results.json";results.write_text(json.dumps([row]))
            self.assertEqual(review_template(results,root/"blocked.json"),[])
            with self.assertRaisesRegex(ValueError,"missing"):
                training_candidate(root,row)
            matte=root/"m.png";layout=root/"l.png"
            row["matte"]=save_candidate(raw,matte)|{"image":matte.name}
            row["layout"]=save_layout(matte,layout)|{"image":layout.name}
            results.write_text(json.dumps([row]))
            review=review_template(results,root/"review.json")[0]
            self.assertEqual(review["file"],layout.name)
            self.assertEqual(review["raw_file"],raw.name)
            self.assertEqual(review["sha256"],digest(layout))
            row["layout"]["warnings"]=["possible_framed_scene"]
            with self.assertRaisesRegex(ValueError,"warnings"):
                training_candidate(root,row)
            row["layout"]["warnings"]=[]
            row["layout_error"]="layout failed"
            with self.assertRaisesRegex(ValueError,"failed"):
                training_candidate(root,row)
            del row["layout_error"]
            Image.new("RGBA",(640,960),"red").save(layout)
            with self.assertRaisesRegex(ValueError,"changed"):
                training_candidate(root,row)

    def test_external_original_intake_requires_rights_and_approval(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);files=[]
            for i in range(2):
                name=f"original{i}.png";files.append(name)
                im=Image.new("RGBA",(128,256))
                im.paste((20+i,30,50,255),(48,16,80,240));im.save(root/name)
            decisions=root/"review.json"
            rows=draft(root,files,decisions)
            self.assertIsNone(rows[0]["rights"])
            with self.assertRaisesRegex(ValueError,"approval"):
                approve(decisions,root/"manifest.json")
            for i,row in enumerate(rows):
                row.update(decision="approved", rights="owned",
                           permission_note="synthetic test fixture", provenance="created by unit test",
                           reviewer="fixture", group=str(i), caption="original fixture",
                           scores=dict.fromkeys(RUBRIC,4),art_scores=dict.fromkeys(ART_DIMENSIONS,4))
            rows[0]["provenance"]=""
            decisions.write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError,"origin"):
                approve(decisions,root/"manifest.json")
            rows[0]["provenance"]="created by test"
            decisions.write_text(json.dumps(rows))
            output=root/"manifest.json"
            self.assertEqual(len(approve(decisions,output)),2)
            audit=prepare_dataset(output,root/"dataset",resolution=512)
            self.assertEqual(audit["counts"],{"train":1,"validation":1})
            self.assertTrue(all(e["review"]["provenance"] for e in audit["entries"]))

    def test_caption_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); entries=[]
            for i in range(2):
                name=f"{i}.png";Image.new("RGB",(128,128),(i,20,30)).save(root/name)
                entries.append({"file":name,"group":str(i),"caption":"original fixture",
                                "rights":"owned","permission_note":"test"})
            manifest=root/"manifest.json";manifest.write_text(json.dumps(entries))
            dataset=root/"dataset";prepare_dataset(manifest,dataset,resolution=512)
            trainer=root/"train_text_to_image_lora_sdxl.py";trainer.write_text("# test")
            metadata=dataset/"train/metadata.jsonl"
            row=json.loads(metadata.read_text());row["text"]="tampered caption"
            metadata.write_text(json.dumps(row)+"\n")
            with self.assertRaisesRegex(ValueError,"Caption differs"):
                make_plan(dataset,trainer,root/"out")

    def test_lora_plan(self):
        with tempfile.TemporaryDirectory() as t:
            base=Path(t); entries=[]
            for i in range(3):
                name=f"{i}.png";Image.new("RGB",(128,128),(i,20,30)).save(base/name)
                entries.append({"file":name,"group":str(i),"caption":"synthetic fixture","rights":"owned","permission_note":"created for test"})
            manifest=base/"manifest.json";manifest.write_text(json.dumps(entries))
            dataset=base/"dataset";prepare_dataset(manifest,dataset,resolution=512)
            trainer=base/"train_text_to_image_lora_sdxl.py";trainer.write_text("# fixture, not executed")
            plan=make_plan(dataset,trainer,base/"out",rank=8,steps=20)
            self.assertIn("--rank",plan["args"])
            self.assertIn(str((dataset/"train").resolve()),plan["args"])
            self.assertNotIn("--push_to_hub",plan["args"])
            with self.assertRaises(ValueError): make_plan(dataset,trainer,dataset/"out")
            audit=dataset/"dataset_audit.json";a=json.loads(audit.read_text())
            a["entries"][0]["rights"]="unknown";audit.write_text(json.dumps(a))
            with self.assertRaises(ValueError):make_plan(dataset,trainer,base/"out")


if __name__=="__main__": unittest.main()
