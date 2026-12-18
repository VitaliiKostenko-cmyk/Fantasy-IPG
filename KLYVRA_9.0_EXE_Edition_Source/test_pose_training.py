import json
from pathlib import Path
import tempfile
import unittest
from PIL import Image
from pose_guides import joints, bone_lengths, draw_guide, prepare, POSES, POSE_MODEL
from lora_dataset import prepare as prepare_dataset
from lora_train_plan import make_plan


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
            self.assertIn(str(dataset/"train"),plan["args"])
            self.assertNotIn("--push_to_hub",plan["args"])
            with self.assertRaises(ValueError): make_plan(dataset,trainer,dataset/"out")
            audit=dataset/"dataset_audit.json";a=json.loads(audit.read_text())
            a["entries"][0]["rights"]="unknown";audit.write_text(json.dumps(a))
            with self.assertRaises(ValueError):make_plan(dataset,trainer,base/"out")


if __name__=="__main__": unittest.main()
