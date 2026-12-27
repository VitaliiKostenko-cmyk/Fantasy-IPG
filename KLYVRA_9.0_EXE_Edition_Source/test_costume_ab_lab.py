import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from costume_ab_lab import evaluate,TRIALS
from costume_detail_lab import source

class FakeEdit:
    def __init__(self):self.calls=[]
    def render(self,prompt,status,**kw):
        self.calls.append(kw)
        self.last_run={"family":"sdxl","mode":"edit","seed":kw["seed"],"img2img_strength":kw["strength"],
                       "denoising_trace":[{"step":1}]}
        return Image.new("RGB",kw["reference"].size,"#805770")

class CostumeABTest(unittest.TestCase):
    def test_two_variants_same_source_seed_and_mask(self):
        im=source()
        for name in TRIALS:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                host=FakeEdit(); rows=evaluate(host,im,name,tmp)
                self.assertEqual(len(rows),2)
                self.assertTrue(json.loads((Path(tmp)/"ab.json").read_text())["complete"])
                self.assertEqual(host.calls[0]["seed"],host.calls[1]["seed"])
                self.assertEqual(host.calls[0]["reference"].tobytes(),host.calls[1]["reference"].tobytes())
                self.assertEqual(rows[0]["mask_sha256"],rows[1]["mask_sha256"])
                self.assertNotEqual(rows[0]["strength"],rows[1]["strength"])
                for row in rows:
                    self.assertTrue(row["metrics"]["alpha_exact"])
                    self.assertTrue(row["metrics"]["unchanged_outside_mask"])
                    self.assertFalse(row["approved_for_training"])
                    self.assertFalse(row["approved_for_game"])

    def test_missing_evidence_cannot_create_candidate(self):
        class NoTrace(FakeEdit):
            def render(self,*a,**kw):
                edit=super().render(*a,**kw);self.last_run["denoising_trace"]=[];return edit
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):evaluate(NoTrace(),source(),"tailor",tmp)
            self.assertFalse((Path(tmp)/"a").exists())
