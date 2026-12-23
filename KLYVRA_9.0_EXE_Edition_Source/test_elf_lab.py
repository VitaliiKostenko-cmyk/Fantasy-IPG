import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import json
from elf_lab import make_spec, verified_public, verified_local, run, STRENGTHS
class ElfLabTests(unittest.TestCase):
    def test_public_control_hash(self):
        p,prompt,scope=verified_public()
        self.assertTrue(p.is_file())
        self.assertEqual(scope,"existing_public_reference_control")
        self.assertIn("warm brown skin",prompt)
    def test_paired_trials_only_change_strength_and_case(self):
        a=make_spec("reference.png","prompt","retain","bfloat16")
        b=make_spec("reference.png","prompt","refine","bfloat16")
        x,y=a["cases"][0],b["cases"][0]
        self.assertEqual(x.pop("id"),"retain")
        self.assertEqual(y.pop("id"),"refine")
        self.assertEqual(x["options"].pop("strength"),STRENGTHS["retain"])
        self.assertEqual(y["options"].pop("strength"),STRENGTHS["refine"])
        self.assertEqual(a,b)
        self.assertFalse(x["options"]["draft"])
        self.assertFalse(x["options"]["preserve_alpha"])
    def test_local_review_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"reviews.json"
            p.write_text(json.dumps([{"sample_id":"unapproved","source_family":"klyvra_dark_elf_design"}]))
            with self.assertRaises(ValueError):verified_local(p,"unapproved")
    def test_preflight_blocks_unavailable_resources(self):
        src,prompt,scope=verified_public()
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"trial"
            with self.assertRaises(RuntimeError):
                run(src,prompt,scope,out,"retain",preflight=lambda:{"error":"RAM"})
            self.assertTrue((out/"preflight.json").is_file())
            self.assertFalse((out/"reference.png").exists())
    def test_no_fake_completion(self):
        src,prompt,scope=verified_public()
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RuntimeError):
                run(src,prompt,scope,Path(d)/"trial","retain",preflight=lambda:{"selected_dtype":"bfloat16"},
                    runner=lambda *a,**k:[{"case":"retain","seed":137,"error":"no model"}])
            data=json.loads((Path(d)/"trial/review.json").read_text())
            self.assertFalse(data["approved_for_training"])
            self.assertFalse(data["approved_for_game"])
if __name__=="__main__":
    unittest.main()
