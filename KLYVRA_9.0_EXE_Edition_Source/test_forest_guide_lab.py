import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch
from forest_guide_lab import audit,manifest,PROFILE
from character_profiles import profile_sha256
class ForestGuideTest(unittest.TestCase):
    def test_manifest_uses_original_clothed_guide(self):
        case=manifest()["cases"][0];opts=case["options"]
        self.assertEqual(case["seeds"],[211])
        self.assertTrue(opts["draft"] and opts["framing_retry"] and opts["sprite"])
        self.assertFalse(set(opts)&{"reference","identity","control","mask"})
        self.assertGreater(int(opts["steps"]*opts["strength"]),15)
    def test_rejected_portrait_cannot_enter_lora(self):
        with TemporaryDirectory() as tmp:
            item=audit({"quality_gate":{"status":"rejected","reasons":["foreground_touches_border"]}},tmp)
            self.assertEqual(item["status"],"rejected")
            self.assertIn("foreground_touches_border",item["technical_reasons"])
            self.assertFalse(item["training_manifest"])
    def test_valid_guided_candidate_remains_unapproved(self):
        row={"actual":{"family":"sdxl","character_profile":PROFILE,"character_profile_sha256":profile_sha256(PROFILE),
                       "mode":"edit","composition_draft":True,"denoising_trace":[{"step":1}]},
             "quality_gate":{"status":"needs_review","reasons":[]}}
        with TemporaryDirectory() as tmp,patch("forest_guide_lab.training_candidate",return_value=("matte.png","a"*64,"b"*64)):
            r=audit(row,tmp)
            self.assertEqual(r["status"],"needs_art_review")
            self.assertIn("guided_or_conditioned_candidate_not_independent_text_original",r["training_blockers"])
            self.assertFalse(r["approved_for_training"])
            self.assertFalse(r["approved_for_game"])
            self.assertFalse(r["training_manifest"])
