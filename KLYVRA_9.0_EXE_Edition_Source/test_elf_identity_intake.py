import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from elf_identity_intake import stage
from elf_lab import verified_public, sha

class IdentityIntakeTests(unittest.TestCase):
    def test_one_source_is_not_trainable(self):
        # Synthetic review metadata for a unit test only, not a real approval.
        source,prompt,_=verified_public()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            cap=root/"caption.txt"
            cap.write_text("unit-test-caption",encoding="utf-8")
            review=root/"reviews.json"
            review.write_text(json.dumps([{"sample_id":"test","caption_file":cap.name,
                "prepared_sha256":sha(source),"caption_sha256":sha(cap),
                "source_family":"klyvra_dark_elf_design","permission_note":"UNIT TEST ONLY"}]))
            with patch("elf_identity_intake.verified_local",return_value=(source,prompt,"unit_test")):
                a=stage(review,"test",root/"intake")
            self.assertFalse(a["training_ready"])
            self.assertFalse(a["training_performed"])
            self.assertEqual(a["training_manifest"],[])
            self.assertEqual(a["heldout_manifest"],[])
            self.assertEqual(sha(root/"intake/approved_costume_anchor.png"),sha(source))
            self.assertEqual(len(a["planned_views"]),8)
            self.assertTrue(all(x["status"]=="not_generated_not_approved" for x in a["planned_views"]))
            self.assertTrue((root/"intake/HOLD_TRAINING.txt").is_file())
if __name__=="__main__":
    unittest.main()
