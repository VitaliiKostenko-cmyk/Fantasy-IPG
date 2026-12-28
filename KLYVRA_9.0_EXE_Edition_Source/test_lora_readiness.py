import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from PIL import Image, ImageDraw
from lora_readiness import readiness

class ReadinessTest(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.records=[]
        for i,color in enumerate(("purple","red")):
            image=self.root/f"{i}.png"
            im=Image.new("RGBA",(128,192))
            d=ImageDraw.Draw(im);d.rectangle((35,12,92,176),fill=color);d.rectangle((35,60,92,94),fill="gold")
            im.save(image)
            caption=self.root/f"{i}.txt"; caption.write_text("original character")
            h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
            self.records.append({"sample_id":str(i),"file":image.name,"caption_file":caption.name,
              "prepared_sha256":h(image),"caption_sha256":h(caption),"size":[128,192],
              "original_source_sha256":h(image),"source_family":f"family{i}",
              "role":"original_single_character","rights_confirmed":True,"rights":"owned",
              "permission_note":"Test authorization","approved_for_training":True,"reviewer":"Test reviewer"})

    def test_all_requirements_met(self):
        r=readiness(self.records,self.root)
        self.assertTrue(r["ready_for_training"])
        self.assertEqual(len(r["training_manifest"]),2)

    def test_pending_and_same_lineage_blocked(self):
        self.records[1]["rights_confirmed"]=False
        r=readiness(self.records,self.root)
        self.assertFalse(r["ready_for_training"])
        self.assertEqual(r["eligible_sample_count"],1)
        self.assertEqual(r["training_manifest"],[])
        self.records[1]["rights_confirmed"]=True
        self.records[1]["source_family"]=self.records[0]["source_family"]
        r=readiness(self.records,self.root)
        self.assertFalse(r["ready_for_training"])
        self.assertIn("at_least_two_independent_source_families_required",r["blockers"])

    def test_same_original_source_conflicting_families_held(self):
        self.records[1]["original_source_sha256"]=self.records[0]["original_source_sha256"]
        r=readiness(self.records,self.root)
        self.assertIn("original_source_family_conflict",r["blockers"])
        self.assertEqual(r["eligible_sample_count"],0)
        self.assertFalse(r["ready_for_training"])
        self.assertFalse(r["training_manifest"])

    def test_nested_derivative_metadata_cannot_inherit_approval(self):
        r=self.records[1]
        r["import_sha256"]=r["prepared_sha256"]
        r["generated_candidate"]={"raw_sha256":r["original_source_sha256"],"candidate_sha256":r["import_sha256"],
                                  "actual":{"mode":"edit","reference_pixel_sha256":"a"*64}}
        result=readiness(self.records,self.root)
        self.assertIn("derivative_not_independent",result["reviews"][1]["blockers"])
        self.assertFalse(result["ready_for_training"])

    def test_full_frame_reference_and_draft_lineage(self):
        from lora_readiness import derivative_candidate
        self.assertTrue(derivative_candidate({"parent_eye_sha256":"a"*64}))
        self.assertTrue(derivative_candidate({"parent_profile_sha256":"a"*64}))
        self.assertTrue(derivative_candidate({"parent_identity_sha256":"a"*64}))
        self.assertTrue(derivative_candidate({"actual":{"composition_draft":True}}))
        self.assertTrue(derivative_candidate({"actual":{"draft_pixel_sha256":"a"*64}}))
        self.assertFalse(derivative_candidate({"actual":{"mode":"text"}}))

    def test_modified_caption_or_generated_art_blocked(self):
        self.records[1]["role"]="generated_derivative"
        (self.root/"0.txt").write_text("changed")
        r=readiness(self.records,self.root)
        self.assertEqual(r["eligible_sample_count"],0)
        self.assertEqual(r["training_manifest"],[])

if __name__=="__main__": unittest.main()
