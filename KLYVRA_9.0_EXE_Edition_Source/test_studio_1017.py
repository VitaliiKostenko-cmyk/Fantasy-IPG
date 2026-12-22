"""Roster review integrity and local per-profile LoRA intake."""
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4
from PIL import Image
from character_profiles import ProfileReferences,profile_prompt,profile_sha256,profile_record,STYLE_LOCK,profile_ids,preferred_draft
from profile_review import profile_progress,roster_progress_text,palette_advice
from studio_assets import SpriteLibrary,atomic_json,digest
from studio_lora import TrainingStudio
from studio_sprite_qc import inspect_sprite
from studio_dialog import parse
from test_studio_1010 import figure,Tok
from types import SimpleNamespace
from local_engine import bounded_prompts

class Review1017(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.library=SpriteLibrary(self.root/"sprites",self.root/"journal.json",None)
    def tearDown(self):self.tmp.cleanup()

    def candidate(self,key="guard",view="front",pose="neutral", *,wrong=False):
        im=figure(True); path=self.library.output/(uuid4().hex+".png");im.save(path)
        report=inspect_sprite(im)
        self.assertTrue(report["passed"],report["issues"])
        sha=profile_sha256(key)
        report.update(candidate_sha256=digest(path),generation={
            "character_profile":key,"character_profile_sha256":sha,
            "character_style_lock":STYLE_LOCK,"requested_view":"back" if wrong else view,
            "requested_pose":pose,"composition_draft":False})
        atomic_json(path.with_suffix(".json"),report)
        row=self.library.record(path,profile_prompt(key,view,pose),conditioning={
            "character_profile":key,"profile_sha256":sha,"style_lock":STYLE_LOCK,
            "view":view,"pose":pose})
        return row,path

    def test_unique_approval_slots_and_pending_rejected(self):
        a,_=self.candidate();b,_=self.candidate();c,_=self.candidate(view="side")
        d,_=self.candidate(view="back");self.library.review(d["id"],False)
        for row in (a,b):self.library.review(row["id"],True)
        r=profile_progress(self.library,"guard")
        self.assertEqual((r["target_slots"],r["approved_slots"],r["pending_slots"]),(12,1,1))
        self.assertEqual(profile_progress(self.library,"witch")["approved_slots"],0)
        for key in profile_ids():self.assertIn(key,roster_progress_text(self.library))

    def test_changed_file_and_bad_provenance_cannot_count(self):
        a,path=self.candidate(); self.library.review(a["id"],True)
        path.write_bytes(path.read_bytes()+b"changed")
        b,_=self.candidate(view="side",wrong=True);self.library.review(b["id"],True)
        r=profile_progress(self.library,"guard")
        self.assertEqual(r["approved_slots"],0)
        self.assertEqual(r["invalid_candidates"],2)

    def test_palette_advice_is_not_an_identity_claim(self):
        a=figure(True);b=Image.new("RGBA",(a.width*2,a.height*2))
        b.paste(a,(50,70))
        self.assertEqual(palette_advice(a,b)["intersection"]["whole"],1)
        red=Image.new("RGBA",a.size,(255,0,0));red.putalpha(a.getchannel("A"))
        r=palette_advice(a,red)
        self.assertTrue(r["possible_color_drift"]);self.assertTrue(r["advisory_only"])
        self.assertFalse(r["identity_verified"]);self.assertFalse(r["style_verified"])

    def test_profile_reference_pending_and_duplicate_family(self):
        source=self.root/"original.png";figure(True).save(source)
        refs=ProfileReferences(self.root/"refs");refs.attach("guard",source)
        s=TrainingStudio(self.root/"lora")
        row=s.stage_profile_reference(refs,"guard","original adult guard in medieval clothes")
        self.assertEqual(row["source_family"],profile_record("guard")["source_family"])
        self.assertFalse(row["rights_confirmed"]);self.assertFalse(row["approved_for_training"])
        self.assertEqual(row["style_review_status"],"pending")
        self.assertEqual(row["sample_id"],s.stage_profile_reference(refs,"guard","same original")["sample_id"])
        refs.attach("witch",source)
        with self.assertRaises(ValueError):s.stage_profile_reference(refs,"witch","duplicate")
        approved=s.review(row["sample_id"],"owned","test fixture approval")
        self.assertTrue(approved["approved_for_training"])
        self.assertFalse(s.status()["ready_for_training"])
        rows=s.load();rows[0]["profile_reference"]["profile_sha256"]="0"*64;s.save(rows)
        self.assertFalse(s.status()["ready_for_training"])
        with self.assertRaises(ValueError):s.review(row["sample_id"],"owned","test")

    def test_clothed_and_compact_prompt_anchors_both_encoders(self):
        pipe=SimpleNamespace(tokenizer=Tok(),tokenizer_2=Tok())
        for key in profile_ids():
            for view in ("front","threequarter","side","back"):
                args=bounded_prompts(pipe,profile_prompt(key,view,"neutral"),True,True,view=view,pose="neutral",profile_id=key)
                for name in ("prompt","prompt_2"):
                    self.assertIn("fully clothed",args[name])
                    self.assertIn("compact adult proportions",args[name])
                    self.assertIn("cel shading",args[name])

    def test_guard_costume_route_and_gender_negative(self):
        self.assertTrue(preferred_draft("guard","front",False))
        self.assertTrue(preferred_draft("klyvra_dark_elf","front",False))
        self.assertFalse(preferred_draft("witch","front",True))
        args=bounded_prompts(SimpleNamespace(tokenizer=Tok(),tokenizer_2=Tok()),profile_prompt("guard","front","neutral"),True,True,view="front",pose="neutral",profile_id="guard")
        self.assertIn("male character",args["negative_prompt_2"])
        self.assertIn("drawn sword",args["negative_prompt_2"])

    def test_dialog(self):
        self.assertEqual(parse("Стан профілів")[0],"roster_progress")
        self.assertEqual(parse("Стан профілю guard"),("profile_progress",("guard",)))
        self.assertEqual(parse("Додай референс профілю guard до LoRA: original clothes")[0],"lora_stage_profile")

if __name__=="__main__":unittest.main()
