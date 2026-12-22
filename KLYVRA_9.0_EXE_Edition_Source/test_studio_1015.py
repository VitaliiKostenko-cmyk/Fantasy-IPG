"""Regression tests for the approved original character and pale floor residue."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock
from PIL import Image,ImageDraw
from character_profiles import PROFILE_ID, profile_record,profile_sha256,profile_prompt,ProfileReferences
from studio_dialog import parse
from local_engine import bounded_prompts,LocalEngine,EngineConfig,qc_retry_negative
from studio_sprite_qc import inspect_sprite,apply_floor_residue_gate
from test_studio_1010 import Tok,figure

class ApprovedProfile1015(unittest.TestCase):
    def test_profile_is_immutable_and_wardrobe_locked(self):
        p=profile_record(PROFILE_ID);p["wardrobe"][0]="modern dress"
        self.assertNotEqual(p,profile_record(PROFILE_ID))
        for view in ("front","threequarter","side","back"):
            for pose in ("neutral","alert","seated"):
                x=profile_prompt(PROFILE_ID,view,pose)
                self.assertIn("plum gold-trimmed asymmetric long cape",x)
                self.assertIn("tall laced purple boots",x)
                self.assertEqual("magenta eyes" in x,view!="back")
        with self.assertRaises(ValueError):profile_prompt("unknown","front","neutral")
    def test_dialog_and_encoder_constraints(self):
        self.assertEqual(parse("Згенеруй профіль klyvra_dark_elf ракурс три-чверті поза стоячи"),("profile_sprite",(PROFILE_ID,"threequarter","neutral")))
        self.assertEqual(parse("Збережи референс профілю klyvra_dark_elf"),("profile_reference",(PROFILE_ID,)))
        self.assertEqual(parse("Профілі персонажів")[0],"character_profiles")
        self.assertNotEqual(parse("Згенеруй профіль klyvra_dark_elf ракурс спереду поза стоячи: інший одяг")[0],"profile_sprite")
        pipe=SimpleNamespace(tokenizer=Tok(),tokenizer_2=Tok())
        args=bounded_prompts(pipe,profile_prompt(PROFILE_ID,"front","neutral"),True,True,draft=True,view="front",pose="neutral",profile_id=PROFILE_ID)
        for key in ("prompt","prompt_2"):
            self.assertIn("long cape",args[key]);self.assertIn("tall laced purple boots",args[key])
            self.assertLessEqual(len(args[key].split()),75)
        self.assertIn("lavender skin",args["prompt"]);self.assertIn("wrong costume",args["negative_prompt"])
        with self.assertRaises(ValueError):
            bounded_prompts(pipe,"different costume",True,True,view="front",pose="neutral",profile_id=PROFILE_ID)
    def test_local_reference_persistence_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/"source.png";figure(detail=True).save(source)
            store=ProfileReferences(root/"profiles");r=store.attach(PROFILE_ID,source)
            self.assertFalse(r["approved_for_training"])
            path,sha=ProfileReferences(root/"profiles").get(PROFILE_ID)
            self.assertEqual(sha,r["sha256"])
            self.assertEqual(Image.open(path).tobytes(),Image.open(source).tobytes())
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):store.get(PROFILE_ID)
    def test_profile_invalid_prompt_rejected_before_render(self):
        e=LocalEngine(EngineConfig())
        with patch.object(e,"render") as render:
            with self.assertRaises(ValueError):e.generate_checked("different clothes",view="front",pose="neutral",profile_id=PROFILE_ID)
            render.assert_not_called()
    def test_pale_floor_residue_flag_without_erasing(self):
        im=figure(detail=True)
        ImageDraw.Draw(im).ellipse((90,380,188,389),fill="#d3ccc5")
        before=im.tobytes();r=apply_floor_residue_gate(im,inspect_sprite(im),pose="neutral")
        self.assertIn("possible_pale_floor_residue",r["issues"])
        self.assertEqual(im.tobytes(),before);self.assertFalse(r["passed"])
        self.assertIn("floor",qc_retry_negative(["possible_pale_floor_residue"]))
        self.assertNotIn("possible_pale_floor_residue",apply_floor_residue_gate(im,inspect_sprite(im),pose="seated")["issues"])
        # Light tall boots alone are not a shallow horizontal strip.
        boot=figure(detail=True)
        d=ImageDraw.Draw(boot);d.rectangle((108,315,145,400),fill="#d3ccc5");d.rectangle((155,315,192,400),fill="#d3ccc5")
        self.assertNotIn("possible_pale_floor_residue",apply_floor_residue_gate(boot,inspect_sprite(boot),pose="neutral")["issues"])
    def test_actual_review_rechecks_shadow(self):
        review=json.loads(Path(__file__).with_name("lora_staging").joinpath("review_run_50911144173.json").read_text())
        self.assertEqual(review["art_approved"],0)
        self.assertIn("possible_pale_floor_residue",review["reviewed"][1]["technical_recheck"]["issues"])
    def test_same_family_still_not_ready(self):
        r=json.loads(Path(__file__).with_name("lora_staging").joinpath("current_studio_readiness.json").read_text())
        self.assertEqual(r["eligible_sample_count"],2);self.assertEqual(r["independent_source_family_count"],1)
        self.assertFalse(r["ready_for_training"])

if __name__=="__main__":unittest.main()
