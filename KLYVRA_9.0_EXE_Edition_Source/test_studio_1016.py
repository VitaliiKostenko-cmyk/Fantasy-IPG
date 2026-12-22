"""Nine independent original design profiles, fixed art direction and ornament QC."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from PIL import Image,ImageDraw
from character_profiles import (PROFILE_ID,STYLE_LOCK,profile_ids,profile_record,
    profile_sha256,profile_prompt,ProfileReferences,roster_status)
from local_engine import bounded_prompts,qc_retry_negative
from studio_dialog import parse
from studio_sprite_qc import inspect_sprite,apply_profile_floor_gate
from test_studio_1010 import Tok,figure


class Roster1016(unittest.TestCase):
    def test_nine_original_designs_are_independent_and_immutable(self):
        ids=profile_ids()
        self.assertEqual(len(ids),9)
        self.assertEqual(len({profile_record(i)["source_family"] for i in ids}),9)
        self.assertEqual(len({profile_sha256(i) for i in ids}),9)
        # 10.15 local reference manifests remain readable.
        self.assertEqual(profile_sha256(PROFILE_ID),"d1738390340d46ef808d96302587001b9589c75c442c6c90e30ba5832d554d4c")
        for key in ids:
            p=profile_record(key)
            p["wardrobe"].clear()
            self.assertTrue(profile_record(key)["wardrobe"])
            for view in ("front","threequarter","side","back"):
                for pose in ("neutral","alert","seated"):
                    text=profile_prompt(key,view,pose)
                    self.assertIn("cel shading",text)
                    self.assertIn("adult",text)
                    self.assertIn("boots",text)
                    self.assertEqual(" eyes" in text,view!="back")
                    self.assertEqual(parse(f"Згенеруй профіль {key} ракурс {view} поза {pose}")[1],(key,view,pose))

    def test_encoder_priorities_for_all_profiles_and_back_view(self):
        pipe=SimpleNamespace(tokenizer=Tok(),tokenizer_2=Tok())
        for key in profile_ids():
            for view in ("front","threequarter","side","back"):
                prompt=profile_prompt(key,view,"neutral")
                args=bounded_prompts(pipe,prompt,True,True,view=view,pose="neutral",profile_id=key)
                for field in ("prompt","prompt_2"):
                    text=args[field]
                    self.assertIn("cel shading",text)
                    self.assertIn("boots",text)
                    if key in ("rabbitfolk","catfolk"):
                        self.assertIn("rabbit ears" if key=="rabbitfolk" else "cat ears",text)
                        self.assertIn("adult human",text)
                    else:
                        self.assertIn(profile_record(key)["identity"][0],text)
                    self.assertLessEqual(len(text.split()),75)
                    if view=="back":self.assertNotIn(" eyes",text)
                self.assertIn("floor ornament",args["negative_prompt"])

    def test_roster_reference_isolation_and_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/"source.png";figure(True).save(source)
            store=ProfileReferences(root/"refs")
            store.attach("guard",source)
            self.assertIsNotNone(store.get("guard"))
            self.assertIsNone(store.get("witch"))
            self.assertIsNone(store.get(PROFILE_ID))
            status=roster_status(store)
            self.assertIn(STYLE_LOCK,status)
            self.assertIn("guard — локальний референс",status)
            self.assertIn("witch — текстовий проєкт",status)
            store.get("guard")[0].write_bytes(b"tamper")
            self.assertIn("guard — референс змінений",roster_status(store))
            with self.assertRaises(ValueError):store.get("../guard")

    def test_floor_ornament_no_erasing_and_scope(self):
        im=figure(True); d=ImageDraw.Draw(im)
        # Paired pale expanding arcs outside the dark boots.
        d.polygon([(41,399),(48,370),(98,340),(105,355),(61,394),(41,400)],fill="#cab4c6")
        d.polygon([(259,399),(252,370),(202,340),(195,355),(239,394),(259,400)],fill="#cab4c6")
        before=im.tobytes()
        r=apply_profile_floor_gate(im,inspect_sprite(im),profile_id=PROFILE_ID,pose="neutral")
        self.assertIn("possible_profile_floor_ornament",r["issues"])
        self.assertEqual(im.tobytes(),before)
        self.assertFalse(r["passed"])
        self.assertIn("floor ornament",qc_retry_negative(r["issues"]))
        for key,pose in (("guard","neutral"),(PROFILE_ID,"seated")):
            self.assertNotIn("possible_profile_floor_ornament",apply_profile_floor_gate(im,inspect_sprite(im),profile_id=key,pose=pose)["issues"])
        clean=figure(True)
        self.assertNotIn("possible_profile_floor_ornament",apply_profile_floor_gate(clean,inspect_sprite(clean),profile_id=PROFILE_ID,pose="neutral")["issues"])

if __name__=="__main__": unittest.main()
