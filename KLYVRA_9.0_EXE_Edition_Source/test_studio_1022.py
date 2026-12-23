"""Measured roster defects: human-face cues and attached floor ellipse."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from PIL import Image, ImageDraw, ImageChops
from character_profiles import profile_ids,profile_prompt
from composition_draft import profile_draft_strength,make_draft,PROFILE_PALETTES
from local_engine import bounded_prompts,qc_retry_negative
from profile_review import guide_advice
from studio_sprite_qc import inspect_sprite,apply_profile_floor_gate
from test_studio_1010 import figure,Tok
from test_studio_1020 import isolated

class Studio1022(unittest.TestCase):
    def test_operator_and_benchmark_share_profile_strength(self):
        keys=[]
        for name in ("benchmark_sdxl_profile.json","benchmark_sdxl_roster_b.json","benchmark_sdxl_roster_c.json"):
            spec=json.loads(Path(__file__).with_name(name).read_text())
            for c in spec["cases"]:
                o=c["options"];key=o["profile_id"];keys.append(key)
                self.assertEqual(o["strength"],profile_draft_strength(key))
                self.assertLess(profile_draft_strength(key,True),o["strength"])
        self.assertCountEqual(keys,profile_ids())
        self.assertLess(profile_draft_strength("catfolk"),profile_draft_strength("guard"))
    def test_ear_cues_once_per_encoder_and_human_face_priority(self):
        pipe=SimpleNamespace(tokenizer=Tok(),tokenizer_2=Tok())
        for k,ear in (("catfolk","cat ears"),("rabbitfolk","rabbit ears")):
            args=bounded_prompts(pipe,profile_prompt(k,"front","neutral"),True,True,view="front",pose="neutral",profile_id=k,draft=True)
            for p in ("prompt","prompt_2"):
                self.assertEqual(args[p].count(ear),1,args[p])
                self.assertIn("adult human-faced woman",args[p])
                self.assertIn("visible hair",args[p])
            self.assertIn("cat face" if k=="catfolk" else "hood",args["negative_prompt_2"])
        w=bounded_prompts(pipe,profile_prompt("witch","front","neutral"),True,True,view="front",pose="neutral",profile_id="witch",draft=True)
        self.assertIn("bare feet",w["negative_prompt_2"])
    def test_reviewed_costume_constraints(self):
        pipe=SimpleNamespace(tokenizer=Tok(),tokenizer_2=Tok())
        for key,wardrobe,defect in (("noblewoman","long split plum skirt","short bob"),("bartender","ochre waist apron","knee-high boots")):
            args=bounded_prompts(pipe,profile_prompt(key,"front","neutral"),True,True,view="front",pose="neutral",profile_id=key,draft=True)
            self.assertIn(wardrobe,args["prompt_2"])
            self.assertIn(defect,args["negative_prompt_2"])
        p=Path(__file__).with_name("lora_staging")
        for fn in ("review_run_51124713111.json","review_run_51117664384_retry.json"):
            r=json.loads((p/fn).read_text())
            self.assertTrue(r["complete"]); self.assertEqual(r["rendered"],9)
            self.assertCountEqual([x["profile_id"] for x in r["reviewed"]],profile_ids())
            self.assertEqual(r["art_approved"],0)
            self.assertTrue(all(not x["art_approved"] for x in r["reviewed"]))
    def test_attached_colored_shadow_rejected_not_erased(self):
        clean=figure(True)
        q=apply_profile_floor_gate(clean,inspect_sprite(clean),profile_id="guard",pose="neutral")
        self.assertNotIn("possible_profile_contact_oval",q["issues"])
        # Put the ellipse behind the boots, with an alpha connection to them.
        im=Image.new("RGBA",clean.size)
        ImageDraw.Draw(im).ellipse((47,375,253,407),fill=(166,196,192,255))
        im.alpha_composite(clean)
        before=im.tobytes();q=apply_profile_floor_gate(im,inspect_sprite(im),profile_id="guard",pose="neutral")
        self.assertIn("possible_profile_contact_oval",q["issues"])
        self.assertFalse(q["passed"])
        self.assertEqual(im.tobytes(),before)
        self.assertIn("oval floor shadow",qc_retry_negative(q["issues"]))
        self.assertNotIn("possible_profile_contact_oval",apply_profile_floor_gate(im,inspect_sprite(im),profile_id="guard",pose="seated")["issues"])
    def test_advisory_head_and_foot_color_no_approval(self):
        cat=isolated("catfolk")
        self.assertNotIn("possible_upper_human_complexion_drift",guide_advice(cat,"catfolk","front","neutral")["findings"])
        x,y,X,Y=cat.getchannel("A").getbbox()
        box=(x,y,X,y+round((Y-y)*.24))
        patch=cat.crop(box);dark=Image.new("RGBA",patch.size,(33,24,30));dark.putalpha(patch.getchannel("A"));cat.paste(dark,box)
        before=cat.tobytes()
        r=guide_advice(cat,"catfolk","front","neutral")
        self.assertIn("possible_upper_human_complexion_drift",r["findings"])
        self.assertFalse(r["identity_verified"]);self.assertEqual(cat.tobytes(),before)
        witch=isolated("witch")
        x,y,X,Y=witch.getchannel("A").getbbox();box=(x,Y-round((Y-y)*.10),X,Y)
        patch=witch.crop(box);pale=Image.new("RGBA",patch.size,"#efdfd5");pale.putalpha(patch.getchannel("A"));witch.paste(pale,box)
        r=guide_advice(witch,"witch","front","neutral")
        self.assertIn("possible_closed_footwear_drift",r["findings"]);self.assertFalse(r["anatomy_verified"])

if __name__=="__main__":unittest.main()
