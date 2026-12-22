"""Real-run follow-up: differentiated original costume conditioning, shadow QC and nine-case coverage."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from PIL import Image,ImageChops,ImageDraw
from composition_draft import make_draft,PROFILE_PALETTES,DRAFT_VIEWS,DRAFT_POSES
from character_profiles import profile_ids,profile_prompt,profile_record,preferred_draft
from local_engine import bounded_prompts,qc_retry_negative
from studio_sprite_qc import inspect_sprite,apply_profile_floor_gate
from lora_dataset import reject_known_bad_sample
from test_studio_1010 import Tok,figure

ROOT=Path(__file__).parent
class Studio1019(unittest.TestCase):
    def test_all_nine_guide_poses_are_within_margin(self):
        shapes=set()
        for key in profile_ids():
            for view in DRAFT_VIEWS:
                for pose in DRAFT_POSES:
                    im=make_draft((640,960),view,pose,wide_margin=True,profile_id=key)
                    diff=ImageChops.difference(im,Image.new("RGB",im.size,PROFILE_PALETTES[key][-1]))
                    box=diff.getbbox()
                    self.assertGreaterEqual(min(box[0],box[1],640-box[2],960-box[3]),24,(key,view,pose))
                    if view=="front" and pose=="neutral":
                        # Palette-independent silhouettes, not just nine recolors.
                        mask=diff.convert("L").point(lambda v:255 if v else 0)
                        shapes.add(mask.tobytes())
            self.assertTrue(preferred_draft(key,"front",False))
            self.assertFalse(preferred_draft(key,"front",True))
        self.assertGreaterEqual(len(shapes),7)

    def test_encoder_two_prioritizes_costume_and_architecture_negative(self):
        pipe=SimpleNamespace(tokenizer=Tok(),tokenizer_2=Tok())
        for key in profile_ids():
            prompt=profile_prompt(key,"front","neutral")
            p=bounded_prompts(pipe,prompt,True,True,view="front",pose="neutral",draft=True,profile_id=key)
            self.assertIn(profile_record(key)["wardrobe"][0],p["prompt_2"])
            self.assertIn("cel shading",p["prompt_2"])
            self.assertIn("architecture",p["negative_prompt"])
            self.assertIn("archway",p["negative_prompt_2"])
        p=bounded_prompts(pipe,profile_prompt("klyvra_dark_elf","front","neutral"),True,True,view="front",pose="neutral",draft=True,profile_id="klyvra_dark_elf")
        self.assertIn("fitted plum medieval bodice",p["prompt_2"])
        self.assertIn("lavender skin",p["prompt"])

    def test_floor_fragments_flag_without_removing_boot_or_pixels(self):
        im=figure(True)
        d=ImageDraw.Draw(im)
        d.ellipse((217,370,228,384),fill=(199,205,210,255))
        before=im.tobytes()
        r=apply_profile_floor_gate(im,inspect_sprite(im),profile_id="klyvra_dark_elf",pose="neutral")
        self.assertIn("possible_profile_shadow_fragment",r["issues"])
        self.assertFalse(r["passed"]);self.assertEqual(im.tobytes(),before)
        self.assertIn("cast shadow",qc_retry_negative(r["issues"]))
        self.assertNotIn("possible_profile_shadow_fragment",apply_profile_floor_gate(im,inspect_sprite(im),profile_id="klyvra_dark_elf",pose="seated")["issues"])
        clean=figure(True);ImageDraw.Draw(clean).rectangle((108,350,145,400),fill="#c8c8c8")
        self.assertNotIn("possible_profile_shadow_fragment",apply_profile_floor_gate(clean,inspect_sprite(clean),profile_id="guard",pose="neutral")["issues"])

    def test_review_and_rejected_art_ledger(self):
        r=json.loads((ROOT/'lora_staging/review_run_51046832653.json').read_text())
        self.assertEqual((r['rendered'],r['art_approved']),(3,0))
        self.assertEqual(r['reviewed'][0]['new_profile_floor_qc']['profile_shadow_fragments'][0]['pixels'],358)
        for row in r['reviewed']:
            for im in row['images']:
                with self.assertRaises(ValueError):reject_known_bad_sample(im['sha256'],'other')
                with self.assertRaises(ValueError):reject_known_bad_sample('reencoded',im['pixel_sha256'])

    def test_roster_benchmark_partitions_cover_nine_once(self):
        profiles=[]
        for name in ('benchmark_sdxl_profile.json','benchmark_sdxl_roster_b.json','benchmark_sdxl_roster_c.json'):
            r=json.loads((ROOT/name).read_text())
            self.assertEqual(len(r['cases']),3)
            for case in r['cases']:
                opts=case['options'];key=opts['profile_id'];profiles.append(key)
                self.assertEqual(case['prompt'],profile_prompt(key,opts['view'],opts['pose']))
                self.assertTrue(opts['draft'])
                self.assertEqual(opts['size'],[640,960])
        self.assertCountEqual(profiles,profile_ids())

if __name__=="__main__":unittest.main()
