"""Candidate-only tinted matte repair, detached marks and VRAM pressure."""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from PIL import Image,ImageDraw
from test_studio_1014 import fixture
from test_studio_1010 import Tok,figure
from test_studio_1023 import TrimCuda
from test_graphics_generation import Factory,FakeGenerator
from sprite_matte import matte_plain_background
from enclosed_gap_repair import repair_enclosed_gaps
from studio_sprite_qc import inspect_sprite,apply_profile_floor_gate
from local_engine import LocalEngine,EngineConfig,bounded_prompts,qc_retry_negative
from character_profiles import profile_ids,profile_prompt
from composition_draft import DRAFT_REVISION,PROFILE_STRENGTH

class Studio1024(unittest.TestCase):
    def test_paired_tint_only_and_no_color_change(self):
        bg=(221,234,237)
        raw=fixture()
        raw.putdata([bg if p==(253,253,253) else p for p in raw.getdata()])
        d=ImageDraw.Draw(raw)
        d.rectangle((188,135,224,231),fill="#583367")
        d.rectangle((202,158,216,211),fill=bg)
        im,info=matte_plain_background(raw)
        out,qc,mask,audit=repair_enclosed_gaps(im,info["background_rgb"],pose="neutral",profile_id="catfolk")
        self.assertTrue(audit["applied"],audit)
        self.assertEqual(audit["removed_pixels"],1620)
        self.assertEqual(out.getpixel((90,180))[3],0)
        self.assertEqual(out.getpixel((205,180))[3],0)
        self.assertEqual(out.getpixel((145,180))[3],255)
        self.assertEqual(out.convert("RGB").tobytes(),im.convert("RGB").tobytes())
        self.assertFalse(audit["approved_for_training"])
        for key in ("guard",None):
            refused,_,_,a=repair_enclosed_gaps(im,info["background_rgb"],pose="neutral",profile_id=key)
            self.assertFalse(a["applied"]);self.assertEqual(refused.tobytes(),im.tobytes())
        d.rectangle((202,158,216,211),fill="#583367")
        single,info=matte_plain_background(raw)
        refused,qc,_,a=repair_enclosed_gaps(single,info["background_rgb"],pose="neutral",profile_id="catfolk")
        self.assertFalse(a["applied"]);self.assertEqual(refused.tobytes(),single.tobytes())
        self.assertIn("possible_enclosed_background",qc["issues"])
    def test_mark_gate_non_destructive(self):
        im=figure(detail=True).resize((600,900))
        # Wide sparse detached gray strokes; not a solid gray shoe.
        d=ImageDraw.Draw(im)
        d.line([(140,746),(160,717),(178,746),(197,717),(205,742)],fill="#a0a5a9",width=2)
        before=im.tobytes()
        qc=apply_profile_floor_gate(im,inspect_sprite(im),profile_id="bartender",pose="neutral")
        self.assertIn("possible_profile_detached_mark",qc["issues"],qc)
        self.assertEqual(im.tobytes(),before)
        self.assertNotIn("possible_profile_detached_mark",apply_profile_floor_gate(im,inspect_sprite(im),profile_id="bartender",pose="seated")["issues"])
        clean=figure(detail=True).resize((600,900))
        self.assertNotIn("possible_profile_detached_mark",apply_profile_floor_gate(clean,inspect_sprite(clean),profile_id="bartender",pose="neutral")["issues"])
        self.assertIn("signature",qc_retry_negative(["possible_profile_detached_mark"]))
    def test_critical_vram_pressure_uses_offload(self):
        c=TrimCuda(); f=Factory()
        e=LocalEngine(EngineConfig(),SimpleNamespace(cuda=c,Generator=FakeGenerator),f)
        e.render("original adult fantasy sprite",steps=2,seed=1)
        c.free=.4;c.reserved=8.2;c.allocated=8
        e.render("original adult fantasy sprite",steps=2,seed=1,size=(640,960))
        self.assertTrue(e.last_run["vram"]["proactive_offload"])
        self.assertEqual(e.last_run["size"],(640,960))
        self.assertEqual(len(f.builds),2)
        self.assertEqual(e._key[3],"offload")
    def test_current_design_and_prompt(self):
        self.assertTrue(DRAFT_REVISION.endswith("v14"))
        p=SimpleNamespace(tokenizer=Tok(),tokenizer_2=Tok())
        keys=[]
        for name in ("benchmark_sdxl_profile.json","benchmark_sdxl_roster_b.json","benchmark_sdxl_roster_c.json"):
            spec=json.loads(Path(__file__).with_name(name).read_text())
            for c in spec["cases"]:
                k=c["options"]["profile_id"];keys.append(k)
                self.assertTrue(c["id"].endswith("_v14"))
                self.assertEqual(c["options"]["strength"],PROFILE_STRENGTH[k])
                args=bounded_prompts(p,profile_prompt(k,"front","neutral"),True,True,view="front",pose="neutral",profile_id=k,draft=True)
                self.assertIn("signature",args["negative_prompt_2"])
                if k=="noblewoman":self.assertIn("walking stick",args["negative_prompt_2"])
        self.assertCountEqual(keys,profile_ids())
    def test_review_audit(self):
        root=Path(__file__).parent
        report=json.loads((root/"lora_staging/review_run_51365612550.json").read_text())
        ledger=json.loads((root/"lora_rejected_samples.json").read_text())
        self.assertEqual(report["rendered"],9)
        self.assertEqual(report["technical_pass"],7)
        self.assertEqual(report["art_approved"],0)
        self.assertTrue(report["complete"])
        self.assertCountEqual([r["profile_id"] for r in report["reviewed"]]+report["missing_profiles"],profile_ids())
        hashes={r["sha256"] for r in ledger["samples"]}
        for row in report["reviewed"]:
            self.assertFalse(row["art_approved"])
            self.assertTrue(all(i["sha256"] in hashes for i in row["images"]))
            if row["profile_id"]=="catfolk":
                a=row["technical_repair"]
                self.assertEqual(a["removed_pixels"],5812)
                self.assertFalse(a["approved_for_training"])
                self.assertIn(a["candidate_sha256"],hashes)

if __name__=="__main__":unittest.main()
