"""Regressions for independent enclosed near-white background pockets."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image, ImageDraw, ImageChops
from test_studio_1012 import raw_fixture
from test_studio_1010 import Tok
from sprite_matte import matte_plain_background,save_candidate
from enclosed_gap_repair import repair_enclosed_gaps
from local_engine import LocalEngine,EngineConfig,fit_negative_clauses
from pose_guides import joints,bone_lengths,POSES
from composition_draft import make_draft

def fixture():
    _,subject=raw_fixture()
    raw=Image.new("RGB",subject.size,(253,253,253))
    raw.paste(subject,(0,0),subject.getchannel("A"))
    d=ImageDraw.Draw(raw)
    # A separate upper arm with enclosed white gap against the torso.
    d.rectangle((76,135,112,231),fill="#583367")
    d.rectangle((84,158,98,211),fill=(253,253,253))
    # Bright centered clothing and warm off-white material stay opaque.
    d.rectangle((137,160,153,219),fill=(253,253,253))
    d.rectangle((178,160,189,211),fill=(241,231,213))
    return raw

class Pockets1014(unittest.TestCase):
    def test_independent_gap_and_color_preservation(self):
        import numpy as np
        raw=fixture();im,info=matte_plain_background(raw)
        out,qc,mask,audit=repair_enclosed_gaps(im,info["background_rgb"],pose="neutral")
        self.assertTrue(audit["applied"],audit)
        self.assertTrue(qc["passed"]);self.assertFalse(audit["approved_for_training"])
        self.assertEqual(out.getpixel((90,180))[3],0)
        self.assertEqual(out.getpixel((145,180))[3],255)
        self.assertEqual(out.getpixel((182,180))[3],255)
        self.assertEqual(out.convert("RGB").tobytes(),im.convert("RGB").tobytes())
        self.assertTrue(np.array_equal(np.asarray(out.getchannel("A"))!=np.asarray(im.getchannel("A")),np.asarray(mask)>0))
    def test_refusal_guards(self):
        raw=fixture();im,info=matte_plain_background(raw)
        for kwargs in ({"pose":"seated"},{"pose":"neutral","raw_edges":{"left":1}}):
            out,_,mask,audit=repair_enclosed_gaps(im,info["background_rgb"],**kwargs)
            self.assertFalse(audit["applied"]);self.assertIsNone(mask.getbbox())
            self.assertEqual(out.tobytes(),im.tobytes())
        im.putpixel((90,180),(253,253,253,180))
        out,_,_,audit=repair_enclosed_gaps(im,info["background_rgb"],pose="neutral")
        self.assertFalse(audit["applied"]);self.assertEqual(out.tobytes(),im.tobytes())
    def test_integrated_settings_and_audit(self):
        raw=fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/"raw.png";raw.save(p)
            report=save_candidate(p,root/"matte.png",draft_pose="neutral")
            audit=report["enclosed_gap_repair"]
            self.assertTrue(audit["applied"],audit)
            for kind in ("mask","before"):
                f=root/audit[kind+"_file"]
                self.assertEqual(hashlib.sha256(f.read_bytes()).hexdigest(),audit[kind+"_sha256"])
            e=LocalEngine(EngineConfig())
            e.last_run={"composition_draft":True,"requested_pose":"neutral","adapter_scales":{"identity":None,"control":None,"lora":None}}
            out,method,qc,_=e.matte_candidate(raw)
            self.assertIn("enclosed_pockets",method);self.assertTrue(qc["passed"])
            self.assertEqual(out.tobytes(),Image.open(root/"matte.png").tobytes())
            e.last_run["adapter_scales"]["lora"]=.5
            _,method,qc,_=e.matte_candidate(raw)
            self.assertNotIn("enclosed_pockets",method)
    def test_prompt_clauses_unique_and_bounded(self):
        class Tight(Tok):model_max_length=10
        result=fit_negative_clauses(Tight(),"ground shadow, cropped feet, sword", "GROUND SHADOW, rough painterly brush texture, text")
        self.assertEqual(result,"ground shadow, cropped feet, sword, text")
    def test_fixed_bones_and_new_portrait_extent(self):
        for pose in POSES:
            self.assertEqual(bone_lengths(joints(pose)),bone_lengths(joints("neutral")))
            for view in ("front","threequarter"):
                im=make_draft((640,960),view,pose)
                box=ImageChops.difference(im,Image.new("RGB",im.size,"white")).getbbox()
                self.assertGreaterEqual(min(box[0],box[1],640-box[2],960-box[3]),48)
    def test_actual_review_has_no_approval(self):
        data=json.loads(Path(__file__).with_name("lora_staging").joinpath("review_run_50905010819.json").read_text())
        self.assertEqual(data["art_approved"],0)
        self.assertEqual([r["enclosed_gap_repair"]["removed_pixels"] for r in data["reviewed"]],[2776,6615])

if __name__=="__main__":unittest.main()
