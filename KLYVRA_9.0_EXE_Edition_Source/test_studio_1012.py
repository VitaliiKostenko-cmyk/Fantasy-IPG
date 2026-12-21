"""Guard original draft background repairs and compact adult composition."""
import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image, ImageDraw
from test_studio_1010 import figure
from sprite_matte import matte_plain_background,save_candidate
from ground_shadow_repair import repair_ground_shadow
from studio_sprite_qc import inspect_sprite,apply_draft_detail_gate
from local_engine import LocalEngine,EngineConfig,qc_retry_negative

def raw_fixture(gray_boots=False):
    subject=figure(detail=True)
    draw=ImageDraw.Draw(subject)
    for y in range(47,116,5):
        for x in range(110,190,5):
            if subject.getpixel((x,y))[3] and subject.getpixel((x+3,y+3))[3]:
                draw.rectangle((x,y,x+3,y+3),fill=('#bc724e' if (x+y)%2==0 else '#4b536c'))
    if gray_boots:
        draw.rectangle((108,315,145,400),fill='#b8aaa8')
        draw.rectangle((155,315,192,400),fill='#b8aaa8')
    raw=Image.new('RGB',subject.size,'#fbfbfb')
    ImageDraw.Draw(raw).ellipse((82,385,215,404),fill='#b8aaa8')
    raw.paste(subject,(0,0),subject.getchannel('A'))
    return raw,subject

class ShadowCleanup(unittest.TestCase):
    def test_alpha_only_shadow_and_trapped_white(self):
        import numpy as np
        raw,subject=raw_fixture();initial,info=matte_plain_background(raw)
        self.assertEqual(apply_draft_detail_gate(initial,inspect_sprite(initial))["issues"],["possible_ground_shadow"])
        self.assertEqual(initial.getpixel((150,310))[3],255)
        out,qc,mask,audit=repair_ground_shadow(initial,info["background_rgb"],pose='neutral')
        self.assertTrue(audit["applied"]);self.assertTrue(qc["passed"])
        self.assertFalse(audit["approved_for_game"]);self.assertFalse(audit["approved_for_training"])
        self.assertGreater(audit["opened_background_pixels"],0)
        self.assertEqual(out.getpixel((150,310))[3],0)
        self.assertEqual(out.convert("RGB").tobytes(),initial.convert("RGB").tobytes())
        self.assertTrue(np.array_equal(np.asarray(out.getchannel("A"))!=np.asarray(initial.getchannel("A")),np.asarray(mask)>0))
        self.assertEqual(out.getchannel("A").tobytes(),subject.getchannel("A").tobytes())
    def test_same_colour_footwear_not_erased(self):
        raw,_=raw_fixture(gray_boots=True);initial,info=matte_plain_background(raw)
        out,qc,mask,audit=repair_ground_shadow(initial,info["background_rgb"],pose='neutral')
        self.assertFalse(audit["applied"]);self.assertEqual(initial.tobytes(),out.tobytes())
        self.assertIsNone(mask.getbbox())
    def test_seated_and_raw_edge_refused(self):
        raw,_=raw_fixture();initial,info=matte_plain_background(raw)
        for kwargs in ({"pose":"seated"},{"pose":"neutral","raw_edges":{"left":[1,2]}}):
            out,_,_,audit=repair_ground_shadow(initial,info["background_rgb"],**kwargs)
            self.assertFalse(audit["applied"]);self.assertEqual(initial.tobytes(),out.tobytes())
    def test_save_candidate_audit_and_normal_matte_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);raw,_=raw_fixture();p=root/"raw.png";raw.save(p)
            normal=save_candidate(p,root/"normal.png")
            self.assertNotIn("ground_shadow_repair",normal)
            fixed=save_candidate(p,root/"fixed.png",draft_pose="neutral")
            audit=fixed["ground_shadow_repair"];self.assertTrue(audit["applied"])
            self.assertTrue((root/audit["mask_file"]).is_file())
            self.assertTrue((root/audit["before_file"]).is_file())
            self.assertEqual(fixed["source_sha256"],normal["source_sha256"])
    def test_actual_engine_path_and_reference_guard(self):
        raw,_=raw_fixture();e=LocalEngine(EngineConfig())
        e.last_run={"composition_draft":True,"requested_pose":"neutral","adapter_scales":{"identity":None}}
        _,method,qc,_=e.matte_candidate(raw)
        self.assertEqual(method,"border_connected_color+flat_ground_shadow")
        self.assertTrue(qc["passed"]);self.assertTrue(qc["ground_shadow_repair"]["applied"])
        existing,_=matte_plain_background(raw)
        _,method,qc,_=e.matte_candidate(existing)
        self.assertEqual(method,"existing_alpha");self.assertFalse(qc["passed"])
        from unittest.mock import patch
        e.last_run["adapter_scales"]["identity"]=.55
        with patch.dict("sys.modules",{"rembg":None}):
            _,method,qc,_=e.matte_candidate(raw)
        self.assertNotIn("ground_shadow_repair",qc);self.assertFalse(qc["passed"])
        self.assertIn("ground shadow",qc_retry_negative(["possible_ground_shadow"]))
    def test_new_stance_and_draft_strength(self):
        from pose_guides import joints,HEAD_TOP,HEAD_HEIGHT,bone_lengths
        from composition_draft import DRAFT_STRENGTH
        p=joints("neutral");alert=joints("alert")
        ratio=(max(p[s+"_ankle"][1] for s in ("r","l"))+.39-HEAD_TOP)/HEAD_HEIGHT
        self.assertTrue(6<=ratio<=6.25)
        self.assertEqual(bone_lengths(p),bone_lengths(alert))
        self.assertLess(abs(alert["r_wrist"][0]),abs(alert["r_elbow"][0]))
        self.assertLess(abs(alert["l_wrist"][0]),abs(alert["l_elbow"][0]))
        self.assertEqual(DRAFT_STRENGTH,.88)

if __name__=="__main__":unittest.main()
