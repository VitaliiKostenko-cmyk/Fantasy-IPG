"""Regressions from the actual 10.12 SDXL run and revised art-review holds."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from PIL import Image, ImageDraw, ImageChops
from composition_draft import make_draft, DRAFT_RETRY_STRENGTH
from local_engine import LocalEngine, EngineConfig, bounded_prompts, fit_subject_prompt
from studio_sprite_qc import inspect_sprite, apply_draft_detail_gate
from sprite_matte import matte_plain_background
from ground_shadow_repair import repair_ground_shadow
from studio_train import checked_dataset
from lora_readiness import readiness
from lora_dataset import plan_dataset
from test_studio_1012 import raw_fixture
from test_studio_1010 import Tok
from test_sdxl import sample
from test_studio_106 import clipped

class Review1013(unittest.TestCase):
    def test_pale_tinted_ground_shadow_detected_and_removed(self):
        # Synthetic recreation of the failed *color range*, not the actual art.
        raw,subject=raw_fixture()
        raw=Image.new("RGB",subject.size,(253,253,253))
        shadow_mask=Image.new("L",subject.size)
        ImageDraw.Draw(shadow_mask).ellipse((82,385,215,404),fill=255)
        shadow=Image.new("RGB",subject.size)
        for x in range(shadow.width):
            t=max(0,min(1,(x-153)/62))
            rgb=tuple(round(v+(253-v)*t*.75) for v in (211,193,187))
            ImageDraw.Draw(shadow).line((x,0,x,shadow.height-1),fill=rgb)
        raw.paste(shadow,(0,0),shadow_mask)
        raw.paste(subject,(0,0),subject.getchannel("A"))
        before,info=matte_plain_background(raw)
        qc=apply_draft_detail_gate(before,inspect_sprite(before))
        self.assertIn("possible_ground_shadow",qc["issues"])
        out,qc,mask,audit=repair_ground_shadow(before,info["background_rgb"],pose="neutral")
        self.assertTrue(audit["applied"],audit)
        self.assertIn("seed_subrun",audit)
        self.assertTrue(qc["passed"]);self.assertFalse(audit["approved_for_training"])
        self.assertEqual(out.convert("RGB").tobytes(),before.convert("RGB").tobytes())
        self.assertEqual(out.getchannel("A").tobytes(),subject.getchannel("A").tobytes())
    def test_tinted_boot_color_collision_not_deleted(self):
        _,subject=raw_fixture()
        d=ImageDraw.Draw(subject)
        d.rectangle((108,315,145,400),fill=(211,193,187))
        d.rectangle((155,315,192,400),fill=(211,193,187))
        raw=Image.new("RGB",subject.size,(253,253,253))
        ImageDraw.Draw(raw).ellipse((82,385,215,404),fill=(211,193,187))
        raw.paste(subject,(0,0),subject.getchannel("A"))
        before,info=matte_plain_background(raw)
        out,_,mask,audit=repair_ground_shadow(before,info["background_rgb"],pose="neutral")
        self.assertFalse(audit["applied"]);self.assertIsNone(mask.getbbox())
        self.assertEqual(out.tobytes(),before.tobytes())
    def test_wide_margin_draft_and_retry_strength(self):
        for pose in ("neutral","alert"):
            regular=make_draft((640,960),"front",pose)
            wide=make_draft((640,960),"front",pose,wide_margin=True)
            bg=Image.new("RGB",(640,960),"white")
            a=ImageChops.difference(regular,bg).getbbox()
            b=ImageChops.difference(wide,bg).getbbox()
            self.assertGreater(b[1],a[1]);self.assertLess(b[3],a[3])
            self.assertGreater((b[3]-b[1])/960,.65)
        with tempfile.TemporaryDirectory() as tmp:
            e=LocalEngine(EngineConfig(),output=tmp)
            with patch.object(e,"render",side_effect=[clipped(),sample()]) as render:
                e.generate_checked("original adult ranger",view="front",pose="neutral",draft=True,seed=19)
            opts=render.call_args_list[1].kwargs
            self.assertTrue(opts["framing_retry"])
            self.assertEqual(opts["strength"],DRAFT_RETRY_STRENGTH)
    def test_complete_style_suffix_and_full_subject(self):
        class Tight(Tok):model_max_length=13
        r=fit_subject_prompt(Tight(),"single sprite","adult elf, closed tunic, dark trousers","warm ink outlines, cel shading")
        self.assertNotIn("warm ink",r.removesuffix("warm ink outlines"))
        self.assertLessEqual(len(r.split()),11)
        spec=json.loads(Path(__file__).with_name("benchmark_sdxl_quality.json").read_text())
        for case in spec["cases"]:
            opts=case["options"]
            p=bounded_prompts(SimpleNamespace(tokenizer=Tok(),tokenizer_2=Tok()),case["prompt"],True,True,
                              opts["negative_detail"],True,view=opts["view"],pose=opts["pose"],draft=True)
            for key in ("prompt","prompt_2"):
                self.assertIn("empty hands",p[key])
                self.assertIn("boots",p[key])
                self.assertLessEqual(len(p[key].split()),75)
    def test_hold_blocks_stale_approval_and_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            image=root/"sample.png";sample().resize((192,288)).save(image)
            caption=root/"caption.txt";caption.write_text("original")
            sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
            row={"sample_id":"fixture","file":image.name,"caption_file":caption.name,
                 "prepared_sha256":sha(image),"caption_sha256":sha(caption),"size":[192,288],
                 "original_source_sha256":sha(image),"source_family":"fixture","role":"original_single_character",
                 "rights_confirmed":True,"rights":"owned","permission_note":"fixture",
                 "approved_for_training":True,"reviewer":"fixture","style_review_status":"pending_revised_proportions"}
            r=readiness([row],root)
            self.assertFalse(r["ready_for_training"])
            self.assertIn("style_revision_review_pending",r["reviews"][0]["blockers"])
            (root/"HOLD_STYLE_REVIEW.txt").write_text("pending")
            with self.assertRaisesRegex(ValueError,"held"):checked_dataset(root)
    def test_rejected_provenance_cannot_be_reimported_after_transformation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            p=root/"new.png";sample().resize((192,288)).save(p)
            ledger=json.loads(Path(__file__).with_name("lora_rejected_samples.json").read_text())
            row={"file":p.name,"caption":"fixture","group":"fixture","rights":"owned","permission_note":"fixture",
                 "provenance":{"original_source_sha256":ledger["samples"][0]["sha256"]}}
            with self.assertRaises(ValueError):plan_dataset([row,row|{"group":"another"}],root)

if __name__=="__main__":unittest.main()
