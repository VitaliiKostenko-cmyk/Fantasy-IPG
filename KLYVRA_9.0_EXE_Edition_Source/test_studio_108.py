"""Regression coverage for diagnosed panel, inset, clipped raw and LoRA-gate failures."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from PIL import Image, ImageDraw
from sprite_composition import alpha_panel_evidence, raw_edge_evidence
from studio_sprite_qc import inspect_sprite
from local_engine import LocalEngine, EngineConfig, bounded_prompts, fit_subject_prompt
from lora_review import training_candidate
from studio_assets import digest
from test_sdxl import sample

class CompositionTests(unittest.TestCase):
    def test_realistic_side_band_and_small_inset(self):
        im=sample()
        ImageDraw.Draw(im).rectangle((3,8,17,183),fill="#405050")
        self.assertIn("left",alpha_panel_evidence(im.getchannel("A")))
        self.assertIn("possible_background_panels",inspect_sprite(im)["issues"])
        im=sample()
        ImageDraw.Draw(im).ellipse((102,16,124,42),fill="#adaabc")
        self.assertIn("possible_inset_or_extra_subject",inspect_sprite(im)["issues"])
        self.assertTrue(inspect_sprite(sample())["passed"])
    def test_narrow_accessory_no_panel(self):
        im=sample();ImageDraw.Draw(im).rectangle((15,8,18,183),fill="brown")
        self.assertEqual(alpha_panel_evidence(im.getchannel("A")),[])
    def test_gradient_raw_contact_cannot_be_hidden_by_segmentation(self):
        im=Image.new("RGB",(128,192))
        d=ImageDraw.Draw(im)
        for y in range(192):
            v=120+round(y*.55);d.line((0,y,127,y),fill=(v,v,v))
        d.rectangle((54,15,78,191),fill="#422030")
        self.assertIn("bottom",raw_edge_evidence(im))
        called=[]
        fake=SimpleNamespace(remove=lambda *a,**kw:called.append(1) or sample(),new_session=lambda *a,**kw:object())
        with patch.dict(sys.modules,{"rembg":fake}):
            _,_,qc,_=LocalEngine().matte_candidate(im)
        self.assertFalse(called)
        self.assertFalse(qc["passed"])
        self.assertIn("raw_frame_contact",qc["issues"])
    def test_uniform_gradient_no_false_raw_edge(self):
        im=Image.new("RGB",(128,192))
        for y in range(192):
            im.paste((y,y,y),(0,y,128,y+1))
        self.assertEqual(raw_edge_evidence(im),{})
    def test_long_negative_prompt_keeps_high_priority(self):
        class Tok:
            model_max_length=77
            def num_special_tokens_to_add(self,pair=False):return 2
            def encode(self,text,add_special_tokens=False):return text.split()
            def decode(self,ids,skip_special_tokens=True):return ' '.join(ids)
        pipe=SimpleNamespace(tokenizer=Tok(),tokenizer_2=Tok())
        args=bounded_prompts(pipe,"original adult courier in coat",True,True,"long detail "*100,True,view="front",pose="neutral")
        for k in ("negative_prompt","negative_prompt_2"):
            self.assertIn("inset portrait",args[k])
            self.assertIn("background panels",args[k])
            self.assertIn("character sheet",args[k])
            self.assertLessEqual(len(args[k].split()),75)
        self.assertIn("malformed hands",args["negative_prompt"])
        self.assertIn("photorealism",args["negative_prompt_2"])
        self.assertIn("plain solid background",args["prompt"])
    def test_tail_clothing_details_retained_in_second_encoder(self):
        class Tok:
            model_max_length=17
            def num_special_tokens_to_add(self,pair=False):return 2
            def encode(self,text,add_special_tokens=False):return text.split()
            def decode(self,ids,skip_special_tokens=True):return ' '.join(ids)
        subject="adult elf, auburn hair and green eyes, detailed ornate closed jacket, dark trousers, violet ankle boots"
        a=fit_subject_prompt(Tok(),"full body plain backdrop",subject)
        b=fit_subject_prompt(Tok(),"clean ink cel shading",subject,tail_priority=True)
        self.assertIn("adult elf",a);self.assertIn("adult elf",b)
        self.assertIn("auburn hair",a);self.assertIn("violet ankle boots",b)
        self.assertLessEqual(len(a.split()),15);self.assertLessEqual(len(b.split()),15)
    def test_panel_failure_triggers_reframe(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad=sample();ImageDraw.Draw(bad).rectangle((3,8,17,183),fill="#405050")
            e=LocalEngine(EngineConfig(),output=tmp)
            with patch.object(e,"render",side_effect=[bad,sample()]) as render:
                e.generate_checked("original adult courier in closed coat",seed=5)
            opts=render.call_args_list[1].kwargs
            self.assertTrue(opts["framing_retry"])
            self.assertIn("background panels",opts["negative_detail"])

class LoraGateTests(unittest.TestCase):
    def test_explicit_rejected_gate_blocks_even_without_matte_warnings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/"raw.png";sample().save(p)
            row={"image":p.name,"image_sha256":digest(p),"quality_gate":{"status":"rejected"}}
            with self.assertRaisesRegex(ValueError,"gate rejected"):training_candidate(root,row)
            row["quality_gate"]={"status":"needs_review"};row["requested_options"]={"single_character":True}
            with self.assertRaisesRegex(ValueError,"Missing passing"):training_candidate(root,row)
    def test_current_readiness_rejects_newly_detected_panel(self):
        from lora_readiness import readiness
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/"sprite.png";im=sample();ImageDraw.Draw(im).rectangle((3,8,17,183),fill="#405050");im.save(p)
            text=root/"caption.txt";text.write_text("original clothed character")
            row={"sample_id":"fixture","file":p.name,"caption_file":text.name,"size":list(im.size),
                 "prepared_sha256":digest(p),"caption_sha256":digest(text),"original_source_sha256":digest(p),
                 "source_family":"fixture","role":"original_single_character","rights_confirmed":True,
                 "rights":"owned","permission_note":"fixture","approved_for_training":True,"reviewer":"fixture"}
            r=readiness([row],root)
            self.assertFalse(r["ready_for_training"])
            self.assertEqual(r["eligible_sample_count"],0)
            self.assertIn("possible_background_panels",str(r["reviews"]))

if __name__=="__main__":unittest.main()
