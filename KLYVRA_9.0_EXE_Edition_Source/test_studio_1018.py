"""Resident plain SDXL conversion, palette-bound guides and fragile matte gate."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from PIL import Image, ImageDraw
from local_engine import LocalEngine, EngineConfig, bounded_prompts
from composition_draft import make_draft, PROFILE_PALETTES
from character_profiles import profile_ids,profile_prompt,PROFILE_ID
from sprite_matte import matte_plain_background,profile_matte_stability,save_candidate
from studio_lora import TrainingStudio
from test_graphics_generation import FakeCuda,FakeGenerator,Factory
from test_studio_1010 import Tok,figure

class Studio1018(unittest.TestCase):
    def test_resident_conversion_without_second_cold_load(self):
        f=Factory(); calls=[]
        def switch(pipe,mode):
            calls.append(mode)
            replacement=f(mode,False,False,"cpu"); f.builds.pop()
            return replacement
        e=LocalEngine(EngineConfig(),SimpleNamespace(cuda=FakeCuda(0),Generator=FakeGenerator),
                      f,pipeline_converter=switch)
        e.render("adult character",draft=True,view="front",pose="neutral",single_character=True,size=(64,64),steps=2,strength=1.,seed=42)
        e._text_cache=("stale",None)
        e.render("adult character",size=(64,64),steps=2,seed=42)
        self.assertEqual(calls,["text"])
        self.assertEqual(len(f.builds),1)
        self.assertTrue(e.last_run["timing"]["mode_weights_reused"])
        self.assertIsNone(e._text_cache)

    def test_conversion_fail_closed_and_adapters_excluded(self):
        f=Factory();called=[]
        def fail(pipe, mode):called.append(mode);raise ValueError("conversion not supported")
        e=LocalEngine(EngineConfig(),SimpleNamespace(cuda=FakeCuda(0),Generator=FakeGenerator),f,pipeline_converter=fail)
        e.render("a",sprite=False,size=(64,64),steps=2)
        e.render("adult character",draft=True,view="front",pose="neutral",single_character=True,size=(64,64),steps=2,strength=1.)
        self.assertEqual(len(f.builds),2);self.assertFalse(e.last_run["timing"]["mode_weights_reused"])
        self.assertFalse(e._switch_resident_mode("text",True,False,lambda _:None))
        self.assertFalse(e._switch_resident_mode("text",False,True,lambda _:None))
        self.assertEqual(called,["edit"])

    def test_all_profiles_have_distinct_material_color_guides(self):
        self.assertEqual(set(PROFILE_PALETTES),set(profile_ids()))
        from PIL import ImageColor
        guide_hashes=set()
        for key in profile_ids():
            guide=make_draft((384,576),"front","neutral",profile_id=key)
            colors=set(guide.getdata())
            self.assertIn(ImageColor.getrgb(PROFILE_PALETTES[key][4]),colors)
            self.assertEqual(guide.getpixel((0,0)),ImageColor.getrgb(PROFILE_PALETTES[key][-1]))
            guide_hashes.add(guide.tobytes())
        self.assertEqual(len(guide_hashes),9)
        self.assertIn("pale blue-gray background",bounded_prompts(SimpleNamespace(tokenizer=Tok(),tokenizer_2=Tok()),
            profile_prompt(PROFILE_ID,"front","neutral"),True,True,view="front",pose="neutral",profile_id=PROFILE_ID)["prompt"])

    def test_near_background_upper_patch_detected_no_alpha_mutation(self):
        im=Image.new("RGB",(300,450),(248,248,248));d=ImageDraw.Draw(im)
        d.rectangle((95,40,205,400),fill=(95,55,105))
        # Flat light collar is open to border flood at normal tolerance only.
        d.rectangle((100,103,155,156),fill=(233,232,230))
        d.rectangle((95,124,100,135),fill=(233,232,230))
        matte,_=matte_plain_background(im)
        before=matte.tobytes()
        audit=profile_matte_stability(im,matte)
        self.assertTrue(audit["possible_upper_matte_loss"],audit)
        self.assertEqual(matte.tobytes(),before)
        self.assertEqual(audit["pixels_restored"],0)
        d.rectangle((95,103,155,156),fill=(170,110,150))
        clean,_=matte_plain_background(im)
        self.assertFalse(profile_matte_stability(im,clean)["possible_upper_matte_loss"])
        with TemporaryDirectory() as t:
            a=Path(t)/"raw.png";b=Path(t)/"matte.png";im.save(a)
            report=save_candidate(a,b,profile_check=True)
            self.assertIn("profile_matte_stability",report)

    def test_rejected_profile_source_enforced_before_staging(self):
        from character_profiles import ProfileReferences
        with TemporaryDirectory() as t:
            root=Path(t);p=root/"sample.png";figure(True).save(p)
            refs=ProfileReferences(root/"refs");record=refs.attach("guard",p)
            s=TrainingStudio(root/"lora")
            def reject(value,pixels):
                if value==record["source_sha256"]:raise ValueError("Rejected original source")
            with patch("studio_lora.reject_known_bad_sample",side_effect=reject):
                with self.assertRaisesRegex(ValueError,"Rejected original source"):
                    s.stage_profile_reference(refs,"guard","fixture")
            self.assertEqual(s.load(),[])

if __name__=="__main__":unittest.main()
