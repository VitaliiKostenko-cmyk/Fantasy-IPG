"""Original costume-guide advisory, never an anatomy or approval classifier."""
import unittest
from PIL import Image, ImageChops
from composition_draft import make_draft,PROFILE_PALETTES
from character_profiles import profile_ids
from profile_review import guide_advice

def isolated(key):
    im=make_draft((320,512),"front","neutral",wide_margin=True,profile_id=key)
    diff=ImageChops.difference(im,Image.new("RGB",im.size,PROFILE_PALETTES[key][-1]))
    mask=diff.convert("L").point(lambda n:255 if n else 0)
    im=im.convert("RGBA");im.putalpha(mask)
    return im

class Studio1020(unittest.TestCase):
    def test_all_nine_guide_advice_no_false_approval(self):
        for key in profile_ids():
            r=guide_advice(isolated(key),key,"front","neutral")
            self.assertTrue(r["available"],key)
            self.assertEqual(r["findings"],[],key)
            self.assertTrue(r["advisory_only"])
            for k in ("identity_verified","anatomy_verified","style_verified"):self.assertFalse(r[k])
    def test_padding_and_color_drift(self):
        im=isolated("guard")
        canvas=Image.new("RGBA",(700,800));canvas.paste(im,(137,83))
        self.assertEqual(guide_advice(im,"guard","front","neutral"),guide_advice(canvas,"guard","front","neutral"))
        red=Image.new("RGBA",im.size,(255,0,38));red.putalpha(im.getchannel("A"))
        self.assertIn("possible_material_palette_drift",guide_advice(red,"guard","front","neutral")["findings"])
    def test_wide_silhouette_and_no_mutation(self):
        im=isolated("guard").resize((600,512),Image.Resampling.NEAREST)
        before=im.tobytes()
        r=guide_advice(im,"guard","front","neutral")
        self.assertIn("possible_silhouette_drift",r["findings"])
        self.assertEqual(before,im.tobytes())
    def test_invalid_or_unsupported_is_not_success(self):
        for im,view in ((Image.new("RGBA",(100,100)),"front"),(Image.new("RGBA",(100,100),"red"),"front"),(isolated("guard"),"back")):
            r=guide_advice(im,"guard",view,"neutral")
            self.assertFalse(r["available"])
            self.assertFalse(r["anatomy_verified"])
    def test_unapproved_roster_coverage_does_not_count_as_independent(self):
        from lora_readiness import readiness
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            r=readiness([],tmp)
            self.assertEqual(len(r["roster_reference_coverage"]),9)
            self.assertTrue(all(x["status"]=="independent_original_needed" for x in r["roster_reference_coverage"]))
            self.assertFalse(r["ready_for_training"])
            self.assertEqual(r["training_manifest"],[])
    def test_release_clears_matte_runtime_and_embedding_caches(self):
        from local_engine import LocalEngine
        from types import SimpleNamespace
        engine=LocalEngine(torch_module=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:False)))
        engine._matte_session=object()
        engine._identity_cache=object()
        engine._text_cache=object()
        engine.release()
        self.assertIsNone(engine._matte_session)
        self.assertIsNone(engine._identity_cache)
        self.assertIsNone(engine._text_cache)
    def test_dark_elf_warm_palette_warning_not_anatomy(self):
        im=isolated("klyvra_dark_elf")
        recolor=Image.new("RGBA",im.size,(240,191,160));recolor.putalpha(im.getchannel("A"))
        r=guide_advice(recolor,"klyvra_dark_elf","front","neutral")
        self.assertIn("possible_lavender_complexion_drift",r["findings"])
        self.assertFalse(r["identity_verified"])
        self.assertNotIn("possible_lavender_complexion_drift",guide_advice(im,"klyvra_dark_elf","front","neutral")["findings"])
    def test_unrequested_weapons_and_blonde_matte_contrast(self):
        from character_profiles import profile_prompt
        from local_engine import bounded_prompts
        from types import SimpleNamespace
        from test_studio_1010 import Tok
        pipe=SimpleNamespace(tokenizer=Tok(),tokenizer_2=Tok())
        for key in ("elf_blonde","witch","noblewoman","forest_elf","bartender","rabbitfolk","catfolk"):
            r=bounded_prompts(pipe,profile_prompt(key,"front","neutral"),True,True,view="front",pose="neutral",profile_id=key,draft=True)
            self.assertIn("sword",r["negative_prompt_2"])
            self.assertIn("soft secondary shadows",r["prompt_2"])
            if key=="elf_blonde":
                self.assertIn("pale blue-gray background",r["prompt"])
                self.assertEqual(PROFILE_PALETTES[key][-1],"#dce7ec")
    def test_colored_floor_stroke_flag_preserves_footwear(self):
        from studio_sprite_qc import inspect_sprite,apply_profile_floor_gate
        from test_studio_1010 import figure
        from PIL import ImageDraw
        from local_engine import qc_retry_negative
        clean=figure(True)
        self.assertNotIn("possible_profile_floor_line",apply_profile_floor_gate(clean,inspect_sprite(clean),profile_id="elf_blonde",pose="neutral")["issues"])
        im=clean.copy()
        ImageDraw.Draw(im).rectangle((34,389,120,391),fill=(157,119,75,255))
        before=im.tobytes()
        r=apply_profile_floor_gate(im,inspect_sprite(im),profile_id="elf_blonde",pose="neutral")
        self.assertIn("possible_profile_floor_line",r["issues"])
        self.assertFalse(r["passed"]);self.assertEqual(im.tobytes(),before)
        self.assertIn("ground line",qc_retry_negative(r["issues"]))
        self.assertNotIn("possible_profile_floor_line",apply_profile_floor_gate(im,inspect_sprite(im),profile_id="elf_blonde",pose="seated")["issues"])
if __name__=="__main__":unittest.main()
