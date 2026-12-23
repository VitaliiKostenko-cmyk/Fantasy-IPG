"""Regression: identity priorities under punctuation/subword pressure."""
import re,unittest
from types import SimpleNamespace
from PIL import Image,ImageDraw
from character_profiles import profile_ids,profile_prompt,visible_identity
from local_engine import bounded_prompts,EngineConfig,LocalEngine
from test_studio_1023 import TrimCuda
from test_graphics_generation import Factory,FakeGenerator
from sprite_matte import profile_edge_fringe
from profile_review import guide_advice
from test_studio_1010 import figure

class PunctuationTokenizer:
    """Conservative smoke proxy, not actual CLIP BPE."""
    model_max_length=77
    def num_special_tokens_to_add(self,pair=False):return 2
    def encode(self,text,add_special_tokens=False):
        return re.findall(r"[a-zA-Z]{1,8}|[^\w\s]",text)
    def decode(self,ids,skip_special_tokens=True):return " ".join(ids)

class Studio1025(unittest.TestCase):
    def test_identity_priority(self):
        tok=PunctuationTokenizer()
        for k in profile_ids():
            args=bounded_prompts(SimpleNamespace(tokenizer=tok,tokenizer_2=tok),profile_prompt(k,"front","neutral"),True,True,view="front",pose="neutral",profile_id=k,draft=True)
            ident=visible_identity(k,"front")
            hair=next(v for v in ident if any(w in v for w in ("hair","updo","braid")))
            eyes=next(v for v in ident if v.endswith(" eyes"))
            for key in ("prompt","prompt_2"):
                self.assertLessEqual(len(tok.encode(args[key])),75)
                self.assertIn(hair,args[key]);self.assertIn(eyes,args[key])
                self.assertIn("fully clothed",args[key]);self.assertIn("cel shading",args[key])
                if k=="klyvra_dark_elf":self.assertIn("lavender skin",args[key]);self.assertIn("pointed ears",args[key])
    def test_rim_is_advisory(self):
        im=Image.new("RGBA",(160,240));d=ImageDraw.Draw(im)
        d.rectangle((30,25,120,215),fill=(224,224,224,255))
        d.rectangle((32,27,118,213),fill="#58436c")
        before=im.tobytes()
        result=profile_edge_fringe(im,(240,240,240))
        self.assertTrue(result["possible_color_fringe"])
        self.assertEqual(im.tobytes(),before);self.assertEqual(result["pixels_removed"],0)
        self.assertFalse(profile_edge_fringe(figure(True),(240,240,240))["possible_color_fringe"])
    def test_flat_shading_advisory(self):
        im=figure(True)
        before=im.tobytes()
        r=guide_advice(im,"guard","front","neutral")
        self.assertTrue(r["advisory_only"])
        self.assertIn("middle_low_contrast_fraction",r["material_cues"])
        self.assertEqual(im.tobytes(),before)
    def test_bartender_gradient_gap_conservative(self):
        from test_studio_1014 import fixture
        from sprite_matte import matte_plain_background
        from enclosed_gap_repair import repair_enclosed_gaps
        raw=fixture()
        ImageDraw.Draw(raw).rectangle((84,158,86,211),fill=(239,239,239))
        im,info=matte_plain_background(raw)
        out,qc,mask,audit=repair_enclosed_gaps(im,info["background_rgb"],pose="neutral",profile_id="bartender")
        self.assertTrue(audit["applied"],audit)
        self.assertTrue(audit["regions"][0]["strict_extended_light"])
        self.assertEqual(out.getpixel((90,180))[3],0)
        self.assertEqual(out.getpixel((145,180))[3],255)
        self.assertEqual(out.convert("RGB").tobytes(),im.convert("RGB").tobytes())
        other,_,_,audit=repair_enclosed_gaps(im,info["background_rgb"],pose="neutral",profile_id="witch")
        self.assertFalse(audit["applied"]);self.assertEqual(other.tobytes(),im.tobytes())

    def test_cache_pressure_eviction(self):
        c=TrimCuda();f=Factory();e=LocalEngine(EngineConfig(),SimpleNamespace(cuda=c,Generator=FakeGenerator),f)
        e.render("adult fantasy sprite",steps=2,seed=1)
        e._text_cache=("old",object());e._identity_cache=("old",object())
        c.free=1;c.reserved=10;c.allocated=8
        e.render("adult fantasy sprite",size=(640,960),steps=2,seed=1)
        self.assertTrue(e.last_run["vram"]["conditioning_cache_evicted"])
        self.assertIsNone(e._text_cache);self.assertIsNone(e._identity_cache)
        self.assertEqual(len(f.builds),1)
        self.assertEqual(e.last_run["size"],(640,960))
if __name__=="__main__":unittest.main()
