"""Regressions for actual 10.8–10.9 visual defects."""
import unittest,json,tempfile,hashlib
from pathlib import Path
from PIL import Image,ImageDraw,ImageChops
from composition_draft import make_draft
from studio_sprite_qc import inspect_sprite,apply_draft_detail_gate
from lora_dataset import reject_known_bad_sample
from local_engine import bounded_prompts,LocalEngine,EngineConfig
class Tok:
    model_max_length=77
    def num_special_tokens_to_add(self,pair=False):return 2
    def encode(self,text,add_special_tokens=False):return text.split()
    def decode(self,ids,skip_special_tokens=True):return " ".join(ids)
from types import SimpleNamespace
from unittest.mock import patch
from test_studio_106 import clipped
from test_sdxl import sample

def figure(detail=False):
    im=Image.new("RGBA",(300,450));d=ImageDraw.Draw(im)
    d.ellipse((115,40,185,130),fill="#ffeed4")
    d.rectangle((100,130,200,260),fill="#583367")
    d.rectangle((108,260,145,400),fill="#303e59")
    d.rectangle((155,260,192,400),fill="#303e59")
    if detail:
        for y in range(54,124,8):
            for x in range(128,176,8):d.rectangle((x,y,x+6,y+6),fill=("#694436" if (x+y)%16 else "#ca8f65"))
    return im

class ReviewRegressions(unittest.TestCase):
    def test_large_featureless_upper_patch_rejected(self):
        im=figure()
        r=apply_draft_detail_gate(im,inspect_sprite(im))
        self.assertIn("draft_low_head_detail",r["issues"])
        self.assertFalse(r["passed"])
    def test_rejected_art_ledger_and_independent_reference(self):
        root=Path(__file__).parent
        ledger=json.loads((root/'lora_rejected_samples.json').read_text())
        self.assertGreaterEqual(len(ledger['samples']),8)
        for r in ledger['samples']:
            with self.assertRaises(ValueError):reject_known_bad_sample(r['sha256'],'other')
            with self.assertRaises(ValueError):reject_known_bad_sample('reencoded',r['pixel_sha256'])
        im=Image.open(root/'reference_assets/approved.png').convert('RGBA')
        reject_known_bad_sample(hashlib.sha256((root/'reference_assets/approved.png').read_bytes()).hexdigest(),hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest())
    def test_portrait_guide_extent(self):
        im=make_draft((640,960),'front','alert')
        box=ImageChops.difference(im,Image.new('RGB',im.size,'white')).getbbox()
        self.assertGreater((box[3]-box[1])/960,.65)
        self.assertGreaterEqual(min(box[0],box[1],640-box[2],960-box[3]),64)
    def test_draft_prompt_does_not_request_distant_character(self):
        pipe=SimpleNamespace(tokenizer=Tok(),tokenizer_2=Tok())
        p=bounded_prompts(pipe,"adult courier, long dark trousers, boots",True,True,framing_retry=True,view='front',pose='alert',draft=True)
        self.assertNotIn('distant',p['prompt'])
        self.assertNotIn('distant',p['prompt_2'])
        self.assertIn('finished',p['prompt'])
        self.assertIn('blank face',p['negative_prompt'])
    def test_checked_retry_uses_more_denoising(self):
        with tempfile.TemporaryDirectory() as tmp:
            e=LocalEngine(EngineConfig(),output=tmp)
            with patch.object(e,'render',side_effect=[clipped(),sample()]) as render:
                e.generate_checked("original courier",view='front',pose='neutral',seed=99)
            from composition_draft import DRAFT_STRENGTH
            self.assertEqual(render.call_args_list[1].kwargs['strength'],DRAFT_STRENGTH)

if __name__=="__main__":unittest.main()
