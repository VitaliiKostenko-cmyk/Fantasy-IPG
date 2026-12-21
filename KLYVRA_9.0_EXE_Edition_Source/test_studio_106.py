"""Regression tests from the clipped 10.5 SDXL candidate and LoRA provenance."""
import json,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from PIL import Image,ImageDraw
from local_engine import LocalEngine,EngineConfig,bounded_prompts
from studio_sprite_qc import inspect_sprite
from studio_assets import SpriteLibrary,digest
from studio_lora import TrainingStudio
from studio_dialog import parse
from test_sdxl import sample
from test_studio_assets import create
from test_graphics_generation import engine,Factory

def clipped():
    im=Image.new('RGBA',(128,192))
    d=ImageDraw.Draw(im)
    d.rectangle((35,0,92,191),fill='#8040cf')
    d.rectangle((35,60,92,94),fill='#e8b755')
    return im

class Framing(unittest.TestCase):
    def test_dual_encoder_frame_priority(self):
        class Tok:
            model_max_length=22
            def num_special_tokens_to_add(self,pair=False):return 2
            def encode(self,text,add_special_tokens=False):return text.split()
            def decode(self,ids,skip_special_tokens=True):return ' '.join(ids)
        p=bounded_prompts(SimpleNamespace(tokenizer=Tok(),tokenizer_2=Tok()),'adult elf, purple coat '*40,True,True,framing_retry=True)
        self.assertIn('distant full-body view',p['prompt'])
        self.assertIn('distant full-body view',p['prompt_2'])
        self.assertIn('cel shading',p['prompt_2'])
        self.assertIn('cropped head',p['negative_prompt'])
        self.assertIn('cropped feet',p['negative_prompt_2'])
    def test_clipping_retries_positive_and_negative(self):
        with tempfile.TemporaryDirectory() as tmp:
            e=LocalEngine(EngineConfig(),output=tmp)
            with patch.object(e,'render',side_effect=[clipped(),sample()]) as render:
                result=e.generate_checked('elf',seed=137)
            self.assertFalse(render.call_args_list[0].kwargs['framing_retry'])
            self.assertTrue(render.call_args_list[1].kwargs['framing_retry'])
            self.assertIn('cropped head',render.call_args_list[1].kwargs['negative_detail'])
            audit=json.loads(result.with_suffix('.json').read_text())
            self.assertTrue(audit['framing_retry'])
            self.assertTrue(audit['passed'])
    def test_no_reframe_when_reference_locked(self):
        with tempfile.TemporaryDirectory() as tmp:
            e=LocalEngine(EngineConfig(),output=tmp)
            with patch.object(e,'render',side_effect=[clipped(),sample()]) as render:
                e.generate_checked('elf',reference=sample(),seed=137)
            self.assertTrue(all(not x.kwargs['framing_retry'] for x in render.call_args_list))
        e=engine(Factory())
        with self.assertRaisesRegex(ValueError,'Framing retry'):
            e.render('elf',single_character=True,control=sample(),framing_retry=True)
    def test_clipping_not_hidden_by_segmentation(self):
        opaque=Image.new('RGB',(128,192),'white');im=clipped();opaque.paste(im,mask=im.getchannel('A'))
        calls=[]
        fake=SimpleNamespace(remove=lambda *a,**k:calls.append(1) or sample(),new_session=lambda *a,**k:object())
        with patch.dict(sys.modules,{'rembg':fake}):
            result,method,qc,errors=LocalEngine().matte_candidate(opaque)
        self.assertEqual(method,'border_connected_color')
        self.assertFalse(qc['passed']);self.assertTrue(qc['frame_contact'])
        self.assertFalse(calls);self.assertIn('regenerate',errors[0])
        self.assertEqual(qc['margins']['top'],0)
        self.assertEqual(qc['margins']['bottom'],0)

class CandidateIntake(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory();self.root=Path(self.t.name)
        self.library=SpriteLibrary(self.root/'output',self.root/'review.json',None)
        self.studio=TrainingStudio(self.root/'lora',Path(__file__).parent/'reference_assets')
        self.studio.seed()
    def tearDown(self):self.t.cleanup()
    def candidate(self,approved=True,condition=None,valid=True):
        p=create(self.library.output,valid)
        raw=p.with_suffix('.raw.png');raw.write_bytes(p.read_bytes())
        audit=json.loads(p.with_suffix('.json').read_text())
        audit.update(source_sha256=digest(raw),generation={'mode':'text','model':'SDXL','seed':83,
                'adapter_scales':{'lora':None,'identity':None,'control':None}})
        p.with_suffix('.json').write_text(json.dumps(audit))
        row=self.library.record(p,'original herbalist',conditioning=condition)
        if approved:self.library.review(row['id'],True)
        return row,p
    def test_art_approval_not_ml_permission(self):
        row,p=self.candidate()
        imported=self.studio.stage_reviewed_candidate(self.library,row['id'],'herbalist_design','original herbalist')
        self.assertFalse(imported['rights_confirmed']);self.assertFalse(imported['approved_for_training'])
        self.assertEqual(imported['generated_candidate']['report_sha256'],row['report_sha256'])
        self.assertFalse(self.studio.status()['ready_for_training'])
        self.studio.review(imported['sample_id'],'owned','Explicit fixture rights and permission')
        self.assertTrue(self.studio.status()['ready_for_training'])
        self.assertEqual(parse('Додай спрайт abcdef до LoRA herbalist: оригінальна робота')[0],'lora_stage_sprite')
    def test_rejected_unapproved_or_derived_blocked(self):
        row,_=self.candidate(approved=False)
        with self.assertRaisesRegex(ValueError,'затвердіть'):self.studio.stage_reviewed_candidate(self.library,row['id'],'new','description')
        row,_=self.candidate(condition={'identity':'some-reference.png'})
        with self.assertRaisesRegex(ValueError,'незалежного'):self.studio.stage_reviewed_candidate(self.library,row['id'],'new','description')
    def test_tampered_raw_blocked(self):
        row,p=self.candidate()
        p.with_suffix('.raw.png').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'змінений'):self.studio.stage_reviewed_candidate(self.library,row['id'],'new','description')

if __name__=='__main__':unittest.main()
