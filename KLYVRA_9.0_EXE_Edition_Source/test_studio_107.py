"""Directed sprite and reversible wardrobe regression tests, no model-weight claims."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from PIL import Image
from character_art import ART_REVISION, art_checklist
from local_engine import LocalEngine, EngineConfig, bounded_prompts
from pose_guides import POSE_MODEL, draw_guide
from studio_assets import SpriteLibrary, digest
from studio_refine import refine_candidate, retry_mask
from studio_dialog import parse
from wardrobe_layers import export_wardrobe, recomposite_wardrobe
from test_graphics_generation import Factory, engine
from test_studio_assets import create
from test_studio_refine import FakeEngine
from test_sdxl import sample

class DirectedArt(unittest.TestCase):
    def test_long_dual_prompts_keep_direction(self):
        class Tok:
            model_max_length=77
            def num_special_tokens_to_add(self,pair=False):return 2
            def encode(self,text,add_special_tokens=False):return text.split()
            def decode(self,ids,skip_special_tokens=True):return ' '.join(ids)
        pipe=SimpleNamespace(tokenizer=Tok(),tokenizer_2=Tok())
        for view,phrase in [('front','front view'),('threequarter','three-quarter view'),('side','side profile'),('back','rear view')]:
            p=bounded_prompts(pipe,'auburn-haired herbalist with an emerald coat '*40,True,True,view=view,pose='seated')
            for k in ('prompt','prompt_2'):
                self.assertIn(phrase,p[k]);self.assertIn('seated',p[k]);self.assertIn('opaque costume',p[k])
                self.assertLessEqual(len(p[k].split()),75)
                if view=='back':self.assertNotIn('expressive eyes',p[k])
            self.assertIn('cel shading',p['prompt_2'])
            self.assertIn('flat colors',p['prompt_2'])
            self.assertEqual(art_checklist(view,'seated')['status'],'pending_human_review')
        self.assertEqual(art_checklist('back')['face_readability'],'not_visible')
    def test_audit_and_validation(self):
        f=Factory();e=engine(f)
        e.render('original adult courier in closed coat',single_character=True,view='side',pose='alert')
        self.assertEqual(e.last_run['requested_view'],'side')
        self.assertEqual(e.last_run['requested_pose'],'alert')
        self.assertEqual(e.last_run['art_revision'],ART_REVISION)
        self.assertIn('side profile',f.calls[-1]['prompt'])
        for opts in ({'view':'wrong','single_character':True},{'view':'front','sprite':False},{'pose':'seated'}):
            with self.assertRaises(ValueError):e.render('courier',**opts)
        self.assertEqual(len(f.calls),1)
    def test_guided_uses_correct_model_and_restores(self):
        with tempfile.TemporaryDirectory() as t:
            cfg=EngineConfig(control_model='custom-canny')
            e=LocalEngine(cfg,output=t)
            def fake_render(*args,**kwargs):
                self.assertEqual(e.config.control_model,POSE_MODEL)
                self.assertEqual(kwargs['view'],'front')
                self.assertEqual(kwargs['pose'],'alert')
                self.assertEqual(kwargs['control'].tobytes(),draw_guide('alert').tobytes())
                self.assertFalse(kwargs['framing_retry'])
                return sample()
            with patch.object(e,'render',side_effect=fake_render),patch.object(e,'_clear'):
                result=e.generate_checked('original adult courier',view='front',pose='alert',guided=True)
            self.assertEqual(e.config,cfg)
            self.assertEqual(json.loads(result.with_suffix('.json').read_text())['art_review']['status'],'pending_human_review')
            with patch.object(e,'render',side_effect=RuntimeError('test failure')),patch.object(e,'_clear'):
                with self.assertRaisesRegex(RuntimeError,'test failure'):
                    e.generate_checked('courier',view='front',pose='neutral',guided=True)
            self.assertEqual(e.config,cfg)
            for opts in ({'view':'side','pose':'alert'},{'view':'front','pose':'alert','control':sample()}):
                with self.assertRaises(ValueError):e.generate_checked('courier',guided=True,**opts)
    def test_commands(self):
        self.assertEqual(parse('Згенеруй ракурс три-чверті поза сидячи: мандрівниця'),('directed_sprite',('threequarter','seated',False,'мандрівниця')))
        self.assertEqual(parse('Згенеруй ракурс спереду поза бойова OpenPose: лицар'),('directed_sprite',('front','alert',True,'лицар')))
        self.assertEqual(parse('Експортуй шар одягу abcdef'),('wardrobe_export',('abcdef',)))

class Wardrobe(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.lib=SpriteLibrary(self.root/'out',self.root/'state.json',None)
        self.base=create(self.lib.output)
        self.parent=self.lib.record(self.base,'original clothed sprite')
        self.lib.review(self.parent['id'],True)
        self.child,self.edited,_=refine_candidate(self.lib,FakeEngine(),self.parent['id'],'red jacket',region=(45,40,58,55))
    def tearDown(self):self.tmp.cleanup()
    def test_approved_patch_roundtrip(self):
        self.lib.review(self.child['id'],True)
        output=export_wardrobe(self.lib,self.child['id'],self.root/'wardrobe')
        data=json.loads((output/'wardrobe.json').read_text())
        self.assertEqual(data['source_sha256'],digest(self.base))
        with Image.open(self.edited) as edited:
            self.assertEqual(recomposite_wardrobe(output).tobytes(),edited.convert('RGBA').tobytes())
        with Image.open(output/'wardrobe.png') as overlay:
            self.assertEqual(overlay.getchannel('A').getextrema(),(0,255))
            self.assertEqual(overlay.getchannel('A').histogram()[255],data['changed_pixels'])
        (output/'wardrobe.png').write_bytes(b'tamper')
        with self.assertRaisesRegex(ValueError,'changed'):recomposite_wardrobe(output)
    def test_unapproved_or_tampered_mask_rejected(self):
        out=self.root/'bad'
        with self.assertRaises(ValueError):export_wardrobe(self.lib,self.child['id'],out)
        self.assertFalse(out.exists())
        self.lib.review(self.child['id'],True)
        retry_mask(self.lib,self.child).write_bytes(b'tamper')
        with self.assertRaises(ValueError):export_wardrobe(self.lib,self.child['id'],out)
        self.assertFalse(out.exists())

if __name__=='__main__':unittest.main()
