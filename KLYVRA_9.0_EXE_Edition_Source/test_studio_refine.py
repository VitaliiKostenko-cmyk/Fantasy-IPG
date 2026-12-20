import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from graphics_engine import GraphicsEngine
from studio_assets import SpriteLibrary,digest
from studio_refine import refine_candidate,retry_mask,selection_mask
from local_engine import EngineConfig,check_cpu_memory,cpu_memory_budget,GenerationCancelled,LocalEngine
from studio_dialog import parse
from test_studio_assets import create
from test_sdxl import sample

class FakeEngine:
    last_run={'mode':'mask','device':'test'}
    def __init__(self,noop=False):self.noop=noop;self.calls=[]
    def render(self,prompt,status,**kw):
        self.calls.append(kw)
        return kw['reference'].copy() if self.noop else Image.new('RGBA',kw['reference'].size,(255,0,0,25))

class LocalCorrection(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();root=Path(self.temp.name)
        self.lib=SpriteLibrary(root/'output',root/'review.json',GraphicsEngine(root/'game'))
        self.original=create(self.lib.output)
        self.row=self.lib.record(self.original,'Original sprite')
        self.before=digest(self.original)
    def tearDown(self):self.temp.cleanup()
    def test_mask_exact(self):
        src=Image.open(self.original).convert('RGBA')
        mask=Image.new('L',src.size)
        mask.paste(255,(40,35,65,60))
        mask.paste(255,(0,0,10,10)) # must never modify transparency
        engine=FakeEngine()
        row,path,report=refine_candidate(self.lib,engine,self.row['id'],'red fabric',mask=mask)
        self.assertEqual(row['parent'],self.row['id'])
        self.assertEqual(digest(self.original),self.before)
        self.assertTrue(report['passed'])
        self.assertTrue(report['refinement']['alpha_unchanged'])
        self.assertEqual(report['refinement']['outside_mask_changed_pixels'],0)
        self.assertGreater(report['refinement']['changed_pixels'],0)
        with Image.open(path) as out:
            applied=Image.open(retry_mask(self.lib,row))
            self.assertTrue(all(a==b for a,b,m in zip(src.getdata(),out.getdata(),applied.getdata()) if m==0))
            self.assertEqual(out.getpixel((45,40)),(255,0,0,255))
            self.assertEqual(out.getchannel('A').tobytes(),src.getchannel('A').tobytes())
        self.assertLess(engine.calls[0]['reference'].width,src.width)
        self.assertEqual(row['status'],'review')
        self.assertEqual(digest(retry_mask(self.lib,row)),row['conditioning']['mask_sha256'])
        retry_mask(self.lib,row).write_bytes(b'tampered')
        with self.assertRaises(ValueError):retry_mask(self.lib,row)
    def test_region_and_retry(self):
        row,path,report=refine_candidate(self.lib,FakeEngine(),self.row['id'],'gold fabric',region=(45,40,58,55))
        self.assertTrue(report['passed'])
        newer,_,_=refine_candidate(self.lib,FakeEngine(),row['parent'],row['prompt'],mask=retry_mask(self.lib,row))
        self.assertNotEqual(newer['id'],row['id'])
    def test_noop_reject(self):
        row,_,report=refine_candidate(self.lib,FakeEngine(True),self.row['id'],'change',region=(45,40,58,55))
        self.assertFalse(report['passed']);self.assertIn('no_local_change',report['issues'])
        self.assertEqual(row['status'],'technical_rejected')
        with self.assertRaises(ValueError):self.lib.review(row['id'],True)
    def test_invalid_selection_no_model(self):
        engine=FakeEngine()
        for options in ({'mask':Image.new('L',(1,1),255)},{'region':(0,0,10,10)},{'region':(-1,0,10,10)}):
            with self.assertRaises(ValueError):refine_candidate(self.lib,engine,self.row['id'],'change',**options)
        self.assertFalse(engine.calls)
    def test_cancel(self):
        with self.assertRaises(GenerationCancelled):
            refine_candidate(self.lib,FakeEngine(),self.row['id'],'change',region=(45,40,58,55),stop=lambda:True)
        self.assertEqual(len(self.lib.load()['candidates']),1)
    def test_commands(self):
        self.assertEqual(parse('Виправ маскою abcdef: рукав',True),('mask_refine',('abcdef','рукав')))
        self.assertEqual(parse('Виправ область abcdef 10 20 30 40: очі'),('region_refine',('abcdef','10','20','30','40','очі')))

class MemoryAndFeedback(unittest.TestCase):
    def test_ram_budget(self):
        cfg=EngineConfig()
        self.assertEqual(cpu_memory_budget(cfg,True,True),20)
        self.assertEqual(check_cpu_memory(cfg,available=16)['estimated_needed_gib'],15)
        with self.assertRaisesRegex(RuntimeError,'RAM'):check_cpu_memory(cfg,available=8)
    def test_adaptive_retries(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine=LocalEngine(EngineConfig(),output=tmp)
            with patch.object(engine,'render',side_effect=[Image.new('RGBA',(128,192)),sample()]) as render:
                result=engine.generate_checked('elf',seed=42)
            calls=render.call_args_list
            self.assertEqual(calls[0].kwargs['negative_detail'],'')
            self.assertIn('empty scene',calls[1].kwargs['negative_detail'])
            self.assertEqual(json.loads(result.with_suffix('.json').read_text())['retry_negative_detail'],calls[1].kwargs['negative_detail'])
