"""Offline regressions for 10.5; fake GPU tests verify decisions, not real performance."""
import json,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from PIL import Image,ImageDraw

from local_engine import LocalEngine,EngineConfig,check_offload_memory
from studio_sprite_qc import inspect_sprite
from studio_dialog import parse
from studio_lora_compare import compare_lora,SEED,SIZE,STEPS
from studio_train import WEIGHTS,checked_dataset
from studio_assets import digest
from studio_lora import TrainingStudio
from test_graphics_generation import FakeCuda,FakeGenerator,Factory,engine
from test_sdxl import sample

class Memory(unittest.TestCase):
    def test_switch_releases_before_sizing(self):
        class Busy(FakeCuda):
            def mem_get_info(self):return (3 if e.pipe is not None else 20)*2**30,24*2**30
        f=Factory()
        e=LocalEngine(EngineConfig(),SimpleNamespace(cuda=Busy(24),Generator=FakeGenerator),f)
        e.render('sprite')
        e.render('sprite',identity=sample(),control=sample())
        self.assertEqual(e.last_run['device'],'cuda')
        self.assertEqual(e.last_run['size'],(768,1152))
        self.assertEqual(e.last_run['vram']['auto_budget_gib'],20)
    def test_no_cpu_fallback_on_missing_cuda(self):
        f=Factory()
        with self.assertRaisesRegex(RuntimeError,'CPU fallback disabled'):
            engine(f,gib=0,cpu_fallback=False).render('sprite')
        self.assertFalse(f.builds)
    def test_offload_guard(self):
        self.assertEqual(check_offload_memory(EngineConfig(),True,True,available=14)['estimated_needed_gib'],13)
        with self.assertRaisesRegex(RuntimeError,'RAM'):
            check_offload_memory(EngineConfig(),True,True,available=10)

class Matte(unittest.TestCase):
    def test_haze_and_border(self):
        im=Image.new('RGBA',(128,192),(200,200,200,32))
        im.alpha_composite(sample())
        r=inspect_sprite(im)
        self.assertIn('alpha_haze',r['issues'])
        self.assertIn('visible_border',r['issues'])
    def test_existing_alpha_not_modified(self):
        e=LocalEngine()
        image=sample()
        result,method,qc,errors=e.matte_candidate(image)
        self.assertEqual(result.tobytes(),image.tobytes())
        self.assertEqual(method,'existing_alpha');self.assertTrue(qc['passed'])
    def test_segmentation_recovers_bad_connected_matte(self):
        e=LocalEngine()
        opaque=Image.new('RGB',(128,192),'white')
        fake=SimpleNamespace(remove=lambda *a,**k:sample(),new_session=lambda *a,**k:object())
        with patch.dict(sys.modules,{'rembg':fake}):
            result,method,qc,_=e.matte_candidate(opaque)
        self.assertTrue(qc['passed']);self.assertEqual(method,'isnet-general-use')
    def test_segmentation_error_preserves_auditable_rejection(self):
        e=LocalEngine()
        def fail(*a,**k):raise RuntimeError('unavailable segmentation')
        with patch.dict(sys.modules,{'rembg':SimpleNamespace(remove=fail,new_session=fail)}):
            _,method,qc,errors=e.matte_candidate(Image.new('RGB',(128,192),'white'))
        self.assertFalse(qc['passed']);self.assertTrue(any('unavailable segmentation' in x for x in errors))

class LoRAComparison(unittest.TestCase):
    def test_same_settings_and_config_restored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);training=root/('training-'+'b'*32);training.mkdir()
            w=training/WEIGHTS;w.write_bytes(b'fixture')
            (training/'report.json').write_text(json.dumps({'status':'candidate','weights':WEIGHTS,'sha256':digest(w)}))
            e=engine(Factory());original=e.config
            calls=[]
            def render(prompt,status,**kw):
                calls.append((e.config,kw,prompt))
                e.last_run=dict(device='cuda',size=SIZE,seed=SEED,steps=STEPS,scheduler='default',conditioning={'prompt':prompt})
                return sample().resize(SIZE)
            with patch.object(e,'render',side_effect=render):
                path,r,sheet=compare_lora(e,root,'bbbbbb',root/'compare')
            self.assertEqual(r['status'],'complete');self.assertTrue(r['comparable'])
            self.assertFalse(r['art_approved']);self.assertTrue(sheet.is_file())
            self.assertEqual(calls[0][1],calls[1][1]);self.assertEqual(calls[0][2],calls[1][2])
            self.assertFalse(calls[0][0].lora);self.assertTrue(Path(calls[1][0].lora).samefile(w))
            self.assertEqual(e.config,original)
            self.assertEqual(parse('Порівняй LoRA bbbbbb')[0],'lora_compare')
            e=engine(Factory(),gib=0)
            _,r,sheet=compare_lora(e,root,'bbbbbb',root/'compare')
            self.assertEqual(r['status'],'failed');self.assertIsNone(sheet);self.assertFalse(e._factory.builds)
    def test_tampered_original_lineage_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);studio=TrainingStudio(root/'lora',Path(__file__).parent/'reference_assets')
            studio.seed();p=root/'other.png';sample().save(p)
            r=studio.stage(p,'independent_fixture','original other design')
            studio.review(r['sample_id'],'owned','fixture rights')
            folder,audit=studio.prepare()
            a,b=audit['entries']
            b['review']['provenance']['original_source_sha256']=a['review']['provenance']['original_source_sha256']
            (folder/'dataset_audit.json').write_text(json.dumps(audit))
            with self.assertRaisesRegex(ValueError,'Related works'):checked_dataset(folder)
            records=studio.load()
            records[1]['original_source_sha256']=records[0]['original_source_sha256']
            studio.save(records)
            self.assertFalse(studio.status()['ready_for_training'])

if __name__=='__main__':unittest.main()
