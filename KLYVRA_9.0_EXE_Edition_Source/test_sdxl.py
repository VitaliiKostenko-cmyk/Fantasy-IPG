import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,Mock
from types import SimpleNamespace
from PIL import Image,ImageDraw
from local_engine import LocalEngine, GenerationCancelled, QualityRejected,generation_settings
from sprite_quality import inspect_sprite
from lora_dataset import prepare
from studio_controller import context_memory

def sample():
    im=Image.new('RGBA',(128,192))
    d=ImageDraw.Draw(im)
    d.rectangle((35,12,92,176),fill='#8040cf')
    d.rectangle((35,60,92,94),fill='#e8b755')
    return im

class SDXLTests(unittest.TestCase):
    def test_settings(self):
        self.assertEqual((generation_settings(8,'',True)['width'],generation_settings(8,'',True)['height']),(640,960))
        self.assertEqual(generation_settings(0,'',True)['height'],768)
    def test_qc(self):
        self.assertTrue(inspect_sprite(sample())['passed'])
        self.assertFalse(inspect_sprite(Image.new('RGBA',(128,192)))['passed'])
        self.assertFalse(inspect_sprite(Image.new('RGB',(128,192),'white'))['passed'])
        im=sample(); ImageDraw.Draw(im).rectangle((0,40,20,150),fill='red')
        self.assertIn('multiple_large_regions',inspect_sprite(im)['issues'])
        self.assertIn('clipped_or_no_margin',inspect_sprite(im)['issues'])
    def test_retry_qc_and_report(self):
        with tempfile.TemporaryDirectory() as d:
            e=LocalEngine({},d)
            with patch.object(e,'_render',side_effect=[Image.new('RGB',(128,192)),sample()]) as render, patch.object(e,'_matte',side_effect=lambda im:im):
                p=e.generate('elf',seed=41)
            self.assertEqual(render.call_count,2)
            report=json.loads(p.with_suffix('.json').read_text())
            self.assertEqual(report['seed'],42); self.assertTrue(report['passed']); self.assertFalse(report['anatomy_verified'])
            self.assertEqual(len(list(Path(d).glob('*.raw.png'))),2)
    def test_exhaustion(self):
        with tempfile.TemporaryDirectory() as d:
            e=LocalEngine({},d)
            with patch.object(e,'_render',return_value=Image.new('RGB',(128,192))),patch.object(e,'_matte',side_effect=lambda im:im):
                with self.assertRaises(QualityRejected): e.generate('elf')
    def test_vram_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            e=LocalEngine({},d)
            with patch.object(e,'_render',side_effect=[RuntimeError('CUDA out of memory'),sample()]) as render,patch.object(e,'_matte',side_effect=lambda im:im),patch.object(e,'release') as release:
                p=e.generate('elf',seed=10)
            self.assertTrue(render.call_args.kwargs['low_memory'])
            self.assertEqual(render.call_args.kwargs['seed'],10)
            release.assert_called_once()
            self.assertTrue(json.loads(p.with_suffix('.json').read_text())['low_memory'])
    def test_cancel_before_save(self):
        with tempfile.TemporaryDirectory() as d:
            e=LocalEngine({},d)
            with patch.object(e,'_render',return_value=sample()),patch.object(e,'_matte') as matte:
                with self.assertRaises(GenerationCancelled): e.generate('elf',stop=lambda:True)
            matte.assert_not_called()
            self.assertFalse(list(Path(d).glob('*.png')))
    def test_img2img_uses_input_dimensions_and_adapter(self):
        with tempfile.TemporaryDirectory() as d:
            reference=Path(d)/'ref.png';sample().save(reference)
            pipe=Mock(return_value=SimpleNamespace(images=[sample()]))
            e=LocalEngine({'ip_adapter':{'model':'chosen'}},d);e.vram=8
            torch=SimpleNamespace(Generator=lambda device:Mock(manual_seed=lambda seed:seed))
            with patch.dict('sys.modules',{'torch':torch}),patch.object(e,'get_pipeline',return_value=pipe) as load:
                e._render('elf',lambda s:None,seed=41,sprite=True,reference=reference,
                          control_image=reference,strength=.4,stop=lambda:False,low_memory=False)
            args=pipe.call_args.kwargs
            self.assertNotIn('width',args);self.assertNotIn('height',args)
            self.assertEqual(args['image'].size,(640,960))
            self.assertEqual(args['control_image'].size,(640,960))
            self.assertIn('ip_adapter_image',args);self.assertEqual(args['strength'],.4)
            self.assertTrue(load.call_args.kwargs['control'])
    def test_lora_approval(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); src=root/'a.png'; sample().resize((512,768)).save(src)
            row={'path':'a.png','approved':True,'rights':'own_original','sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'caption':'elf'}
            m=root/'approval.json';m.write_text(json.dumps([row,row]))
            with self.assertRaises(ValueError): prepare(m,root/'out',minimum=2)
            self.assertEqual(prepare(m,root/'out',minimum=1),1)
            data=json.loads((root/'out'/'metadata.jsonl').read_text())
            self.assertEqual(data['text'],'original_cel_rpg_v1, elf')
            row['sha256']='bad';m.write_text(json.dumps([row]))
            with self.assertRaises(ValueError):prepare(m,root/'out2',minimum=1)
    def test_requirements_do_not_get_displaced_by_results(self):
        rows=[{'kind':'requirement','text':'style'}]+[{'kind':'result','text':str(i)} for i in range(100)]
        self.assertIn(rows[0],context_memory(rows))

if __name__=='__main__': unittest.main()
