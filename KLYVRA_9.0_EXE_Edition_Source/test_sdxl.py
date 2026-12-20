import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,Mock
from types import SimpleNamespace
from PIL import Image,ImageDraw
from local_engine import LocalEngine, GenerationCancelled, QualityRejected,EngineConfig,generation_settings
from studio_sprite_qc import inspect_sprite
from studio_controller import context_memory

def sample():
    im=Image.new('RGBA',(128,192))
    d=ImageDraw.Draw(im)
    d.rectangle((35,12,92,176),fill='#8040cf')
    d.rectangle((35,60,92,94),fill='#e8b755')
    return im

class SDXLTests(unittest.TestCase):
    def test_settings(self):
        self.assertEqual((generation_settings(8,'sprite','sdxl')['width'],generation_settings(8,'sprite','sdxl')['height']),(640,960))
        self.assertEqual(generation_settings(0,'sprite','sdxl')['height'],768)
    def test_qc(self):
        self.assertTrue(inspect_sprite(sample())['passed'])
        self.assertFalse(inspect_sprite(Image.new('RGBA',(128,192)))['passed'])
        self.assertFalse(inspect_sprite(Image.new('RGB',(128,192),'white'))['passed'])
        im=sample(); ImageDraw.Draw(im).rectangle((0,40,20,150),fill='red')
        self.assertIn('multiple_large_regions',inspect_sprite(im)['issues'])
        self.assertIn('clipped_or_no_margin',inspect_sprite(im)['issues'])
    def test_retry_qc_and_report(self):
        with tempfile.TemporaryDirectory() as d:
            e=LocalEngine(EngineConfig(),output=d)
            with patch.object(e,'render',side_effect=[Image.new('RGBA',(128,192)),sample()]) as render:
                p=e.generate_checked('elf',seed=41)
            self.assertEqual(render.call_count,2)
            report=json.loads(p.with_suffix('.json').read_text())
            self.assertEqual(report['seed'],42); self.assertTrue(report['passed']); self.assertFalse(report['anatomy_verified'])
            self.assertEqual(len(list(Path(d).glob('*.raw.png'))),2)
    def test_exhaustion(self):
        with tempfile.TemporaryDirectory() as d:
            e=LocalEngine(EngineConfig(),output=d)
            with patch.object(e,'render',return_value=Image.new('RGBA',(128,192))):
                with self.assertRaises(QualityRejected): e.generate_checked('elf')
    def test_cancel_before_save(self):
        with tempfile.TemporaryDirectory() as d:
            e=LocalEngine(EngineConfig(),output=d)
            with patch.object(e,'render') as render:
                with self.assertRaises(GenerationCancelled): e.generate_checked('elf',stop=lambda:True)
            render.assert_not_called()
            self.assertFalse(list(Path(d).glob('*.png')))
    def test_reference_and_control(self):
        with tempfile.TemporaryDirectory() as d:
            e=LocalEngine(EngineConfig(),output=d)
            ref=Path(d)/'ref.png'; sample().save(ref)
            with patch.object(e,'render',return_value=sample()) as render:
                p=e.generate_checked('elf',reference=ref,control=ref,identity=ref,seed=41)
            args=render.call_args.kwargs
            self.assertEqual(args['reference'],ref)
            self.assertEqual(args['control'],ref)
            self.assertEqual(args['identity'],ref)
            self.assertTrue(args['single_character'])
            self.assertTrue(p.exists())
    def test_requirements_do_not_get_displaced_by_results(self):
        rows=[{'kind':'requirement','text':'style'}]+[{'kind':'result','text':str(i)} for i in range(100)]
        self.assertIn(rows[0],context_memory(rows))

if __name__=='__main__': unittest.main()
