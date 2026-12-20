import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from PIL import Image,ImageDraw
from local_engine import EngineConfig,LocalEngine,bounded_prompts
from studio_lora import TrainingStudio
from studio_gpu import gpu_smoke
from studio_dialog import parse
from studio_assets import digest
from test_graphics_generation import Factory,FakeCuda,FakeGenerator,engine
from test_sdxl import sample

class VramRegression(unittest.TestCase):
    def test_available_memory_cold_size(self):
        class BusyCuda(FakeCuda):
            def mem_get_info(self):return 3*2**30,24*2**30
        f=Factory(); e=LocalEngine(EngineConfig(),SimpleNamespace(cuda=BusyCuda(24),Generator=FakeGenerator),f)
        e.render('sprite')
        self.assertEqual(e.last_run['size'],(512,768));self.assertEqual(e.last_run['device'],'offload')
        self.assertEqual(e.last_run['vram']['auto_budget_gib'],3)
    def test_recovered_size_stays_small(self):
        f=Factory({'cuda':'CUDA out of memory'});e=engine(f)
        e.render('sprite',seed=7);first=e.last_run['size']
        e.render('sprite',seed=8)
        self.assertEqual(e.last_run['size'],first)
        self.assertEqual(len(f.builds),2)
        self.assertTrue(e.last_run['timing']['pipeline_reused'])
        self.assertGreaterEqual(e.last_run['vram']['auto_recovery_level'],1)
    def test_second_recovery_reduces_again(self):
        f=Factory({'cuda':'CUDA out of memory','offload':'CUDA out of memory'});e=engine(f)
        e.render('sprite')
        self.assertEqual(e.last_run['size'],(384,576))
        e.render('sprite')
        self.assertEqual(e.last_run['size'],(384,576))
    def test_telemetry(self):
        class MeasuredCuda(FakeCuda):
            def reset_peak_memory_stats(self):self.reset=True
            def memory_allocated(self):return 1024*2**20
            def memory_reserved(self):return 2048*2**20
            def max_memory_allocated(self):return 3072*2**20
            def max_memory_reserved(self):return 4096*2**20
        cuda=MeasuredCuda(16)
        e=LocalEngine(EngineConfig(),SimpleNamespace(cuda=cuda,Generator=FakeGenerator),Factory())
        e.render('sprite')
        self.assertTrue(cuda.reset);self.assertEqual(e.last_run['vram']['after']['peak_allocated_mib'],3072)
    def test_style_anchor_dual(self):
        class Tok:
            model_max_length=20
            def num_special_tokens_to_add(self,pair=False):return 2
            def encode(self,text,add_special_tokens=False):return text.split()
            def decode(self,ids,skip_special_tokens=True):return ' '.join(ids)
        p=bounded_prompts(SimpleNamespace(tokenizer=Tok(),tokenizer_2=Tok()),'adult elf with purple coat and gold embroidery '*20,True,True)
        self.assertIn('one character only',p['prompt'])
        self.assertIn('cel shading',p['prompt_2'])
        self.assertIn('adult elf',p['prompt_2'])

class TrainingPreparation(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.studio=TrainingStudio(self.root/'lora',Path(__file__).parent/'reference_assets')
    def tearDown(self):self.tmp.cleanup()
    def test_bundled_seed_is_approved_but_not_dataset(self):
        r=self.studio.seed();self.assertTrue(r['approved_for_training']);self.assertTrue(r['rights_confirmed'])
        self.assertEqual(self.studio.seed()['sample_id'],r['sample_id'])
        report=self.studio.status();self.assertEqual(report['eligible_sample_count'],1)
        self.assertFalse(report['ready_for_training'])
        with self.assertRaises(ValueError):self.studio.prepare()
    def test_pending_needs_explicit_review(self):
        self.studio.seed()
        p=self.root/'candidate.png';sample().save(p)
        row=self.studio.stage(p,'independent_sample','original fictional adult character')
        self.assertFalse(row['approved_for_training'])
        self.assertEqual(self.studio.status()['eligible_sample_count'],1)
        self.studio.review(row['sample_id'],'owned','Explicit local ML rights and visual approval for test fixture')
        self.assertTrue(self.studio.status()['ready_for_training'])
        folder,audit=self.studio.prepare()
        self.assertEqual(audit['counts'],{'train':1,'validation':1})
        self.assertTrue((folder/'dataset_audit.json').is_file())
    def test_variants_same_family_block(self):
        self.studio.seed();p=self.root/'candidate.png';sample().save(p)
        row=self.studio.stage(p,'klyvra_dark_elf_design','related design')
        self.studio.review(row['sample_id'],'owned','Rights for test fixture')
        self.assertFalse(self.studio.status()['ready_for_training'])
    def test_tampered_caption_blocked(self):
        p=self.root/'candidate.png';sample().save(p)
        row=self.studio.stage(p,'independent_sample','description')
        (self.studio.root/row['caption_file']).write_text('tamper')
        with self.assertRaises(ValueError):self.studio.review(row['sample_id'],'owned','Test')
    def test_commands(self):
        self.assertEqual(parse('Додай оригінал LoRA courier: original blue coat',True)[0],'lora_stage')
        self.assertEqual(parse('Затверджую LoRA abcdef: owned; дозволяю навчання')[0],'lora_review')
        self.assertEqual(parse('Тест SDXL GPU з референсом')[0],'gpu_smoke')

class GpuSmoke(unittest.TestCase):
    def test_no_cuda_never_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Factory();e=engine(f,gib=0)
            path,report=gpu_smoke(e,tmp)
            self.assertFalse(report['passed']);self.assertFalse(f.builds)
            self.assertTrue(path.exists())
    def test_gpu_smoke_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Factory();e=engine(f);cfg=e.config
            path,r=gpu_smoke(e,tmp,identity=sample(),control=sample())
            self.assertTrue(r['passed']);self.assertFalse(r['art_approved'])
            self.assertEqual(r['actual']['steps'],4)
            self.assertEqual(r['sha256'],digest(Path(tmp)/r['image']))
            self.assertEqual(f.builds[0][:3],('text',True,True));self.assertEqual(e.config,cfg)
    def test_gpu_failure_no_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Factory({'cuda':'CUDA unknown error'});e=engine(f)
            _,r=gpu_smoke(e,tmp)
            self.assertFalse(r['passed']);self.assertNotIn('cpu',[x[-1] for x in f.builds])
