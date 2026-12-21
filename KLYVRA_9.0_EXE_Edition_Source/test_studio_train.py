"""Offline safety and genuine tiny synthetic SDXL optimizer verification."""
import importlib.util,json,os,tempfile,unittest
from pathlib import Path
from PIL import Image
from studio_train import checked_dataset,checked_weights,fit_lora,STYLE_TRIGGER,WEIGHTS
from studio_assets import digest
from studio_lora import TrainingStudio
from studio_dialog import parse
from test_sdxl import sample
from local_engine import GenerationCancelled

class DatasetGuard(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.studio=TrainingStudio(self.root/'lora',Path(__file__).parent/'reference_assets')
        self.studio.seed()
    def tearDown(self):self.temp.cleanup()
    def prepared(self):
        p=self.root/'other.png';sample().save(p)
        row=self.studio.stage(p,'independent_fixture','original fictional adult in purple coat')
        self.studio.review(row['sample_id'],'owned','Test fixture only')
        return self.studio.prepare()[0]
    def test_single_reference_prevents_training(self):
        with self.assertRaises(ValueError):self.studio.prepare()
    def test_caption_trigger_and_validation_split(self):
        folder=self.prepared()
        res,rows=checked_dataset(folder)
        self.assertEqual(res,768)
        self.assertEqual(len(rows['train']),1);self.assertEqual(len(rows['validation']),1)
        self.assertTrue(all(c.startswith(STYLE_TRIGGER+', ') for items in rows.values() for p,c in items))
    def test_tampering_rejected(self):
        folder=self.prepared()
        file=next((folder/'train').glob('*.png'));file.write_bytes(file.read_bytes()+b'tamper')
        with self.assertRaisesRegex(ValueError,'modified'):checked_dataset(folder)
    def test_candidate_weights_integrity(self):
        folder=self.studio.root/('training-'+'a'*32);folder.mkdir()
        path=folder/WEIGHTS;path.write_bytes(b'synthetic fixture not real weights')
        (folder/'report.json').write_text(json.dumps({'status':'candidate','weights':WEIGHTS,'sha256':digest(path),'art_approved':False}))
        self.assertEqual(checked_weights(self.studio.root,'aaaaaa')[0],path)
        path.write_bytes(b'tamper')
        with self.assertRaises(ValueError):checked_weights(self.studio.root,'aaaaaa')
    def test_dialog(self):
        for cmd,action in [('Навчи LoRA','lora_train'),('Тестуй LoRA abcdef','lora_trial'),('Вимкни LoRA','lora_disable')]:
            self.assertEqual(parse(cmd)[0],action)

class TinyTraining(unittest.TestCase):
    def test_real_optimizer_and_safe_weight_export(self):
        if not importlib.util.find_spec('diffusers'):
            if os.getenv('KLYVRA_REQUIRE_DIFFUSERS')=='1':self.fail('Diffusers missing')
            self.skipTest('Diffusers not installed')
        import torch
        from diffusers import UNet2DConditionModel,DDPMScheduler,StableDiffusionXLPipeline
        from peft import get_peft_model_state_dict
        from diffusers.utils import convert_state_dict_to_diffusers
        from safetensors.torch import load_file
        torch.set_num_threads(2);torch.manual_seed(12)
        unet=UNet2DConditionModel(sample_size=16,in_channels=4,out_channels=4,layers_per_block=1,
            block_out_channels=(16,32),down_block_types=('DownBlock2D','CrossAttnDownBlock2D'),
            up_block_types=('CrossAttnUpBlock2D','UpBlock2D'),cross_attention_dim=64,
            attention_head_dim=(2,4),norm_num_groups=4,addition_embed_type='text_time',
            addition_time_embed_dim=8,projection_class_embeddings_input_dim=80)
        scheduler=DDPMScheduler(num_train_timesteps=20)
        def record():return (torch.randn(1,4,16,16),torch.randn(1,16,64),torch.randn(1,32),torch.zeros(1,6))
        original={n:p.detach().clone() for n,p in unet.named_parameters()}
        metrics=fit_lora(torch,unet,scheduler,[record()],[record()],device='cpu',rank=2,steps=2)
        self.assertEqual(metrics['steps'],2);self.assertFalse(metrics['art_approved'])
        self.assertGreater(metrics['trainable_parameters'],0)
        self.assertEqual(len(metrics['validation_history']),2)
        best=min(metrics['validation_history'],key=lambda row:row['loss'])
        self.assertEqual(metrics['selected_checkpoint_step'],best['step'])
        self.assertEqual(metrics['validation_loss_after'],best['loss'])
        self.assertTrue(all(not p.requires_grad for n,p in unet.named_parameters() if 'lora_' not in n))
        # Existing frozen weights are untouched (PEFT wraps some as .base_layer).
        for n,p in unet.named_parameters():
            if 'lora_' not in n:self.assertTrue(torch.equal(p,original[n.replace('.base_layer','')]))
        state=get_peft_model_state_dict(unet)
        self.assertTrue(any(torch.count_nonzero(v).item()>0 for k,v in state.items() if 'lora_B' in k))
        with tempfile.TemporaryDirectory() as temp:
            StableDiffusionXLPipeline.save_lora_weights(temp,unet_lora_layers=convert_state_dict_to_diffusers(state),safe_serialization=True)
            loaded=load_file(str(Path(temp)/WEIGHTS));self.assertTrue(loaded)
