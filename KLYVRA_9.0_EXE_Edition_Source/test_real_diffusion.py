"""Execute actual SDXL denoising with small synthetic networks (not pretrained art)."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from PIL import Image
from local_engine import LocalEngine, EngineConfig


class ActualDiffusion(unittest.TestCase):
    def test_tiny_sdxl_text_and_mask(self):
        if not importlib.util.find_spec("diffusers"):
            if os.environ.get("KLYVRA_REQUIRE_DIFFUSERS") == "1": self.fail("Diffusers missing")
            self.skipTest("Diffusers not installed")
        import torch
        from diffusers import (AutoencoderKL, DDIMScheduler, UNet2DConditionModel,
                               StableDiffusionXLPipeline, StableDiffusionXLInpaintPipeline)
        from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
        from peft import LoraConfig
        torch.set_num_threads(2)
        torch.manual_seed(11)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/"vocab.json").write_text(json.dumps({"<|startoftext|>":0,"<|endoftext|>":1,"a</w>":2}))
            (root/"merges.txt").write_text("#version: 0.2\n")
            tokenizer=CLIPTokenizer(str(root/"vocab.json"),str(root/"merges.txt"),model_max_length=16)
            cfg=CLIPTextConfig(vocab_size=3,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                               num_attention_heads=4,max_position_embeddings=16,projection_dim=32,
                               bos_token_id=0,eos_token_id=1,pad_token_id=1)
            vae=AutoencoderKL(in_channels=3,out_channels=3,down_block_types=("DownEncoderBlock2D","DownEncoderBlock2D"),
                              up_block_types=("UpDecoderBlock2D","UpDecoderBlock2D"),block_out_channels=(16,32),
                              latent_channels=4,norm_num_groups=4,sample_size=32)
            unet=UNet2DConditionModel(sample_size=32,in_channels=4,out_channels=4,layers_per_block=1,
                                    block_out_channels=(16,32),down_block_types=("DownBlock2D","CrossAttnDownBlock2D"),
                                    up_block_types=("CrossAttnUpBlock2D","UpBlock2D"),cross_attention_dim=64,
                                    attention_head_dim=(2,4),norm_num_groups=4,addition_embed_type="text_time",
                                    addition_time_embed_dim=8,projection_class_embeddings_input_dim=80)
            unet.add_adapter(LoraConfig(r=2,lora_alpha=2,target_modules=["to_q","to_k","to_v","to_out.0"]))
            base=StableDiffusionXLPipeline(vae=vae,text_encoder=CLIPTextModel(cfg),
                                          text_encoder_2=CLIPTextModelWithProjection(cfg),tokenizer=tokenizer,
                                          tokenizer_2=tokenizer,unet=unet,scheduler=DDIMScheduler(),add_watermarker=False)
            def factory(mode,control,ip,policy):
                assert policy=="cpu" and not control and not ip
                if mode=="text": return base
                return StableDiffusionXLInpaintPipeline(**base.components,add_watermarker=False)
            engine=LocalEngine(EngineConfig(offline=True),torch,factory)
            try:
                result=engine.render("a",sprite=False,size=(64,64),steps=2,seed=42)
                self.assertEqual(result.size,(64,64))
                again=engine.render("a",sprite=False,size=(64,64),steps=2,seed=42)
                self.assertEqual(result.tobytes(),again.tobytes())
                src=result.convert("RGBA")
                mask=Image.new("L",src.size);mask.paste(255,(16,16,48,48))
                edited=engine.render("a",reference=src,mask=mask,seed=1,strength=1.,size=(64,64),steps=2,sprite=False)
                self.assertEqual(edited.getpixel((0,0)),src.getpixel((0,0)))
                self.assertEqual(edited.size,src.size)
            finally:
                engine.close()


if __name__=="__main__": unittest.main()
