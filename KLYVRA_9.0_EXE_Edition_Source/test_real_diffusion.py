"""Execute actual SDXL denoising with small synthetic networks (not pretrained art)."""
import importlib.util
import json
import os
from pathlib import Path
from dataclasses import replace
import tempfile
import unittest
from PIL import Image
from local_engine import LocalEngine, EngineConfig, configure_scheduler, convert_plain_sdxl_mode


class ActualDiffusion(unittest.TestCase):
    def test_tiny_sdxl_text_and_mask(self):
        if not importlib.util.find_spec("diffusers"):
            if os.environ.get("KLYVRA_REQUIRE_DIFFUSERS") == "1": self.fail("Diffusers missing")
            self.skipTest("Diffusers not installed")
        import torch
        from diffusers import (AutoencoderKL, DDIMScheduler, UNet2DConditionModel,
                               StableDiffusionXLPipeline, StableDiffusionXLInpaintPipeline, StableDiffusionXLImg2ImgPipeline)
        from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
        from peft import LoraConfig, get_peft_model_state_dict
        from diffusers.utils import convert_state_dict_to_diffusers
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
            unet.requires_grad_(False)
            unet.add_adapter(LoraConfig(r=2,lora_alpha=2,target_modules=["to_q","to_k","to_v","to_out.0"]))
            # One actual optimizer step on synthetic noise; no trained artistic checkpoint.
            params=[p for p in unet.parameters() if p.requires_grad]
            self.assertTrue(params)
            before=[p.detach().clone() for p in params]
            opt=torch.optim.AdamW(params,lr=.001)
            hidden=torch.randn(1,16,64)
            sample=torch.randn(1,4,16,16)
            noise=torch.randn_like(sample)
            prediction=unet(sample,torch.tensor([5]),encoder_hidden_states=hidden,
                            added_cond_kwargs={"text_embeds":torch.randn(1,32),"time_ids":torch.zeros(1,6)}).sample
            loss=torch.nn.functional.mse_loss(prediction,noise)
            loss.backward(); opt.step(); opt.zero_grad()
            self.assertTrue(any(not torch.equal(a,b) for a,b in zip(before,params)))
            unet.eval()
            lora_dir=root/"lora"; lora_dir.mkdir()
            StableDiffusionXLPipeline.save_lora_weights(
                lora_dir,unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(unet)),
                safe_serialization=True)
            self.assertTrue((lora_dir/"pytorch_lora_weights.safetensors").is_file())
            base=StableDiffusionXLPipeline(vae=vae,text_encoder=CLIPTextModel(cfg),
                                          text_encoder_2=CLIPTextModelWithProjection(cfg),tokenizer=tokenizer,
                                          tokenizer_2=tokenizer,unet=unet,scheduler=DDIMScheduler(),add_watermarker=False)
            # Exercise actual staged VAE and dual CLIP encoding on tiny CPU models.
            from studio_train import encode_records
            image=root/"tiny.png";Image.new("RGB",(64,64),"white").save(image)
            records=encode_records(torch,base,{"train":[(image,"a")],"validation":[(image,"a")]},
                                   64,"cpu",lambda _:None,lambda:False)
            for split in ("train","validation"):
                lat,hidden,pooled,time_ids=records[split][0]
                self.assertEqual(lat.shape[1],4)
                self.assertEqual(hidden.shape[-1],64)
                self.assertEqual(pooled.shape[-1],32)
                self.assertEqual(time_ids.tolist(),[[64,64,0,0,64,64]])
                self.assertTrue(all(t.device.type=="cpu" and torch.isfinite(t).all() for t in records[split][0]))
            base.load_lora_weights(lora_dir,weight_name="pytorch_lora_weights.safetensors",adapter_name="trained_copy")
            base.set_adapters(["trained_copy"],adapter_weights=[1.0])
            configure_scheduler(base,"dpmpp_2m_karras")
            self.assertEqual(type(base.scheduler).__name__,"DPMSolverMultistepScheduler")
            self.assertTrue(base.scheduler.config.use_karras_sigmas)
            def factory(mode,control,ip,policy):
                assert policy=="cpu" and not control and not ip
                if mode=="text": return base
                if mode=="edit":return StableDiffusionXLImg2ImgPipeline(**base.components,add_watermarker=False)
                return StableDiffusionXLInpaintPipeline(**base.components,add_watermarker=False)
            engine=LocalEngine(EngineConfig(offline=True,scheduler="dpmpp_2m_karras"),torch,factory)
            try:
                result=engine.render("a",sprite=False,size=(64,64),steps=2,seed=42)
                self.assertEqual(result.size,(64,64))
                self.assertEqual(len(engine.last_run["denoising_trace"]),2)
                self.assertTrue(all(x["latent_abs_max"] is not None for x in engine.last_run["denoising_trace"]))
                again=engine.render("a",sprite=False,size=(64,64),steps=2,seed=42)
                self.assertEqual(result.tobytes(),again.tobytes())
                # Cached embeddings must produce exactly the same bytes as uncached
                # text at a fixed seed on actual (tiny synthetic) SDXL weights.
                engine.config=replace(engine.config,cache_text_embeddings=True)
                cached=engine.render("a",sprite=False,size=(64,64),steps=2,seed=42)
                self.assertFalse(engine.last_run["timing"]["text_embeddings_reused"])
                self.assertEqual(result.tobytes(),cached.tobytes())
                warm=engine.render("a",sprite=False,size=(64,64),steps=2,seed=42)
                self.assertTrue(engine.last_run["timing"]["text_embeddings_reused"])
                self.assertEqual(cached.tobytes(),warm.tobytes())
                self.assertEqual(engine.last_run["conditioning"]["prompt"],"a")
                # Exercise the new original geometric img2img draft with actual
                # tiny SDXL denoising (not a pretrained artistic result).
                engine._mode_converter=convert_plain_sdxl_mode
                resident_unet=engine.pipe.unet
                resident_vae=engine.pipe.vae
                vae_flags=(resident_vae.use_slicing,resident_vae.use_tiling)
                draft=engine.render("a",draft=True,view="front",pose="neutral",single_character=True,
                                    size=(64,64),steps=2,strength=1.,seed=7)
                self.assertEqual(draft.size,(64,64))
                self.assertTrue(engine.last_run["composition_draft"])
                self.assertEqual(engine.last_run["mode"],"edit")
                self.assertTrue(engine.last_run["timing"]["mode_weights_reused"])
                self.assertIs(engine.pipe.unet,resident_unet)
                self.assertEqual(len(engine.last_run["draft_pixel_sha256"]),64)
                back=engine.render("a",sprite=False,size=(64,64),steps=2,seed=42)
                self.assertTrue(engine.last_run["timing"]["mode_weights_reused"])
                self.assertIs(engine.pipe.unet,resident_unet)
                self.assertIs(engine.pipe.vae,resident_vae)
                self.assertEqual((resident_vae.use_slicing,resident_vae.use_tiling),vae_flags)
                self.assertIsNone(engine.pipe.watermark)
                self.assertEqual(back.tobytes(),result.tobytes())
                # Actual non-square VAE latent and SDXL size conditioning.
                portrait=root/"portrait.png";Image.new("RGB",(64,96),"white").save(portrait)
                rec=encode_records(torch,base,{"train":[(portrait,"a")]},64,"cpu",lambda _:None,lambda:False)["train"][0]
                self.assertEqual(rec[3].tolist(),[[96,64,0,0,96,64]])
                self.assertNotEqual(rec[0].shape[-2],rec[0].shape[-1])
                src=result.convert("RGBA")
                mask=Image.new("L",src.size);mask.paste(255,(16,16,48,48))
                edited=engine.render("a",reference=src,mask=mask,seed=1,strength=1.,size=(64,64),steps=2,sprite=False)
                self.assertEqual(edited.getpixel((0,0)),src.getpixel((0,0)))
                self.assertEqual(edited.size,src.size)
                self.assertTrue(engine.last_run["timing"]["mode_weights_reused"])
                self.assertIs(engine.pipe.unet,resident_unet)
                self.assertIs(engine.pipe.vae,resident_vae)
                self.assertIn("process_ram",engine.last_run)
                # New detail route: actual denoising in both modes on tiny
                # random SDXL weights, plus an exact non-grid raster export.
                from art_studio import render_art
                from art_options import ArtOptions
                folder,report=render_art(engine,"a",None,"image",root/"art",
                    options=ArtOptions((65,63),"png","detail",42))
                self.assertEqual(report["refinement"]["status"],"complete")
                self.assertTrue(report["initial_generation"]["denoising_trace"])
                self.assertTrue(report["generation"]["denoising_trace"])
                self.assertEqual(report["generation"]["mode"],"edit")
                self.assertTrue((folder/"first_pass.png").is_file())
                with Image.open(folder/report["export"]["file"]) as exported:
                    self.assertEqual(exported.size,(65,63))
                # Actual natural-message dispatcher, context follow-up and file
                # export through the same desktop worker method (tiny SDXL).
                from simple import SimpleApp
                from natural_art import ArtSession,route_message
                from studio_assets import SpriteLibrary
                import queue,threading
                app=SimpleApp.__new__(SimpleApp)
                app.output=root/"dialog_art";app.output.mkdir()
                app.art_session=ArtSession(root/"dialog_context.json",app.output)
                app.library=SpriteLibrary(app.output,root/"dialog_sprites.json",None)
                app.stop=threading.Event();app.q=queue.Queue();app.engine=engine
                app.trial_lora_base=None;app.get_engine=lambda *args:engine
                def send(message):
                    ctx=app.art_session.load()
                    action,args=route_message(message,False,ctx["kind"] if ctx else None)
                    return app.perform(action,args,[],lambda _:None)
                _,initial=send("draw a landscape 65x63 draft")
                self.assertTrue(initial.is_file())
                self.assertEqual(engine.last_run["mode"],"text")
                # The English request avoids requiring a local translator
                # in CI. Patch only translation, not the diffusion pipeline.
                from unittest.mock import patch
                with patch("simple.translate_prompt",return_value="a"):
                    _,edit=send("add trees")
                self.assertTrue(edit.is_file());self.assertNotEqual(edit,initial)
                self.assertEqual(engine.last_run["mode"],"edit")
                self.assertTrue(engine.last_run["denoising_trace"])
                context=app.art_session.checked()
                original_input=app.art_session.resolve_pointer(context["recipe"]["reference"])
                with patch("simple.translate_prompt",return_value="a"):
                    _,variant=send("try again")
                self.assertNotEqual(variant,edit)
                self.assertEqual(app.art_session.resolve_pointer(app.art_session.checked()["recipe"]["reference"]),original_input)
                self.assertEqual(engine.last_run["mode"],"edit")
                self.assertTrue(engine.last_run["denoising_trace"])
                self.assertEqual(send("undo")[1],context["path"])
                self.assertEqual(send("redo")[1],app.art_session.checked()["path"])
                _,exported=send("save 123x187 WebP")
                with Image.open(exported) as rendered:
                    self.assertEqual((rendered.size,rendered.format),((123,187),"WEBP"))
            finally:
                engine.close()


if __name__=="__main__": unittest.main()

