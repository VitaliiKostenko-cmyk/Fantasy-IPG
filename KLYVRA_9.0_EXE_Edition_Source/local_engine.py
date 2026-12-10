from pathlib import Path
from uuid import uuid4
from threading import RLock

def generation_settings(vram_gib, prompt):
    size = (512, 512)
    if vram_gib >= 6:
        if any(x in prompt.lower() for x in ('landscape', 'панорама', 'пейзаж')):
            size = (768, 512)
        elif any(x in prompt.lower() for x in ('portrait', 'портрет')):
            size = (512, 768)
    return dict(width=size[0], height=size[1], num_inference_steps=30 if vram_gib >= 6 else 25, guidance_scale=7.0)

class LocalEngine:
    def __init__(self):
        self.pipe = None
        self.edit_pipe = None
        self.vram = 0
        self.lock = RLock()

    def available_vram(self):
        import torch
        if not torch.cuda.is_available():
            return 0
        free, total = torch.cuda.mem_get_info()
        return min(self.vram, (free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) / 2**30)

    def get_pipeline(self, status, edit=False):
        import torch
        from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline
        with self.lock:
            if self.pipe is None:
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
                self.vram = torch.cuda.get_device_properties(0).total_memory / 2**30 if device == 'cuda' else 0
                status(f'Завантаження моделі, пристрій: {device}…')
                pipe = StableDiffusionPipeline.from_pretrained('stable-diffusion-v1-5/stable-diffusion-v1-5', torch_dtype=torch.float16 if device=='cuda' else torch.float32, use_safetensors=True).to(device)
                pipe.enable_attention_slicing()
                pipe.enable_vae_slicing()
                self.pipe = pipe
            if edit:
                if self.edit_pipe is None:
                    self.edit_pipe = StableDiffusionImg2ImgPipeline(**self.pipe.components)
                    self.edit_pipe.enable_attention_slicing()
                return self.edit_pipe
            return self.pipe

    def generate(self, prompt, status=lambda s: None):
        with self.lock:
            pipe = self.get_pipeline(status)
            settings = generation_settings(self.available_vram(), prompt)
            status('Генерую локально…')
            def progress(pipe, step, timestep, kwargs):
                status(f"Генерація: крок {step+1}/{settings['num_inference_steps']}")
                return kwargs
            image = pipe(prompt, callback_on_step_end=progress, negative_prompt="blurry, low quality, distorted anatomy, malformed hands, duplicate limbs", **settings).images[0]
            root = Path.home()/'Documents'/'KLYVRA'/'LOCAL'
            root.mkdir(parents=True, exist_ok=True)
            path = root/(uuid4().hex+'.png')
            with path.open('xb') as f: image.save(f, format='PNG')
            return path
