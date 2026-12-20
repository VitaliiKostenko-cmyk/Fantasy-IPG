"""Reusable SDXL generation with bounded VRAM recovery and review-only sprites."""
import gc
import json
import os
import secrets
from pathlib import Path
from uuid import uuid4
from threading import RLock
from PIL import Image, ImageOps
from sprite_quality import inspect_sprite

SDXL = 'stabilityai/stable-diffusion-xl-base-1.0'
STYLE = 'original_cel_rpg_v1'
STYLE_PROMPT = ('original fantasy RPG character, polished hand-painted cel shading, clean confident silhouette, '
                'detailed tailored costume, controlled highlights and shadows, single adult character, '
                'full body from head to boots, centered with generous margins, plain neutral background')
NEGATIVE = ('multiple characters, character sheet, extra limbs, duplicated face, malformed hands, '
            'cropped head, cropped feet, text, watermark, blurry, low detail, busy scenery')

class GenerationCancelled(RuntimeError): pass
class QualityRejected(RuntimeError): pass

def generation_settings(vram_gib, prompt, sprite=False):
    # Keep legacy sizing for plain assets; use SDXL portrait framing for character sprites.
    if sprite:
        size = (832, 1216) if vram_gib >= 12 else (640, 960) if vram_gib >= 6 else (512, 768)
    else:
        size = (512, 512)
        if vram_gib >= 6:
            if any(x in prompt.lower() for x in ('landscape', 'панорама', 'пейзаж')):
                size = (768, 512)
            elif any(x in prompt.lower() for x in ('portrait', 'портрет')):
                size = (512, 768)
    return dict(width=size[0], height=size[1], num_inference_steps=30 if vram_gib >= 6 else 25, guidance_scale=6.0)

def read_config():
    p = Path(os.getenv('KLYVRA_GRAPHICS_CONFIG', str(Path.home()/'KLYVRA-data'/'graphics.json')))
    if not p.exists(): return {}
    config = json.loads(p.read_text(encoding='utf-8'))
    if not isinstance(config, dict): raise ValueError('graphics.json must contain an object')
    return config

def prepare_image(path, size):
    with Image.open(path) as src:
        if src.width*src.height > 16000000: raise ValueError('Reference is too large')
        im = ImageOps.exif_transpose(src).convert('RGBA')
        bg = Image.new('RGBA',im.size,'white'); bg.alpha_composite(im)
        return ImageOps.pad(bg.convert('RGB'), size, color='white')

class LocalEngine:
    def __init__(self, config=None, output=None):
        self.config = read_config() if config is None else dict(config)
        self.output = Path(output or Path.home()/'Documents'/'KLYVRA'/'LOCAL')
        self.pipe = self.edit_pipe = None
        self.key = None
        self.device = None
        self.vram = 0
        self.lock = RLock()
        self._matte_session = None

    def available_vram(self):
        import torch
        if not torch.cuda.is_available(): return 0
        free, _ = torch.cuda.mem_get_info()
        return max(0,(free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) / 2**30)

    def release(self):
        with self.lock:
            self.pipe = self.edit_pipe = self.key = None
            self.device = None
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available(): torch.cuda.empty_cache()
            except ImportError: pass

    def get_pipeline(self, status, edit=False, *, reference=False, control=False, low_memory=False):
        import torch
        from diffusers import (StableDiffusionXLPipeline, StableDiffusionXLImg2ImgPipeline,
                               StableDiffusionXLControlNetPipeline, StableDiffusionXLControlNetImg2ImgPipeline,
                               ControlNetModel)
        with self.lock:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            adapter = self.config.get('ip_adapter') if reference else None
            if control and not self.config.get('controlnet'):
                raise ValueError('Configure an SDXL ControlNet model before using a control image.')
            key = (edit, bool(adapter), control, low_memory, device)
            if self.pipe is not None and self.key == key: return self.pipe
            self.release()
            self.device = device
            self.vram = self.available_vram() if device == 'cuda' else 0
            dtype = torch.float16 if device == 'cuda' else torch.float32
            kwargs = dict(torch_dtype=dtype, use_safetensors=True)
            if control:
                kwargs['controlnet'] = ControlNetModel.from_pretrained(self.config['controlnet'], **kwargs)
                cls = StableDiffusionXLControlNetImg2ImgPipeline if edit else StableDiffusionXLControlNetPipeline
            else:
                cls = StableDiffusionXLImg2ImgPipeline if edit else StableDiffusionXLPipeline
            status(f'SDXL: завантаження моделі ({device})')
            pipe = cls.from_pretrained(self.config.get('model',SDXL), **kwargs)
            if adapter:
                if not isinstance(adapter,dict) or not all(isinstance(adapter.get(k),str) and adapter[k] for k in ('model','subfolder','weight_name')):
                    raise ValueError('ip_adapter requires model, subfolder, weight_name')
                options = {k:adapter[k] for k in ('subfolder','weight_name')}
                if adapter.get('image_encoder_folder'): options['image_encoder_folder'] = adapter['image_encoder_folder']
                pipe.load_ip_adapter(adapter['model'], **options)
                pipe.set_ip_adapter_scale(float(adapter.get('scale',.55)))
            if self.config.get('lora'):
                lora = Path(self.config['lora']).expanduser()
                if not lora.is_file() or lora.suffix.lower() != '.safetensors':
                    raise ValueError('LoRA must be a local approved .safetensors file')
                pipe.load_lora_weights(str(lora.parent), weight_name=lora.name, adapter_name='original')
                pipe.set_adapters(['original'], adapter_weights=[float(self.config.get('lora_scale',.8))])
            pipe.enable_vae_slicing()
            pipe.enable_vae_tiling()
            if device == 'cuda' and (low_memory or self.vram < 6):
                pipe.enable_sequential_cpu_offload()
            elif device == 'cuda' and self.vram < 12:
                pipe.enable_model_cpu_offload()
            else:
                pipe.to(device)
            self.pipe = pipe; self.key = key
            return pipe

    def _matte(self, image):
        im = image.convert('RGBA')
        if im.getchannel('A').getextrema()[0] == 0: return im
        from rembg import new_session, remove
        if self._matte_session is None:
            self._matte_session = new_session('isnet-general-use', providers=['CPUExecutionProvider'])
        return remove(im.convert('RGB'), session=self._matte_session).convert('RGBA')

    def _render(self, prompt, status, *, seed, sprite, reference, control_image, strength, stop, low_memory):
        import torch
        if stop(): raise GenerationCancelled('Генерацію зупинено.')
        # An attached reference means img2img, optionally strengthened with the configured IP-Adapter.
        pipe = self.get_pipeline(status, edit=reference is not None,
                                 reference=reference is not None, control=control_image is not None,
                                 low_memory=low_memory)
        settings = generation_settings(0 if low_memory else self.vram,prompt,sprite)
        size = (settings['width'],settings['height'])
        def progress(pipe, step, timestep, kwargs):
            if stop(): raise GenerationCancelled('Генерацію зупинено.')
            status(f"SDXL: крок {step+1}/{settings['num_inference_steps']}")
            return kwargs
        args = dict(prompt=(prompt+', '+STYLE_PROMPT) if sprite else prompt,
                    negative_prompt=NEGATIVE, generator=torch.Generator(device='cpu').manual_seed(seed),
                    callback_on_step_end=progress, **settings)
        if reference is not None:
            # SDXL img2img derives dimensions from the input image, not text2img width/height arguments.
            args.pop('width'); args.pop('height')
            args.update(image=prepare_image(reference,size),strength=strength)
            if self.config.get('ip_adapter'): args['ip_adapter_image'] = prepare_image(reference,size)
        if control_image is not None:
            args['control_image' if reference is not None else 'image'] = prepare_image(control_image,size)
            args['controlnet_conditioning_scale'] = float(self.config.get('controlnet_scale',.65))
        return pipe(**args).images[0]

    def generate(self, prompt, status=lambda s: None, *, sprite=True, seed=None, reference=None,
                 control_image=None, strength=.35, stop=lambda:False, candidates=2):
        if not isinstance(prompt,str) or not prompt.strip() or len(prompt)>2000:
            raise ValueError('Invalid generation prompt')
        if not .1 <= strength <= .85 or type(candidates) is not int or not 1<=candidates<=3:
            raise ValueError('Invalid generation settings')
        if seed is not None and (type(seed) is not int or not 0<=seed<2**32):
            raise ValueError('Invalid seed')
        if stop(): raise GenerationCancelled('Генерацію зупинено.')
        with self.lock:
            self.output.mkdir(parents=True,exist_ok=True)
            low_memory = False
            attempts = candidates if sprite else 1
            last = None
            for idx in range(attempts):
                current_seed = (seed+idx) % 2**32 if seed is not None else secrets.randbits(32)
                status(f'Кандидат {idx+1}/{attempts}; seed {current_seed}')
                for recovery in range(2):
                    try:
                        image = self._render(prompt,status,seed=current_seed,sprite=sprite,reference=reference,
                                             control_image=control_image,strength=strength,stop=stop,low_memory=low_memory)
                    except RuntimeError as exc:
                        message = str(exc).lower()
                        recoverable = 'out of memory' in message or 'cuda error: unknown error' in message
                        if not recoverable or recovery:
                            self.release()
                            raise
                    else:
                        break
                    self.release(); low_memory = True
                    status('Недостатньо VRAM / CUDA: повтор із меншим полотном і CPU offload.')
                if stop(): raise GenerationCancelled('Генерацію зупинено.')
                path = self.output/(uuid4().hex+'.png')
                if sprite:
                    # Save the raw candidate before matting; failure never pretends to be a finished sprite.
                    raw = path.with_suffix('.raw.png'); image.save(raw,format='PNG')
                    status('Видаляю фон і перевіряю спрайт…')
                    image = self._matte(image)
                    qc = inspect_sprite(image)
                else:
                    qc = {'passed': True,'requires_human_review': True,'sprite_checks_applied': False}
                image.save(path,format='PNG')
                report = dict(qc, seed=current_seed, model=self.config.get('model',SDXL),
                              style=STYLE if sprite else None, low_memory=low_memory,
                              ip_adapter=bool(reference is not None and self.config.get('ip_adapter')),
                              controlnet=control_image is not None, lora=bool(self.config.get('lora')))
                path.with_suffix('.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
                if qc['passed']:
                    status('Технічні перевірки пройдено; потрібна ручна перевірка анатомії та стилю.')
                    return path
                last = path
                status('Кандидат відхилено: '+', '.join(qc['issues']))
            raise QualityRejected(f'Жоден кандидат не пройшов технічну перевірку. Останній: {last}')
