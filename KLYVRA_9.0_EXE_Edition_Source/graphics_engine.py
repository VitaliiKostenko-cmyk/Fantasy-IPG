"""Reference editing and explicit, reversible sprite replacement."""
import base64, io, re, os, tempfile, shutil
from pathlib import Path
from datetime import datetime
from PIL import Image, ImageOps

class GraphicsEngine:
    def __init__(self, root):
        self.root=Path(root).resolve()
        self.game=self.root/'Fantasy_IPG_2_Alpha_004.html'
    def edit(self, engine, reference, prompt, status=lambda s:None, strength=.35):
        if not 0.1 <= strength <= .85: raise ValueError('Некоректна сила редагування')
        from local_engine import generation_settings
        with engine.lock:
            pipe = engine.get_pipeline(status, edit=True)
            with Image.open(reference) as im:
                im = ImageOps.exif_transpose(im).convert('RGBA')
                orientation = 'portrait' if im.height > im.width else 'landscape' if im.width > im.height else ''
                settings = generation_settings(engine.available_vram(), orientation)
                bg = Image.new('RGBA', im.size, 'white')
                bg.alpha_composite(im)
                im = ImageOps.pad(bg.convert('RGB'), (settings['width'], settings['height']), color='white')
            def progress(pipe, step, timestep, kwargs):
                status(f'Редагування: крок {step+1}')
                return kwargs
            result = pipe(prompt=prompt, image=im, strength=strength, num_inference_steps=settings['num_inference_steps'], guidance_scale=settings['guidance_scale'], callback_on_step_end=progress, negative_prompt='distorted anatomy, duplicate limbs, blurry').images[0]
        from uuid import uuid4
        folder=self.root/'candidates'; folder.mkdir(exist_ok=True)
        p=folder/(uuid4().hex+'.png'); result.save(p); return p
    def install(self, path):
        # Only the main sprite; never silently reuse obsolete accessory overlays.
        with Image.open(path) as im:
            im=ImageOps.exif_transpose(im).convert('RGBA')
            if im.width*im.height>16000000: raise ValueError('Зображення завелике')
            if im.getchannel('A').getextrema()[0]==255: raise ValueError('Потрібен PNG із прозорим фоном. Підготуйте його перед інтеграцією.')
            im=ImageOps.pad(im,(1024,1536),color=(0,0,0,0)); buf=io.BytesIO(); im.save(buf,format='PNG')
        uri='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode('ascii')
        old=self.game.read_text(encoding='utf-8')
        pattern=r'(<svg id="nairis"[^>]*>\s*<image href=")[^"]+("[^>]*>)'
        new,n=re.subn(pattern,lambda m:m[1]+uri+m[2],old)
        if n!=1: raise ValueError('Не знайдено єдиний основний спрайт')
        # Disable outdated visual overlays but preserve existing item menu controls.
        new=re.sub(r'(<g class="gear-zone"[^>]*>)<image\b[^>]*/>',r'\1',new)
        backup=self.root/'.history'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')/self.game.name
        backup.parent.mkdir(parents=True); shutil.copy2(self.game,backup)
        with tempfile.NamedTemporaryFile(dir=self.root,delete=False) as f:
            tmp=Path(f.name); f.write(new.encode('utf-8'))
        try: os.replace(tmp,self.game)
        finally: tmp.unlink(missing_ok=True)
        return backup
