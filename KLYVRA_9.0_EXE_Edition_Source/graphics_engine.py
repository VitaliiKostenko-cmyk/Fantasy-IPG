"""Reference editing and explicit, reversible sprite replacement."""
import base64, io, re, os, tempfile, shutil
from pathlib import Path
from datetime import datetime
from PIL import Image, ImageOps

class GraphicsEngine:
    def __init__(self, root):
        self.root=Path(root).resolve()
        self.game=self.root/'Fantasy_IPG_2_Alpha_004.html'
    def edit(self, engine, reference, prompt, status=lambda s:None, strength=.35, *, stop=lambda:False):
        # Masked edits are intermediate RGB assets, not finished transparent sprites.
        from PIL import Image
        with Image.open(reference) as im:
            orientation = 'portrait' if im.height > im.width else 'landscape' if im.width > im.height else ''
        return engine.generate(prompt+' '+orientation,status,sprite=False,reference=reference,
                               strength=strength,stop=stop,candidates=1)
    def install(self, path):
        # Only the main sprite; never silently reuse obsolete accessory overlays.
        with Image.open(path) as im:
            im=ImageOps.exif_transpose(im).convert('RGBA')
            if im.width*im.height>16000000: raise ValueError('Зображення завелике')
            if not im.getchannel('A').getbbox(): raise ValueError('Спрайт порожній')
            if im.getchannel('A').getextrema()[0]==255: raise ValueError('Потрібен PNG із прозорим фоном. Підготуйте його перед інтеграцією.')
            im=ImageOps.pad(im,(1024,1536),color=(0,0,0,0)); buf=io.BytesIO(); im.save(buf,format='PNG')
        uri='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode('ascii')
        old=self.game.read_text(encoding='utf-8')
        pattern=r'(<svg id="nairis"[^>]*>\s*<image href=")[^"]+("[^>]*>)'
        new,n=re.subn(pattern,lambda m:m[1]+uri+m[2],old)
        if n!=1: raise ValueError('Не знайдено єдиний основний спрайт')
        # Disable outdated visual overlays but preserve existing item menu controls.
        new=re.sub(r'<g id="klyvra-layers"[^>]*>.*?</g>','',new,flags=re.S)
        new=re.sub(r'<script id="klyvra-layer-controls">.*?</script>','',new,flags=re.S)
        new=re.sub(r'(<g class="gear-zone"[^>]*>)<image\b[^>]*/>',r'\1',new)
        backup=self.root/'.history'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')/self.game.name
        backup.parent.mkdir(parents=True); shutil.copy2(self.game,backup)
        with tempfile.NamedTemporaryFile(dir=self.root,delete=False) as f:
            tmp=Path(f.name); f.write(new.encode('utf-8'))
        try: os.replace(tmp,self.game)
        finally: tmp.unlink(missing_ok=True)
        return backup
