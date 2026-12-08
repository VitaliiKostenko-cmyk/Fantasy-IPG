"""Aligned transparent clothing layers and reversible HTML integration."""
import io, base64, re, json, os, tempfile, shutil
from pathlib import Path
from datetime import datetime
from PIL import Image, ImageChops, ImageOps
SIZE=(1024,1536)
ITEMS=('cape','boots','belt','gloves','earrings','hairband')
def load(path):
    with Image.open(path) as im:
        if im.width*im.height>16000000: raise ValueError('Зображення завелике')
        return ImageOps.exif_transpose(im).convert('RGBA')
def aligned(path):
    im=load(path)
    if im.size!=SIZE: raise ValueError('Потрібне полотно 1024 × 1536 без зміщення')
    return im
def cut(im,mask):
    if im.size!=mask.size: raise ValueError('Розміри маски не збігаються')
    out=im.copy(); out.putalpha(ImageChops.multiply(im.getchannel('A'),mask.convert('L'))); return out
def remove_background(path,out):
    from rembg import remove
    im=remove(load(path)); im.save(out); return Path(out)
def uri(im):
    b=io.BytesIO(); im.save(b,format='PNG'); return 'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()
def install_layers(game,base,paths):
    game=Path(game); body=aligned(base)
    if body.getchannel('A').getextrema()[0]==255: raise ValueError('База має бути прозорою')
    if not paths or not set(paths)<=set(ITEMS): raise ValueError('Невідомі або відсутні шари')
    images={k:aligned(v) for k,v in paths.items()}
    for im in images.values():
        if im.getchannel('A').getextrema()[0]==255 or not im.getchannel('A').getbbox(): raise ValueError('Шар має бути непорожнім і прозорим')
    old=game.read_text(encoding='utf-8'); new=re.sub(r'<g id="klyvra-layers"[^>]*>.*?</g>','',old,flags=re.S)
    new,n=re.subn(r'(<svg id="nairis"[^>]*>\s*<image href=")[^"]+("[^>]*>)',lambda m:m[1]+uri(body)+m[2],new)
    if n!=1: raise ValueError('Основний спрайт не знайдено')
    new=re.sub(r'(<g class="gear-zone"[^>]*>)<image\b[^>]*/>',r'\1',new)
    layer='<g id="klyvra-layers" pointer-events="none">'+''.join(f'<image id="layer-{k}" href="{uri(images[k])}" width="1024" height="1536"/>' for k in ITEMS if k in images)+'</g>'
    new,n=re.subn(r'(<svg id="nairis"[^>]*>\s*<image\b[^>]*/>)',lambda m:m[1]+layer,new)
    if n!=1: raise ValueError('Не вдалося вставити шари')
    new=re.sub(r'<script id="klyvra-layer-controls">.*?</script>','',new,flags=re.S)
    script='''<script id="klyvra-layer-controls">(()=>{const original=clothing;clothing=function(selected=null){original(selected);for(const item of goods.filter(x=>!selected||x.id===selected)){const layer=document.getElementById('layer-'+item.id);if(!layer)continue;const b=document.createElement('button');const update=()=>b.textContent=item.name+(layer.style.display==='none'?' — показати':' — приховати');update();b.onclick=()=>{layer.style.display=layer.style.display==='none'?'':'none';update()};document.getElementById('content').append(b)}}})();</script>'''
    if '</body>' not in new: raise ValueError('Невірний HTML')
    new=new.replace('</body>',script+'</body>',1)
    backup=game.parent/'.history'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')/game.name; backup.parent.mkdir(parents=True); shutil.copy2(game,backup)
    with tempfile.NamedTemporaryFile(dir=game.parent,delete=False) as f: tmp=Path(f.name); f.write(new.encode())
    try: os.replace(tmp,game)
    finally: tmp.unlink(missing_ok=True)
    return backup
