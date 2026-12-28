"""General art and transparent 2D animation exports, without game dependencies."""
import json
import math
from pathlib import Path
from uuid import uuid4
from PIL import Image
from studio_assets import digest

MAX_FRAMES = 12
MAX_PIXELS = 24_000_000

def _publish(root, build):
    import shutil
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    ident = uuid4().hex
    staging = root / ('.' + ident)
    staging.mkdir()
    try:
        build(staging)
        dest = root / ident
        staging.rename(dest)
        return dest
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

def render_art(engine, prompt, reference, kind, root, status=lambda _:None, stop=lambda:False):
    """Use the same SDXL engine, but don't require a human silhouette for a prop/scene."""
    if kind not in ('image', 'equipment') or not prompt.strip():
        raise ValueError('Потрібен опис зображення або предмета.')
    source_sha = digest(reference) if reference else None
    request = prompt
    if kind == 'equipment':
        request = ('single isolated original fantasy equipment item, centered, entire object visible, '
                   'plain solid contrasting background, no person, crisp 2D cel shading, ' + prompt)
    im = engine.render(request, status, reference=reference, sprite=False, preserve_alpha=False,
                       stop=stop)
    if reference and digest(reference) != source_sha:
        raise ValueError('Референс змінився під час генерації.')
    if stop(): raise RuntimeError('Операцію зупинено.')
    generation = dict(engine.last_run or {})
    def build(folder):
        raw = folder/'image.png'
        im.convert('RGBA').save(raw)
        info = {'kind':kind,'prompt':prompt,'reference_sha256':source_sha,
                'generation':generation,'raw_sha256':digest(raw),'art_review':'pending'}
        if kind == 'equipment':
            from sprite_matte import matte_plain_background, looks_like_filled_panel
            try:
                status('Видаляю однотонне тло предмета…')
                rgba=im.convert('RGBA')
                if rgba.getchannel('A').getextrema()==(255,255):
                    rgba, audit = matte_plain_background(rgba)
                else: audit={'method':'existing_alpha'}
                alpha=rgba.getchannel('A')
                box=alpha.getbbox()
                if (not box or alpha.getextrema()[0]!=0 or not alpha.getextrema()[1]
                    or min(box[0],box[1],rgba.width-box[2],rgba.height-box[3])<2
                    or looks_like_filled_panel(alpha)):
                    raise ValueError('Маска порожня, обрізана або схожа на фонову панель.')
                rgba.save(folder/'equipment.png')
                info.update(matte='candidate', matte_method=audit['method'], equipment_sha256=digest(folder/'equipment.png'))
            except ValueError as exc:
                info.update(matte='needs_manual_repair',matte_error=str(exc))
        if stop(): raise RuntimeError('Операцію зупинено.')
        (folder/'report.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    folder=_publish(root,build)
    return folder, json.loads((folder/'report.json').read_text(encoding='utf-8'))

def approved_frame(library, selector):
    row,path,_=library.get(selector)
    if row['status']!='approved': raise ValueError('Спочатку затвердьте спрайт '+row['id'][:12]+'.')
    library._verified(row,require_pass=True)
    return path, row['sha256'], row.get('conditioning',{}).get('character_profile')

def _frame(path, expected_sha=None):
    h=digest(path)
    if expected_sha and h!=expected_sha: raise ValueError('Кадр змінено після затвердження.')
    with Image.open(path) as im:
        if im.format!='PNG' or getattr(im,'n_frames',1)!=1:
            raise ValueError('Кожен кадр має бути окремим статичним PNG.')
        if im.width*im.height>4_000_000: raise ValueError('Кадр завеликий.')
        rgba=im.convert('RGBA')
    alpha=rgba.getchannel('A')
    if alpha.getextrema()[0]!=0 or not alpha.getbbox(): raise ValueError('Кадр має містити видимий об’єкт і прозоре тло.')
    if digest(path)!=h:raise ValueError('Кадр змінився під час читання.')
    return rgba,h

def export_animation(paths, fps, root, *, expected_hashes=None, idle=False, stop=lambda:False):
    """Assemble ordered frames on their original common canvas. No generative interpolation."""
    paths=list(paths)
    if type(fps) is not int or not 1<=fps<=24: raise ValueError('FPS має бути цілим числом від 1 до 24.')
    if (idle and len(paths)!=1) or (not idle and not 2<=len(paths)<=MAX_FRAMES):
        raise ValueError('Для спокою потрібен один PNG; для циклу — 2–12 PNG.')
    if expected_hashes is not None and len(expected_hashes)!=len(paths):raise ValueError('Невідповідність контрольних сум.')
    frames=[]; hashes=[]
    for n,path in enumerate(paths):
        if stop():raise RuntimeError('Операцію зупинено.')
        frame,h=_frame(path,expected_hashes[n] if expected_hashes else None)
        if frames and frame.size!=frames[0].size:raise ValueError('Усі кадри повинні мати однакове полотно та узгоджену опорну точку.')
        frames.append(frame);hashes.append(h)
        if len(frames)*frame.width*frame.height>MAX_PIXELS:raise ValueError('Послідовність завелика.')
    if idle:
        src=frames[0]
        offsets=[0,-1,-3,-4,-5,-4,-3,-1]
        frames=[]
        for y in offsets:
            im=Image.new('RGBA',(src.width,src.height+10))
            im.paste(src,(0,5+y))
            frames.append(im)
        hashes=hashes*len(frames)
    w,h=frames[0].size
    count=len(frames);cols=min(4,count);rows=math.ceil(count/cols)
    if cols*w*rows*h>MAX_PIXELS:raise ValueError('Атлас завеликий; зменште розмір або число кадрів.')
    duration=round(1000/fps)
    def build(folder):
        sheet=Image.new('RGBA',(w*cols,h*rows))
        entries=[]
        for i,frame in enumerate(frames):
            if stop():raise RuntimeError('Операцію зупинено.')
            x,y=(i%cols)*w,(i//cols)*h
            sheet.paste(frame,(x,y))
            entries.append({'index':i,'rect':[x,y,w,h],'duration_ms':duration,'source_sha256':hashes[i]})
        sheet.save(folder/'spritesheet.png')
        frames[0].save(folder/'animation.png',save_all=True,append_images=frames[1:],
                       duration=[duration]*count,loop=0,disposal=0,blend=0)
        # Pillow may coalesce identical consecutive frames. Verify total timing and pixels.
        with Image.open(folder/'animation.png') as apng:
            elapsed=0; expected=0; end=duration
            for j in range(apng.n_frames):
                apng.seek(j); frame=apng.convert('RGBA'); d=apng.info.get('duration',0)
                while expected<count and end<=elapsed+d+.5:
                    if frame.tobytes()!=frames[expected].tobytes():raise RuntimeError('APNG не відтворює вихідний кадр.')
                    expected+=1;end+=duration
                elapsed+=d
            if expected!=count or abs(elapsed-count*duration)>.5:raise RuntimeError('Невідповідність тривалості APNG.')
        manifest={'mode':'idle_translation' if idle else 'ordered_frames','frame_size':[w,h],
                  'fps_requested':fps,'duration_ms':duration,'loop':True,'frame_count':count,
                  'anchor':'preserve_input_canvas','frames':entries,
                  'spritesheet_sha256':digest(folder/'spritesheet.png'),'animation_sha256':digest(folder/'animation.png')}
        (folder/'animation.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        if stop():raise RuntimeError('Операцію зупинено.')
    return _publish(root,build)
