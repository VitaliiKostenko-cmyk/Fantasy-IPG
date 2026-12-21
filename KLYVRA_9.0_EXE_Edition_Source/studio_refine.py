"""Candidate-only, pixel-bounded sprite correction in the dialog."""
import json
from pathlib import Path
from uuid import uuid4
from PIL import Image, ImageChops, ImageDraw
from local_engine import open_image, GenerationCancelled
from studio_assets import digest, atomic_json
from studio_sprite_qc import inspect_sprite
from sprite_matte import looks_like_filled_panel
from character_art import STYLE_CORE

def selection_mask(source, mask=None, region=None):
    if (mask is None)==(region is None):
        raise ValueError('Укажіть одну маску або одну область.')
    if region is not None:
        if len(region)!=4 or any(type(v) is not int for v in region):
            raise ValueError('Чотири цілі координати потрібні.')
        x,y,X,Y=region
        if not (0<=x<X<=source.width and 0<=y<Y<=source.height):
            raise ValueError('Область виходить за межі спрайта.')
        mask=Image.new('L',source.size)
        ImageDraw.Draw(mask).rectangle((x,y,X-1,Y-1),fill=255)
    else:
        mask=open_image(mask,'L')
        if mask.size!=source.size:
            raise ValueError('Маска повинна мати точний розмір спрайта.')
    # Keep alpha and the edge of the current silhouette unchanged.
    mask=ImageChops.multiply(mask,source.getchannel('A').point(lambda v:255 if v==255 else 0))
    if not mask.getbbox():
        raise ValueError('Маска не містить непрозорих пікселів для редагування.')
    return mask

def context_crop(mask):
    x,y,X,Y=mask.getbbox()
    pad=max(12,round(max(X-x,Y-y)*.3))
    return (max(0,x-pad),max(0,y-pad),min(mask.width,X+pad),min(mask.height,Y+pad))

def difference_mask(a,b):
    channels=ImageChops.difference(a,b).split()
    diff=channels[0]
    for c in channels[1:]:diff=ImageChops.lighter(diff,c)
    return diff.point(lambda v:255 if v else 0)

def refine_candidate(library,engine,selector,prompt,*,english=None,mask=None,region=None,status=lambda _:None,stop=lambda:False):
    if not prompt.strip() or len(prompt)>2000:raise ValueError('Опишіть зміни (до 2000 символів).')
    parent,path,_=library.get(selector)
    src=open_image(path)
    selected=selection_mask(src,mask,region)
    box=context_crop(selected)
    crop=src.crop(box); local_mask=selected.crop(box)
    if stop():raise GenerationCancelled('Редагування зупинено.')
    status('Редагую лише вибрану область через SDXL inpainting…')
    rendered=engine.render((english or prompt)+', preserve original '+STYLE_CORE,status,reference=crop,mask=local_mask,
                           identity=crop,strength=.55,steps=28,sprite=False,preserve_alpha=True,stop=stop)
    result=open_image(rendered)
    if result.size!=crop.size:raise ValueError('Модель повернула неправильний розмір області.')
    result.putalpha(crop.getchannel('A'))
    # Defense in depth: the engine is already masked; enforce zero-mask pixels
    # again here without applying a soft mask twice.
    support=local_mask.point(lambda v:255 if v else 0)
    result=Image.composite(result,crop,support)
    out=src.copy();out.paste(result,box[:2])
    changed=difference_mask(src,out)
    outside=ImageChops.multiply(changed,selected.point(lambda v:0 if v else 255))
    alpha_same=src.getchannel('A').tobytes()==out.getchannel('A').tobytes()
    if outside.getbbox() or not alpha_same:raise RuntimeError('Зміни за межами маски; результат відхилено.')
    if stop():raise GenerationCancelled('Редагування зупинено.')
    if digest(path)!=parent['sha256']:raise ValueError('Вихідний спрайт змінився під час редагування.')
    report=inspect_sprite(out)
    if looks_like_filled_panel(out.getchannel('A')):report['issues'].append('possible_framed_scene')
    count=changed.histogram()[255]
    if not count:report['issues'].append('no_local_change')
    report['passed']=not report['issues']
    target=library.output/(uuid4().hex+'.png')
    snapshot=target.with_suffix('.mask.png')
    audit=target.with_suffix('.json')
    try:
        with target.open('xb') as f:out.save(f,format='PNG')
        with snapshot.open('xb') as f:selected.save(f,format='PNG')
        report.update(candidate_sha256=digest(target),source_sha256=parent['sha256'],
                      mask_sha256=digest(snapshot),generation=engine.last_run,refinement={
                          'crop_box':list(box),'changed_pixels':count,'outside_mask_changed_pixels':0,
                          'alpha_unchanged':True,'approved_for_training':False})
        atomic_json(audit,report)
        row=library.record(target,prompt,parent=parent['id'],conditioning={
            'mode':'masked_refine','mask_file':snapshot.name,'mask_sha256':report['mask_sha256']})
        return row,target,report
    except Exception:
        for p in (target,snapshot,audit):p.unlink(missing_ok=True)
        raise

def retry_mask(library,row):
    options=row.get('conditioning',{})
    name=options.get('mask_file','')
    path=(library.output/name).resolve()
    if path.parent!=library.output or not path.is_file() or digest(path)!=options.get('mask_sha256'):
        raise ValueError('Збережена маска відсутня або змінена.')
    return path
