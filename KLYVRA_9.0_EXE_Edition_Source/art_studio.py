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

def render_art(engine, prompt, reference, kind, root, status=lambda _:None, stop=lambda:False, *, options=None, identity=None, strength=None):
    """Native generation + optional low-denoise detail pass + exact raster export."""
    from art_options import ArtOptions, QUALITY, plan_canvas, save_export, check_export_memory, canvas_image
    from local_engine import GenerationCancelled, open_image
    if kind not in ('image', 'equipment') or not prompt.strip():
        raise ValueError('Потрібен опис зображення або предмета.')
    spec=options or ArtOptions(quality="balanced")
    if spec.size:check_export_memory(spec.size)
    source_sha = digest(reference) if reference else None
    identity_sha = digest(identity) if identity else None
    request = prompt
    negative_detail=""
    # Animagine is tag-conditioned. Keep framing and the intended number
    # of figures ahead of free-form descriptors in BOTH CLIP token budgets.
    single=False
    if kind=='image' and reference is None and spec.model=='anime':
        import re
        full=bool(re.search(r"\b(?:full figure|full[- ]body|head to toe)\b",prompt,re.I))
        group=bool(re.search(r"\b(?:group|twins|crowd|character sheet|turnaround|lineup|multiple views|(?:two|three|four|multiple|several) (?:characters|women|men|people|figures|guards)|pair of)\b",prompt,re.I))
        single=full and not group and bool(re.search(r"\b(?:solo|single character|one character|one adult|adult woman|adult man|woman|man|elf|warrior|guard)\b",prompt,re.I))
        if single:
            body=re.sub(r"\b(?:portrait of|portrait|close-up|full figure|full[- ]body|head to toe|visible boots|generous margins|solo|single character)\b","",prompt,flags=re.I)
            body=", ".join(c.strip() for c in body.split(",") if c.strip())
            request="solo, one adult character, full body, centered composition, clean lineart, cel shading, detailed face, "+body
            negative_detail="multiple characters, 2girls, 3girls, duplicate character, character sheet, reference sheet, turnaround, lineup, collage, multiple views, panels, cropped feet, cropped head, close-up, malformed hands, extra fingers"
        else:
            request += ", clean line art, coherent cel shading, detailed expressive face"
    if kind == 'equipment':
        # Put the actual item first so a long template cannot consume CLIP's token budget.
        request = ('single isolated ' + prompt + ', original equipment item, full object, centered, '
                   'plain contrasting background, no person, crisp 2D cel shading, detailed material and edges')
    kwargs={'reference':reference,'sprite':False,'preserve_alpha':False,'stop':stop}
    if negative_detail:kwargs['negative_detail']=negative_detail
    if identity is not None:kwargs['identity']=identity
    if strength is not None:kwargs['strength']=strength
    if options is not None:
        steps,detail=QUALITY[spec.quality]
        kwargs.update(steps=steps,seed=spec.seed,guidance_scale=6.0 if spec.quality!='draft' else 5.5)
        if spec.size:
            native=plan_canvas(engine,spec,portrait=kind=='equipment')
            kwargs['size']=native
            if reference:
                kwargs['reference']=canvas_image(open_image(reference),native,alpha=(kind=='equipment'))
    first=engine.render(request,status,**kwargs)
    if reference and digest(reference)!=source_sha:raise ValueError('Референс змінився під час генерації.')
    if identity and digest(identity)!=identity_sha:raise ValueError('Референс зовнішності змінився під час генерації.')
    if stop():raise GenerationCancelled('Операцію зупинено.')
    first_gen=dict(engine.last_run or {})
    im=first
    composition={'status':'not_requested'}
    if single:
        from art_region import audit_single_figure
        composition=audit_single_figure(first)
    refinement={'status':'not_requested'}
    if options is not None and QUALITY[spec.quality][1] and composition.get('status')=='review_required':
        refinement={'status':'skipped_composition_review'}
    elif options is not None and QUALITY[spec.quality][1]:
        target=spec.size or first.size
        from dataclasses import replace
        # Generate more detail at the largest safe native canvas, not at the
        # arbitrarily large export dimensions. Keep first image if unavailable.
        native=plan_canvas(engine,replace(spec,size=target),portrait=kind=='equipment',detail_pass=True)
        src=canvas_image(first,native,alpha=(kind=='equipment'))
        status('Деталізація SDXL: другий прохід зі збереженням композиції…')
        try:
            polished=engine.render(request,status,reference=src,sprite=False,preserve_alpha=False,
                size=native,steps=30,strength=.30,seed=first_gen.get('seed',spec.seed),
                guidance_scale=5.5,negative_detail=negative_detail,stop=stop)
            if polished.size!=native:raise ValueError('Невідповідний розмір другого проходу.')
            im=polished;refinement={'status':'complete','generation':dict(engine.last_run or {})}
        except GenerationCancelled:raise
        except (RuntimeError,MemoryError,ValueError,OSError) as exc:
            if stop():raise GenerationCancelled('Операцію зупинено.') from exc
            refinement={'status':'fallback','error':str(exc)}
            release=getattr(engine,'release',None)
            if callable(release):release()
            status('Другий прохід не завершився; збережу перший результат.')
    if reference and digest(reference)!=source_sha:raise ValueError('Референс змінився під час генерації.')
    if identity and digest(identity)!=identity_sha:raise ValueError('Референс зовнішності змінився під час генерації.')
    if stop():raise GenerationCancelled('Операцію зупинено.')
    generation=refinement.get('generation',first_gen)
    if single and refinement['status']=='complete':composition=audit_single_figure(im)
    def build(folder):
        raw=folder/'image.png'
        im.convert('RGBA').save(raw)
        info={'kind':kind,'prompt':prompt,'reference_sha256':source_sha,'appearance_sha256':identity_sha,'requested_strength':strength,'generation':generation,
              'initial_generation':first_gen,'refinement':refinement,'composition_audit':composition,'raw_sha256':digest(raw),'art_review':'pending'}
        if refinement['status']=='complete':
            first.save(folder/'first_pass.png');info['first_pass_sha256']=digest(folder/'first_pass.png')
        chosen=im;alpha=False
        if kind=='equipment':
            from sprite_matte import matte_plain_background,looks_like_filled_panel
            try:
                status('Видаляю однотонне тло предмета…')
                rgba=im.convert('RGBA')
                if rgba.getchannel('A').getextrema()==(255,255):
                    rgba,audit=matte_plain_background(rgba)
                else:audit={'method':'existing_alpha'}
                mask=rgba.getchannel('A');box=mask.getbbox()
                if (not box or mask.getextrema()[0]!=0 or not mask.getextrema()[1]
                    or min(box[0],box[1],rgba.width-box[2],rgba.height-box[3])<2 or looks_like_filled_panel(mask)):
                    raise ValueError('Маска порожня, обрізана або схожа на фонову панель.')
                rgba.save(folder/'equipment.png')
                info.update(matte='candidate',matte_method=audit['method'],equipment_sha256=digest(folder/'equipment.png'))
                chosen=rgba;alpha=True
            except ValueError as exc:info.update(matte='needs_manual_repair',matte_error=str(exc))
        if options is not None:
            try:
                path,export=save_export(chosen,folder,spec,alpha=alpha)
                info['export']=dict(export,file=path.name,sha256=digest(path))
            except (ValueError,MemoryError,OSError) as exc:
                for candidate in folder.glob('export.*'):candidate.unlink(missing_ok=True)
                info['export_error']=str(exc)
        if stop():raise GenerationCancelled('Операцію зупинено.')
        (folder/'report.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    folder=_publish(root,build)
    return folder,json.loads((folder/'report.json').read_text(encoding='utf-8'))

def export_sprite(library, selector, options, root, stop=lambda:False):
    """Non-destructive export: the original reviewed PNG and audit stay intact."""
    from art_options import save_export,check_export_memory
    row,path,_=library.get(selector)
    library._verified(row,require_pass=True)
    if options.size:check_export_memory(options.size)
    def build(folder):
        if stop():raise RuntimeError('Операцію зупинено.')
        with Image.open(path) as im:
            output,meta=save_export(im,folder,options,alpha=True)
        if digest(path)!=row['sha256']:raise ValueError('Спрайт змінився під час експорту.')
        meta.update(file=output.name,sha256=digest(output),source_sha256=row['sha256'],
                    source_id=row['id'],source_status=row['status'])
        if stop():raise RuntimeError('Операцію зупинено.')
        (folder/'report.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    folder=_publish(root,build)
    return folder,json.loads((folder/'report.json').read_text(encoding='utf-8'))

def export_raster(source, options, root, stop=lambda:False, *, snapshot=False):
    """Reformat an existing illustration or owned attachment without diffusion."""
    from art_options import save_export,check_export_memory
    from PIL import ImageOps
    source=Path(source);source_hash=digest(source)
    def build(folder):
        if stop():raise RuntimeError('Операцію зупинено.')
        with Image.open(source) as im:
            check_export_memory(im.size)
            rgba=ImageOps.exif_transpose(im).convert('RGBA')
        alpha=rgba.getchannel('A').getextrema()[0]!=255
        if snapshot:rgba.save(folder/'source.png')
        output,meta=save_export(rgba,folder,options,alpha=alpha)
        if digest(source)!=source_hash:raise ValueError('Вихідне зображення змінилося.')
        if stop():raise RuntimeError('Операцію зупинено.')
        meta.update(file=output.name,sha256=digest(output),source_sha256=source_hash)
        (folder/'report.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    folder=_publish(root,build)
    return folder,json.loads((folder/'report.json').read_text(encoding='utf-8'))

def remove_art_background(source, root, status=lambda _:None, stop=lambda:False):
    """Attempt alpha segmentation without replacing the original or inventing a mask."""
    from sprite_matte import matte_plain_background,looks_like_filled_panel
    from local_engine import open_image
    source=Path(source);sha=digest(source)
    im=open_image(source)
    def valid(alpha):
        count=alpha.point(lambda x:255 if x>=128 else 0).histogram()[255]
        return alpha.getextrema()[0]==0 and count>0 and count<im.width*im.height*.98 and not looks_like_filled_panel(alpha)
    if stop():raise RuntimeError('Операцію зупинено.')
    alpha=im.getchannel('A')
    if valid(alpha):method='existing_alpha'
    else:
        try:
            candidate,audit=matte_plain_background(im)
            alpha=candidate.getchannel('A')
            if not valid(alpha):raise ValueError('Ненадійна маска.')
            method='border_connected_color'
        except ValueError:
            status('Відокремлюю об’єкт від складного фону локально…')
            try:
                from rembg import remove,new_session
                result=remove(im.convert('RGB'),session=new_session('isnet-general-use',providers=['CPUExecutionProvider'])).convert('RGBA')
                if result.size!=im.size or not valid(result.getchannel('A')):raise ValueError('Ненадійна маска.')
                alpha=result.getchannel('A');method='isnet-general-use'
            except Exception as exc:raise ValueError('Не вдалося надійно видалити фон. Оригінал збережено; спробуйте простіше тло або локальну маску.') from exc
    if stop():raise RuntimeError('Операцію зупинено.')
    im.putalpha(alpha)
    def build(folder):
        if digest(source)!=sha:raise ValueError('Вихідне зображення змінилося.')
        target=folder/'transparent.png';im.save(target)
        (folder/'report.json').write_text(json.dumps({'method':method,'source_sha256':sha,'candidate_sha256':digest(target),'art_review':'pending'},ensure_ascii=False),encoding='utf-8')
        if stop():raise RuntimeError('Операцію зупинено.')
    return _publish(root,build)/'transparent.png'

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


def render_local_art(engine, prompt, reference, root, status=lambda _:None, stop=lambda:False,
                     *, mask=None, region=None, seed=None, color=None, selection_audit=None):
    """Non-destructive regional edit with immutable outside pixels and alpha.
    A requested exact palette change is a raster operation, never called SDXL.
    All other local changes use the actual diffusion inpainting pipeline.
    """
    from PIL import ImageChops, ImageColor
    from local_engine import open_image, GenerationCancelled
    from studio_refine import selection_mask, context_crop, difference_mask
    from art_options import check_export_memory
    import colorsys
    source_hash=digest(reference)
    mask_hash=digest(mask) if mask is not None and not isinstance(mask,Image.Image) else None
    src=open_image(reference)
    check_export_memory(src.size)
    selected=selection_mask(src,mask,region)
    box=context_crop(selected)
    crop=src.crop(box); local=selected.crop(box)
    if stop():raise GenerationCancelled('Операцію зупинено.')
    if color is not None:
        # Preserve the source's tonal variation, edges and texture; no generative
        # hallucinations. Black lines remain black; target hue is explicit.
        if not isinstance(color,str) or len(color)!=7 or not color.startswith('#'):
            raise ValueError('Колір має бути у форматі #RRGGBB.')
        r,g,b=ImageColor.getrgb(color)
        h,s,v=colorsys.rgb_to_hsv(r/255,g/255,b/255)
        if s<.05: h=0
        recolored=Image.new('RGBA',crop.size)
        pixels=[]
        for R,G,B,A in crop.getdata():
            _,ss,vv=colorsys.rgb_to_hsv(R/255,G/255,B/255)
            # Source shading relative to target value; preserve very dark lines.
            rgb=colorsys.hsv_to_rgb(h,s*min(1,ss/.18),min(1,vv*v/.78))
            pixels.append((*[round(c*255) for c in rgb],A))
        recolored.putdata(pixels)
        result=Image.composite(recolored,crop,local)
        generation={'mode':'palette','color':color,'model':None}
    else:
        if not prompt.strip():raise ValueError('Опишіть зміну.')
        status('SDXL: редагую тільки виділену ділянку…')
        # 512px context, aspect-preserving grid, at least 256px on each side.
        scale=min(512/crop.width,512/crop.height)
        native=tuple(max(256,min(512,round(d*scale/64)*64)) for d in crop.size)
        result=open_image(engine.render(prompt,status,reference=crop,mask=local,
           size=native,seed=seed,strength=.68,steps=24,guidance_scale=6.0,
           sprite=False,preserve_alpha=True,stop=stop))
        generation=dict(engine.last_run or {})
        if result.size!=crop.size:raise ValueError('Модель повернула неправильний розмір ділянки.')
        # LocalEngine already blends the soft mask once.
        result=Image.composite(result,crop,local.point(lambda v:255 if v else 0))
    result.putalpha(crop.getchannel('A'))
    out=src.copy();out.paste(result,box[:2])
    changed=difference_mask(src,out)
    outside=ImageChops.multiply(changed,selected.point(lambda v:0 if v else 255))
    same_alpha=src.getchannel('A').tobytes()==out.getchannel('A').tobytes()
    count=changed.histogram()[255]
    if outside.getbbox() or not same_alpha:raise RuntimeError('Зміни поза маскою відхилено.')
    if not count:raise ValueError('Не вдалося змінити вибрану ділянку.')
    if digest(reference)!=source_hash or (mask_hash is not None and digest(mask)!=mask_hash):
        raise ValueError('Джерело або маска змінилися.')
    def build(folder):
        out.save(folder/'image.png');selected.save(folder/'mask.png')
        info={'kind':'local_edit','prompt':prompt,'source_sha256':source_hash,
              'mask_sha256':digest(folder/'mask.png'),'raw_sha256':digest(folder/'image.png'),
              'crop_box':list(box),'changed_pixels':count,
              'outside_mask_changed_pixels':0,'alpha_unchanged':same_alpha,
              'generation':generation,'selection':selection_audit,'art_review':'pending'}
        if stop():raise GenerationCancelled('Операцію зупинено.')
        (folder/'report.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    folder=_publish(root,build)
    return folder,json.loads((folder/'report.json').read_text(encoding='utf-8'))
