"""Explicit CUDA A/B comparison of an audited LoRA, never an auto-approval."""
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from PIL import Image, ImageDraw
from local_engine import GenerationCancelled, MODELS
from studio_assets import atomic_json, digest, stamp
from studio_train import STYLE_TRIGGER, checked_weights

PROMPT = ("original adult fantasy courier with blue embroidered coat, bronze belt, "
          "dark trousers and boots, full-body standing, hand-drawn cel-shaded RPG sprite")
SEED = 4242
SIZE = (512, 768)
STEPS = 24


def compare_lora(engine, training_root, selector, output, status=lambda _:None, stop=lambda:False):
    """Compare base and candidate under the same prompt, seed, dimensions and sampler."""
    weights,source_report=checked_weights(training_root,selector)
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    folder=root/('lora-compare-'+uuid4().hex);folder.mkdir()
    original=engine.config
    report={'kind':'sdxl_lora_ab','created':stamp(),'status':'running','art_approved':False,
            'weights_sha256':source_report['sha256'],'seed':SEED,'size':list(SIZE),'steps':STEPS,
            'prompt':STYLE_TRIGGER+', '+PROMPT,'variants':{},'note':'Technical QC does not establish artistic improvement.'}
    start=perf_counter();atomic_json(folder/'report.json',report)
    sheet=None
    try:
        if stop():raise GenerationCancelled('Порівняння зупинено.')
        if original.family!='sdxl' or original.model not in ('',MODELS['sdxl']):
            raise ValueError('Для порівняння потрібен базовий SDXL, на якому навчено LoRA.')
        engine.release()
        if engine.diagnostics().get('device')!='cuda':
            raise RuntimeError('Для A/B потрібна CUDA GPU; CPU не використовується.')
        for label,lora in [('base',''),('candidate',str(weights))]:
            if stop():raise GenerationCancelled('Порівняння зупинено.')
            if digest(weights)!=source_report['sha256']:raise ValueError('Ваги змінено.')
            engine.release()
            engine.config=replace(original,lora=lora,lora_scale=.8,cpu_fallback=False)
            status('LoRA A/B: '+('SDXL без LoRA' if label=='base' else 'SDXL із кандидатними вагами'))
            raw=engine.render(report['prompt'],status,seed=SEED,size=SIZE,steps=STEPS,guidance_scale=6.5,
                              single_character=True,stop=stop)
            actual=engine.last_run
            if not actual or actual.get('device') not in ('cuda','offload','sequential') or tuple(actual.get('size',()))!=SIZE:
                raise RuntimeError('Немає підтвердження CUDA і заданого розміру.')
            engine.release()
            if stop():raise GenerationCancelled('Порівняння зупинено.')
            raw_path=folder/(label+'.raw.png');raw.save(raw_path)
            image,method,qc,errors=engine.matte_candidate(raw)
            png=folder/(label+'.png');image.save(png)
            report['variants'][label]={'raw':raw_path.name,'raw_sha256':digest(raw_path),
                'image':png.name,'sha256':digest(png),'qc':qc,'matte_method':method,'matte_errors':errors,'actual':actual}
            atomic_json(folder/'report.json',report)
        if stop():raise GenerationCancelled('Порівняння зупинено.')
        if digest(weights)!=source_report['sha256']:raise ValueError('Ваги змінено.')
        # Same conditioning and scheduler are essential for meaningful comparison.
        a,b=(report['variants'][x]['actual'] for x in ('base','candidate'))
        comparable=all(a.get(k)==b.get(k) for k in ('seed','size','steps','scheduler','conditioning','model','dtype','device'))
        canvas=Image.new('RGB',(2*SIZE[0]+36,SIZE[1]+40),'#e4e4e4')
        draw=ImageDraw.Draw(canvas)
        for i,(label,caption) in enumerate([('base','BASE SDXL'),('candidate','SDXL + LoRA')]):
            x=12+i*(SIZE[0]+12)
            with Image.open(folder/(label+'.png')) as im:
                im=im.convert('RGBA');canvas.paste(im,(x,28),im)
            draw.text((x,8),caption,fill='black')
        sheet=folder/'comparison.png';canvas.save(sheet)
        report.update(status='complete',comparable=comparable,sheet=sheet.name,sheet_sha256=digest(sheet),
                      both_technical_pass=all(v['qc']['passed'] for v in report['variants'].values()))
    except Exception as exc:
        report.update(status='cancelled' if isinstance(exc,GenerationCancelled) else 'failed',error=str(exc))
    finally:
        engine.release();engine.config=original
        report['elapsed_seconds']=round(perf_counter()-start,3)
        atomic_json(folder/'report.json',report)
    return folder,report,sheet
