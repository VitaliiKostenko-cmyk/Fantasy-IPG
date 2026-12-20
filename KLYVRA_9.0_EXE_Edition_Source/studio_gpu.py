"""Explicit real-model GPU smoke test, not an artistic quality benchmark."""
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from uuid import uuid4
from studio_assets import atomic_json,digest,stamp
from local_engine import GenerationCancelled

def gpu_smoke(engine,root,status=lambda _:None,stop=lambda:False,*,identity=None,control=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    key=uuid4().hex
    report_path=root/(key+'.json')
    original=engine.config
    report={'kind':'pretrained_sdxl_gpu_smoke','at':stamp(),'passed':False,'art_approved':False,'training_approved':False}
    start=perf_counter()
    try:
        if stop():raise GenerationCancelled('Тест зупинено.')
        if original.family!='sdxl':raise ValueError('Для цього тесту потрібен SDXL.')
        engine.release()
        diagnostic=engine.diagnostics();report['diagnostics']=diagnostic
        if diagnostic.get('device')!='cuda':
            raise RuntimeError('CUDA GPU не доступний; тест не підміняється CPU.')
        engine.config=replace(original,cpu_fallback=False)
        status('Тест справжнього SDXL на CUDA; перший запуск може завантажувати моделі.')
        image=engine.render('original adult fantasy courier in opaque embroidered coat, standing, clean plain background',
                            status,seed=42,size=(512,768),steps=4,single_character=True,
                            identity=identity,control=control,stop=stop)
        if stop():raise GenerationCancelled('Тест зупинено.')
        actual=engine.last_run
        if not actual or actual.get('device') not in ('cuda','offload','sequential'):raise RuntimeError('Немає підтвердження виконання CUDA.')
        png=root/(key+'.png');image.save(png,format='PNG')
        report.update(passed=True,image=png.name,sha256=digest(png),actual=actual)
    except Exception as exc:
        report['error']=str(exc)
    finally:
        engine.release();engine.config=original
        report['elapsed_seconds']=round(perf_counter()-start,3)
        atomic_json(report_path,report)
    return report_path,report
