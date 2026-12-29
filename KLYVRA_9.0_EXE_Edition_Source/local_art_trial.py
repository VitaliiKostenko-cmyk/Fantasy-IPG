"""Automatic region + real pretrained SDXL masked edit of immutable prior art."""
import argparse, json, shutil
from pathlib import Path
from PIL import Image
from art_studio import render_local_art
from art_region import propose_mask
from studio_assets import digest

EXPECTED='ff8edad3db25d858e5dc15d8e7002bb814072cc747eee6cd605094d68d6c861b'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--palette-only',action='store_true')
    parser.add_argument('--clipseg-model',type=Path)
    parser.add_argument('--face-trial',action='store_true')
    args=parser.parse_args();root=args.output.resolve();root.mkdir(parents=True,exist_ok=True)
    original=args.prior/'01_original.png'
    if digest(original)!=EXPECTED:raise ValueError('Unexpected previous SDXL output hash')
    shutil.copy2(original,root/'01_original.png')
    shutil.copy2(args.prior/'02_context_edit.png',root/'02_previous_global.png')
    with Image.open(original) as src:
        selected,audit=propose_mask(src,'cape',args.clipseg_model)
        selected.save(root/'selection.png')
    (root/'selection.json').write_text(json.dumps(audit,indent=2))
    folder,info=render_local_art(None,'forest green short cape',original,root/'palette',
                    mask=root/'selection.png',color='#386746',selection_audit=audit)
    shutil.copy2(folder/'image.png',root/'03_palette.png')
    (root/'03_palette.json').write_text(json.dumps(info,indent=2))
    print(json.dumps(info),flush=True)
    assert info['outside_mask_changed_pixels']==0 and info['alpha_unchanged']
    if args.palette_only:return
    from cpu_preflight import probe
    from local_engine import EngineConfig, LocalEngine
    preflight=probe();(root/'preflight.json').write_text(json.dumps(preflight,indent=2))
    print(json.dumps(preflight),flush=True)
    if preflight.get('error'):raise RuntimeError(preflight['error'])
    engine=LocalEngine(EngineConfig(family='sdxl',model='cagliostrolab/animagine-xl-3.1',
                 cpu_dtype=preflight['selected_dtype'],scheduler='euler_ancestral'))
    try:
        folder,info=render_local_art(engine,'forest green short medieval fabric cape, detailed woven cloth, crisp ink lines, soft folds, two-tone cel shading, clean hand-drawn anime illustration',
                       original,root/'inpaint',lambda s:print(s,flush=True),mask=root/'selection.png',seed=757,guide_color='#386746',selection_audit=audit)
        assert info['generation']['mode']=='mask' and info['generation']['denoising_trace']
        assert info['outside_mask_changed_pixels']==0 and info['alpha_unchanged']
        if info.get('selected_mode')=='sdxl':
            shutil.copy2(folder/'image.png',root/'04_sdxl_inpaint.png')
        else:
            shutil.copy2(folder/'rejected_sdxl.png',root/'04_rejected_sdxl.png')
            shutil.copy2(folder/'image.png',root/'05_palette_fallback.png')
        (root/'04_sdxl_inpaint.json').write_text(json.dumps(info,indent=2))
        print(json.dumps(info),flush=True)
        if args.face_trial:
            with Image.open(original) as src:
                face,face_audit=propose_mask(src,'face',args.clipseg_model)
                face.save(root/'06_face_mask.png')
            folder,report=render_local_art(engine,'refine the same adult medieval traveler face, detailed brown eyes, neat iris highlights, clear nose and mouth, clean 2D cel shading',
                         original,root/'face_inpaint',lambda s:print(s,flush=True),mask=root/'06_face_mask.png',seed=757,selection_audit=face_audit)
            assert report['generation']['mode']=='mask' and report['generation']['denoising_trace']
            assert report['generation']['timing']['pipeline_reused']
            assert report['outside_mask_changed_pixels']==0 and report['alpha_unchanged']
            if report['selected_mode']=='sdxl':
                shutil.copy2(folder/'image.png',root/'07_face_sdxl.png')
            else:
                shutil.copy2(folder/'rejected_sdxl.png',root/'07_face_rejected.png')
                shutil.copy2(folder/'image.png',root/'08_face_original_retained.png')
            (root/'07_face_sdxl.json').write_text(json.dumps(report,indent=2))
            print(json.dumps(report),flush=True)
    finally:engine.release()
if __name__=='__main__':main()
