"""SDXL v9 reference-led face correction with immutable approved source."""
import argparse,json,shutil
from pathlib import Path
from PIL import Image
from costume_detail_lab import source,ROOT,CONTROL_HASH
from studio_assets import digest
from art_region import face_mask
from art_studio import render_local_art,remove_art_background

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--masks-only',action='store_true')
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    ref=ROOT/'reference_assets/approved.png'
    im=source();mask,audit=face_mask(im)
    mask.save(out/'face_mask.png')
    assert mask.getpixel((536,276))>100 and mask.getpixel((589,283))>200
    assert not mask.getpixel((553,220)) and not mask.getpixel((560,354))
    (out/'face_selection.json').write_text(json.dumps(audit,indent=2))
    cleaned=remove_art_background(ref,out/'matte')
    shutil.copy2(cleaned,out/'alpha_cleaned.png')
    shutil.copy2(cleaned.parent/'report.json',out/'alpha_report.json')
    assert digest(ref)==CONTROL_HASH
    if a.masks_only:return
    from cpu_preflight import probe
    from local_engine import EngineConfig,LocalEngine
    pf=probe();(out/'preflight.json').write_text(json.dumps(pf,indent=2))
    print(json.dumps(pf),flush=True)
    if pf.get('error'):raise RuntimeError(pf['error'])
    engine=LocalEngine(EngineConfig(family='sdxl',model='cagliostrolab/animagine-xl-3.1',cpu_dtype=pf['selected_dtype'],scheduler='euler_ancestral'))
    try:
        prompt='Refine the original adult dark elf woman face, preserve warm brown skin, crimson eyes, facial proportions, thin clean ink lines, two-tone cel shading, crisp iris highlights, natural expression'
        folder,report=render_local_art(engine,prompt,ref,out/'face',lambda s:print(s,flush=True),mask=mask,seed=757,selection_audit=audit)
        assert report['generation']['mode']=='mask' and report['generation']['denoising_trace']
        assert report['outside_mask_changed_pixels']==0 and report['alpha_unchanged']
        assert digest(ref)==CONTROL_HASH
        candidate=folder/('image.png' if report['selected_mode']=='sdxl' else 'rejected_sdxl.png')
        shutil.copy2(candidate,out/'face_sdxl_candidate.png')
        shutil.copy2(folder/'image.png',out/'face_selected.png')
        (out/'summary.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(report),flush=True)
    finally:engine.release()
if __name__=='__main__':main()
