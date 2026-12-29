"""Real same-weight SDXL face A/B and original guard armor refinement."""
import argparse,json,shutil
from pathlib import Path
from PIL import Image,ImageDraw
from studio_assets import digest
from art_region import face_mask
from art_studio import render_local_art

OLD='ff8edad3db25d858e5dc15d8e7002bb814072cc747eee6cd605094d68d6c861b'
GUARD='d5a247d8853b4135d5bbec3f7217d15f06f78c48a60128c5d7563c9bc5397072'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--guard',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--masks-only',action='store_true')
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    assert digest(a.source)==OLD and digest(a.guard)==GUARD
    shutil.copy2(a.source,out/'01_face_source.png')
    shutil.copy2(a.guard,out/'02_armor_source.png')
    face,audit=face_mask(Image.open(a.source));face.save(out/'03_face_mask.png')
    # Immutable benchmark: both eye centers must be editable; hair stays protected.
    assert face.getpixel((315,99))==255 and face.getpixel((355,99))==255
    assert face.getpixel((310,45))==0
    # Verified guard artifact only: hand-selected interior of breastplate
    # and two forearm plates. No automatic semantic claim, no body changes.
    armor=Image.new('L',Image.open(a.guard).size);d=ImageDraw.Draw(armor)
    d.polygon([(291,245),(320,239),(344,244),(374,247),(393,256),(400,275),(396,290),(385,301),(363,305),(349,299),(331,276),(310,299),(291,299),(282,289),(284,264)],fill=255)
    d.polygon([(235,365),(249,365),(257,379),(254,404),(242,442),(223,441),(224,416)],fill=255)
    d.polygon([(410,365),(426,360),(436,372),(432,402),(425,442),(405,442),(405,414)],fill=255)
    armor.save(out/'04_armor_mask.png')
    if a.masks_only:return
    from cpu_preflight import probe
    from local_engine import EngineConfig,LocalEngine
    pf=probe();(out/'preflight.json').write_text(json.dumps(pf,indent=2))
    print(json.dumps(pf),flush=True)
    if pf.get('error'):raise RuntimeError(pf['error'])
    engine=LocalEngine(EngineConfig(family='sdxl',model='cagliostrolab/animagine-xl-3.1',cpu_dtype=pf['selected_dtype'],scheduler='euler_ancestral'))
    cases=[
        ('face',a.source,face,audit,'refine the same adult medieval traveler face, detailed brown eyes, neat iris highlights, clear nose and mouth, clean 2D cel shading'),
        ('armor',a.guard,armor,{'target':'armor','method':'manual_verified_guard_plate_v1','review_required':True},'refine the original blue-white steel breastplate and forearm armor, detailed fine engraved seams, matte steel shading, crisp 2D cel shading, same armor geometry')
    ]
    try:
        reports={}
        for name,ref,mask,selection,prompt in cases:
            folder,report=render_local_art(engine,prompt,ref,out/name,lambda s:print(s,flush=True),mask=mask,seed=757,selection_audit=selection)
            assert report['generation']['mode']=='mask' and report['generation']['denoising_trace']
            assert report['outside_mask_changed_pixels']==0 and report['alpha_unchanged']
            if name=='armor':assert report['generation']['timing']['pipeline_reused']
            candidate=folder/('image.png' if report['selected_mode']=='sdxl' else 'rejected_sdxl.png')
            shutil.copy2(candidate,out/(name+'_sdxl_candidate.png'))
            shutil.copy2(folder/'image.png',out/(name+'_selected.png'))
            (out/(name+'_report.json')).write_text(json.dumps(report,indent=2))
            reports[name]=report;print(json.dumps(report),flush=True)
        (out/'summary.json').write_text(json.dumps({'cases':reports,'art_review':'pending'},indent=2))
    finally:engine.release()
if __name__=='__main__':main()
