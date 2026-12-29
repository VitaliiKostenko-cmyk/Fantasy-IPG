"""Real prior-output contextual edit: exact palette and optional SDXL inpainting.
The polygon is a manually selected panel of the immutable original run, not
a claim of automatic semantic segmentation. No reference asset is trained.
"""
import argparse, json, shutil
from pathlib import Path
from PIL import Image,ImageDraw
from art_studio import render_local_art
from studio_assets import digest

EXPECTED='ff8edad3db25d858e5dc15d8e7002bb814072cc747eee6cd605094d68d6c861b'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--palette-only',action='store_true')
    args=parser.parse_args();root=args.output.resolve();root.mkdir(parents=True,exist_ok=True)
    original=args.prior/'01_original.png'
    if digest(original)!=EXPECTED:raise ValueError('Unexpected previous SDXL output hash')
    shutil.copy2(original,root/'01_original.png')
    shutil.copy2(args.prior/'02_context_edit.png',root/'02_previous_global.png')
    with Image.open(original) as src:
        assert src.size==(640,960)
        # Follow both sides of the short cape, including the collar, excluding
        # the copper braids and the long skirt. Color predicates protect ink.
        polygon=Image.new('L',src.size,0);draw=ImageDraw.Draw(polygon)
        draw.polygon([(395,171),(415,176),(434,189),(448,207),(459,240),(470,286),(484,331),
                      (453,307),(428,282),(403,256),(382,235),(389,222),(395,205),(392,190)],fill=255)
        draw.polygon([(312,139),(332,146),(337,167),(327,182),(323,191),(343,199),
                      (339,207),(310,203),(286,212),(263,226),(248,245),(237,267),
                      (235,294),(222,290),(204,278),(201,271),(218,225),
                      (238,192),(266,171),(295,157)],fill=255)
        hsv=src.convert('RGB').convert('HSV')
        # Only ochre and indigo inside the selected fabric polygons.
        selected=Image.new('L',src.size)
        selected.putdata([255 if m and sat>=70 and value>=55 and (20<=hue<=37 or 143<=hue<=185) else 0
                        for m,(hue,sat,value) in zip(polygon.getdata(),hsv.getdata())])
        assert 2000<selected.histogram()[255]<40000
        selected.save(root/'selection.png')
    folder,info=render_local_art(None,'forest green short cape',original,root/'palette',mask=root/'selection.png',color='#386746')
    shutil.copy2(folder/'image.png',root/'03_palette.png')
    (root/'03_palette.json').write_text(json.dumps(info,indent=2))
    print(json.dumps(info),flush=True)
    if args.palette_only:return
    from cpu_preflight import probe
    from local_engine import EngineConfig, LocalEngine
    preflight=probe();(root/'preflight.json').write_text(json.dumps(preflight,indent=2))
    print(json.dumps(preflight),flush=True)
    if preflight.get('error'):raise RuntimeError(preflight['error'])
    engine=LocalEngine(EngineConfig(family='sdxl',model='cagliostrolab/animagine-xl-3.1',
                 cpu_dtype=preflight['selected_dtype'],scheduler='euler_ancestral'))
    try:
        folder,info=render_local_art(engine,'forest green short medieval fabric cape, crisp dark outlines, subtle folds, flat two-tone cel shading, clean hand-drawn anime illustration',
                       original,root/'inpaint',lambda s:print(s,flush=True),mask=root/'selection.png',seed=757)
        assert info['generation']['mode']=='mask' and info['generation']['denoising_trace']
        assert info['outside_mask_changed_pixels']==0 and info['alpha_unchanged']
        shutil.copy2(folder/'image.png',root/'04_sdxl_inpaint.png')
        (root/'04_sdxl_inpaint.json').write_text(json.dumps(info,indent=2))
        print(json.dumps(info),flush=True)
    finally:engine.release()
if __name__=='__main__':main()
