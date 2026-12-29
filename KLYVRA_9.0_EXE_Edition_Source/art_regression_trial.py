"""Regression against immutable real v3 artifacts; no simulated SDXL claims."""
import argparse,json,shutil
from pathlib import Path
from PIL import Image
from studio_assets import digest
from art_region import audit_single_figure,propose_mask
from regional_quality import inspect_region
from art_studio import render_local_art

HASHES={'original':'ff8edad3db25d858e5dc15d8e7002bb814072cc747eee6cd605094d68d6c861b',
        'bad':'9e58e0d11beac722423ca2859be1d7a5c66d87d885f47e1f2683e85406aa8945',
        'text':'1f53e614fb6107d39d1ba43882555146e79f5b551c7345872eba4da1c5e3eaa3'}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--edit',type=Path,required=True);p.add_argument('--text',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    original=a.edit/'01_original.png'; bad=a.edit/'04_sdxl_inpaint.png'; text=a.text/'01_original.png'
    for key,path in [('original',original),('bad',bad),('text',text)]:
        if digest(path)!=HASHES[key]:raise ValueError('Unexpected prior artifact hash: '+key)
    quality=inspect_region(Image.open(a.edit/'03_palette.png'),Image.open(bad),
                           Image.open(a.edit/'selection.png'),'#386746')
    composition=audit_single_figure(Image.open(text))
    assert quality['status']=='rejected' and 'target_color_not_preserved' in quality['issues']
    assert composition['status']=='review_required'
    with Image.open(original) as im:
        mask,selection=propose_mask(im,'hair')
    mask.save(a.output/'hair_mask.png')
    folder,report=render_local_art(None,'purple hair',original,a.output/'hair',
                 mask=mask,color='#79518e',selection_audit=selection)
    assert report['outside_mask_changed_pixels']==0 and report['alpha_unchanged']
    assert mask.getpixel((350,105))==0 and mask.getpixel((420,215))==0
    shutil.copy2(folder/'image.png',a.output/'hair_candidate.png')
    result={'prior_inpaint':quality,'prior_composition':composition,'hair_edit':report}
    (a.output/'regression.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result))
if __name__=='__main__':main()
