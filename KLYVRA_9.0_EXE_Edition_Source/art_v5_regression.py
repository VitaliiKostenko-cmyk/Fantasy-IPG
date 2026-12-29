"""Replay actual immutable v4 results and evaluate the new technical guards."""
import argparse,json
from pathlib import Path
from PIL import Image
from studio_assets import digest
from art_region import propose_mask, reconcile_masks
from regional_quality import inspect_detail,inspect_region
from studio_refine import difference_mask
from PIL import ImageChops

HASHES={
    '01_original.png':'ff8edad3db25d858e5dc15d8e7002bb814072cc747eee6cd605094d68d6c861b',
    '04_sdxl_inpaint.png':'9a3ea75b6baf0de814016679b4a131aedeb5859bc9f633b7329d7cf9f70cf430',
    'selection.png':'162cedf81f1ff67938bee2d2d650cf095dddfd661373d34afba03e96e86be023',
}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--edit',type=Path,required=True);p.add_argument('--semantic',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    for name,sha in HASHES.items():
        if digest(a.edit/name)!=sha:raise ValueError('Unexpected actual v4 artifact: '+name)
    old_mask=a.semantic/'hair_mask.png'
    if digest(old_mask)!='618f5279027f9446b56d4a1d4a5cbc89dcaee96afb6f4f3f68255a2e7fdb7023':
        raise ValueError('Unexpected v1 semantic mask')
    with Image.open(a.edit/'01_original.png') as im:src=im.convert('RGBA')
    with Image.open(a.edit/'04_sdxl_inpaint.png') as im:edit=im.convert('RGBA')
    with Image.open(a.edit/'03_palette.png') as im:guide=im.convert('RGBA')
    with Image.open(a.edit/'selection.png') as im:mask=im.convert('L')
    outside=ImageChops.multiply(difference_mask(src,edit),mask.point(lambda v:0 if v else 255))
    assert not outside.getbbox() and src.getchannel('A').tobytes()==edit.getchannel('A').tobytes()
    color=inspect_region(guide,edit,mask,'#386746')
    detail=inspect_detail(guide,edit,mask)
    assert color['status']=='candidate' and 'lost_fine_detail' in detail['issues']
    heuristic=propose_mask(src,'hair')
    with Image.open(old_mask) as im:
        selected,audit=reconcile_masks(heuristic,(im.convert('L'),{'method':'clipseg_local_v1','historical':True}))
    assert audit['semantic_status']=='partial'
    selected.save(a.output/'hair_selected.png')
    report={'source_sha256':digest(a.edit/'01_original.png'),'edit_sha256':digest(a.edit/'04_sdxl_inpaint.png'),
        'color':color,'detail':detail,'historic_mask_comparison':audit,
        'outside_mask_changed_pixels':0,'alpha_unchanged':True,
        'note':'Replay of real v4 outputs and historical CLIPSeg v1; not new model inference'}
    (a.output/'regression.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)
if __name__=='__main__':main()
