"""Opt-in real local-weight CLIPSeg trial on an immutable original SDXL frame."""
import argparse,json
from pathlib import Path
from PIL import Image
from art_region import propose_mask,ClipsegSession
from studio_assets import digest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if digest(a.source)!='ff8edad3db25d858e5dc15d8e7002bb814072cc747eee6cd605094d68d6c861b':
        raise ValueError('Unexpected source artifact')
    im=Image.open(a.source)
    cases={}
    predictor=ClipsegSession(a.model)
    for target in ('cape','hair','sleeve','face'):
        try:
            mask,audit=propose_mask(im,target,a.model,predict=predictor)
            mask.save(a.output/(target+'_mask.png'))
            cases[target]={'status':'candidate','mask_sha256':digest(a.output/(target+'_mask.png')),'audit':audit}
        except ValueError as exc:
            cases[target]={'status':'refused','reason':str(exc)}
    result={'model':'CIDAS/clipseg-rd64-refined','source_sha256':digest(a.source),
            'cases':cases,'selection_version':'clipseg_multiview_v4_relative_anchor_shared_session','visual_review_required':True}
    (a.output/'semantic_report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)
if __name__=='__main__':main()
