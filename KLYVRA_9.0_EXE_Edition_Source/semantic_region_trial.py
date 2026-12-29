"""Opt-in real local-weight CLIPSeg trial on an immutable original SDXL frame."""
import argparse,json
from pathlib import Path
from PIL import Image
from art_region import propose_mask,ClipsegSession
from studio_assets import digest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--guard',type=Path);p.add_argument('--elf',type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if digest(a.source)!='ff8edad3db25d858e5dc15d8e7002bb814072cc747eee6cd605094d68d6c861b':
        raise ValueError('Unexpected source artifact')
    predictor=ClipsegSession(a.model)
    def probe_case(path,targets,prefix=""):
        im=Image.open(path)
        cases={}
        for target in targets:
            try:
                mask,audit=propose_mask(im,target,a.model,predict=predictor)
                name=prefix+target+'_mask.png'
                mask.save(a.output/name)
                cases[target]={'status':'candidate','mask_sha256':digest(a.output/name),'audit':audit}
            except ValueError as exc:
                cases[target]={'status':'refused','reason':str(exc)}
        return cases
    result={'model':'CIDAS/clipseg-rd64-refined','source_sha256':digest(a.source),
            'cases':probe_case(a.source,('cape','hair','sleeve','face')),
            'selection_version':'clipseg_multiview_v5_local_anchor_crop_shared_session','visual_review_required':True}
    if a.guard:
        if digest(a.guard)!='d5a247d8853b4135d5bbec3f7217d15f06f78c48a60128c5d7563c9bc5397072':
            raise ValueError('Unexpected guard reference')
        result['guard_sha256']=digest(a.guard)
        result['guard_cases']=probe_case(a.guard,('face','sleeve','armor'),prefix='guard_')
    if a.elf:
        from costume_detail_lab import CONTROL_HASH
        if digest(a.elf)!=CONTROL_HASH:raise ValueError('Unexpected approved reference')
        result['elf_sha256']=digest(a.elf)
        result['elf_cases']=probe_case(a.elf,('face','hair'),prefix='elf_')
    (a.output/'semantic_report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)
if __name__=='__main__':main()
