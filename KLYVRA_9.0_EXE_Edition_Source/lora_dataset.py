"""Produce a deterministic, hash-verified SDXL dataset from explicitly approved original images.
No network, training, scraping, or automatic acceptance of generated sprites.
Run: python lora_dataset.py approval.json output_directory
"""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageOps

def prepare(manifest, output, minimum=10):
    manifest=Path(manifest).resolve()
    out=Path(output).resolve()
    rows=json.loads(manifest.read_text(encoding='utf-8'))
    if not isinstance(rows,list): raise ValueError('Manifest must be a list')
    prepared=[]; seen=set()
    for row in rows:
        if not isinstance(row,dict) or row.get('approved') is not True or row.get('rights') not in ('own_original','licensed_for_training'):
            continue
        source=(manifest.parent/row['path']).resolve()
        if not source.is_relative_to(manifest.parent) or not source.is_file():
            raise ValueError('Invalid dataset image path')
        digest=hashlib.sha256(source.read_bytes()).hexdigest()
        if digest!=row.get('sha256'): raise ValueError('Image changed since approval: '+source.name)
        if digest in seen: continue
        caption=row.get('caption')
        if not isinstance(caption,str) or not caption.strip(): raise ValueError('Caption required')
        with Image.open(source) as image:
            if min(image.size)<512 or image.width*image.height>16000000: raise ValueError('Invalid training dimensions')
            image.verify()
        prepared.append((source,digest,caption.strip())); seen.add(digest)
    if len(prepared)<minimum: raise ValueError(f'Only {len(prepared)} approved unique images; need at least {minimum}')
    if out.exists(): raise FileExistsError('Choose a new output folder')
    out.mkdir(parents=True)
    metadata=[]
    for src,digest,caption in prepared:
        name=digest+'.png'
        with Image.open(src) as image:
            image=ImageOps.exif_transpose(image).convert('RGBA')
            bg=Image.new('RGBA',image.size,'white'); bg.alpha_composite(image)
            bg.convert('RGB').save(out/name)
        metadata.append({'file_name':name,'text':'original_cel_rpg_v1, '+caption,'source_sha256':digest})
    (out/'metadata.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in metadata),encoding='utf-8')
    return len(metadata)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('manifest');p.add_argument('output')
    a=p.parse_args(); print('Prepared:',prepare(a.manifest,a.output))
