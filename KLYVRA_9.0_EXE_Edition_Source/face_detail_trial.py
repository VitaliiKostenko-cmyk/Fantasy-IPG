"""Reproduce the review-only eye correction on Detail seed 42."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image
from cpu_preflight import probe
from graphics_benchmark import candidate_gate
from local_engine import EngineConfig, LocalEngine
from reference_metrics import compare_reference
from roi_refinement import refine_region

ROOT=Path(__file__).resolve().parent
SOURCE_HASH="3aedfbe703cf4eb43e759b7311fbaad7ed1510326777a415f263a99742d26297"
REFERENCE_HASH="ab46b9d5c61167f06c86896fc2d4b05f27066a6377d97786350b3cdd7b00d489"

PLAN={"crop_box":[280,100,420,250],"identity_box":[448,160,672,400],
      "regions":[[318,157,352,185],[359,157,385,185]],
      "prompt":"Close-up adult dark elf illustration, two open crimson-red irises, visible pupils and white sclera, precise dark lashes, warm brown skin, silver hair, clean ink contours, two-tone cel shading",
      "negative_detail":"closed eyes, black irises, oversized eyes, asymmetrical eyes, smudged eyelashes, blurry contour",
      "size":[512,576],"steps":28,"strength":.65,"seed":42,"guidance_scale":7.0,"feather":2}

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify_inputs(source,identity):
    if digest(source)!=SOURCE_HASH or digest(identity)!=REFERENCE_HASH:
        raise ValueError("Review candidate or original reference SHA-256 mismatch")
    with Image.open(source) as im:
        if im.mode!="RGBA" or im.size!=(640,960):
            raise ValueError("Expected native transparent Detail 640x960 candidate")
    with Image.open(identity) as im:
        if im.mode!="RGBA" or im.size!=(1024,1536):
            raise ValueError("Original reference dimensions changed")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("output")
    a=p.parse_args()
    source=Path(a.source)
    reference=ROOT/"reference_assets/approved.png"
    output=Path(a.output);output.mkdir(parents=True,exist_ok=False)
    verify_inputs(source,reference)
    preflight=probe()
    (output/"preflight.json").write_text(json.dumps(preflight,indent=2))
    if preflight.get("error") or not preflight.get("native_bf16") or preflight["available_gib"]<10:
        raise RuntimeError("Eye refinement requires native BF16 and 10 GiB available RAM")
    config=EngineConfig(family="sdxl",ip_variant="plus",ip_scale=.70,
                        cpu_dtype="bfloat16",model_variant="fp16",scheduler="dpmpp_2m_karras")
    engine=LocalEngine(config)
    try:
        out,mask,audit=refine_region(engine,source,reference,**PLAN)
    finally:
        engine.close()
    target=output/"detail_42_eye_refined.png"
    out.save(target)
    mask.save(output/"eye_mask.png")
    audit.update(source_run=50526001318,source_artifact=17324753026,source_sha256=SOURCE_HASH,
                 reference_sha256=REFERENCE_HASH,output_sha256=digest(target),
                 plan=PLAN,quality_gate=candidate_gate(out),
                 before_reference_metrics=compare_reference(reference,source),
                 after_reference_metrics=compare_reference(reference,out),
                 note="Local generated eye correction; unchanged alpha/outside-mask pixels; not approved art or training data.")
    (output/"review.json").write_text(json.dumps(audit,indent=2))
    if not audit["changed_pixels"]:
        raise RuntimeError("No visible edit was produced")
    print(json.dumps({k:audit[k] for k in ("changed_pixels","outside_mask_changed_pixels","alpha_unchanged")}))

if __name__=="__main__": main()
