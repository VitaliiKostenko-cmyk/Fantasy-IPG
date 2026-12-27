"""Registered upper-sprite refinement and independent original forest trial.

Only the actual prior CI art candidate is accepted. Its matte/pose stay fixed.
The derivative is a comparison candidate, never an independent LoRA source.
"""
import argparse, hashlib, json
from pathlib import Path
from PIL import Image
from forest_guide_lab import manifest as guide_manifest, audit
from costume_region_lab import apply_edit

PRIOR_MATTE="76ef5f5aeba018791355b997280a188d4c8d965ab0bd54bb3210ee558685e2bd"
PRIOR_RAW="2b6c17ce1aacf2a9d383cb292ca113e5a791f4b40f526e6178cae76b2a23ad93"
STEM="forest_composition_guide_forest_elf_wide_guide_211"
REGION={"box":(112,48,400,432),"polygon":[(137,60),(374,60),(374,410),(138,410)]}
SIZE=(576,768)
PROMPT=("hand-drawn detailed upper-body illustration of adult forest elf adventurer, amber almond eyes, "
        "defined eyelashes and brows, dark moss-green braided hair, graceful pointed ears, "
        "sage green medieval fitted tunic, ochre stitched cuff edging, brown leather belt, leaf clasp, "
        "precise tapered ink outlines, clear angular two-tone cel shadows, coherent fabric folds, warm light")
NEGATIVE=("flat mannequin, vector cutout, simple flat fill, blank eyes, malformed hands, extra fingers, "
          "different hair, oversize armor, low contrast, smeared outline, photorealism, airbrush, 3d render")
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_prior(folder):
    folder=Path(folder)
    raw=folder/(STEM+".png");matte=folder/(STEM+"_matte.png")
    if digest(raw)!=PRIOR_RAW or digest(matte)!=PRIOR_MATTE:
        raise ValueError("Prior artifact digest mismatch")
    with Image.open(raw) as r,Image.open(matte) as m:
        if r.size!=(512,768) or m.size!=r.size or m.mode!="RGBA":raise ValueError("Invalid prior sprite")
        return r.convert("RGB"),m.copy()

def refine(engine, raw, matte, out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    crop=raw.crop(REGION["box"])
    # LocalEngine's edit API returns the input canvas dimensions after
    # inference, so supply the intended high-resolution reference explicitly.
    # The source crop and inference canvas both have exact 3:4 aspect.
    reference=crop.resize(SIZE,Image.Resampling.LANCZOS)
    edit=engine.render(PROMPT,print,reference=reference,size=SIZE,sprite=False,preserve_alpha=False,
                       seed=211,strength=.64,steps=34,guidance_scale=6.,negative_detail=NEGATIVE)
    actual=engine.last_run or {}
    # Preserve diagnostics and the unapproved actual output even if evidence
    # fails, so a long expensive inference cannot be silently lost.
    edit.save(out/"detail_raw.png")
    (out/"actual.json").write_text(json.dumps(actual,indent=2))
    if (actual.get("family")!="sdxl" or actual.get("mode")!="edit" or actual.get("seed")!=211
        or actual.get("img2img_strength")!=.64 or not actual.get("denoising_trace")
        or tuple(actual.get("size") or ())!=SIZE or edit.size!=SIZE):
        raise RuntimeError(f"No matching SDXL detail evidence: returned={edit.size}, actual_size={actual.get('size')}")
    resized=edit.resize(crop.size,Image.Resampling.LANCZOS)
    candidate,mask,metrics=apply_edit(matte,resized,REGION)
    candidate.save(out/"candidate.png");mask.save(out/"mask.png")
    matte.save(out/"before.png")
    row={"source_family":"klyvra_forest_elf_design","parent_raw_sha256":PRIOR_RAW,
         "parent_matte_sha256":PRIOR_MATTE,"crop":list(REGION["box"]),"render_size":list(SIZE),
         "actual":actual,"metrics":metrics,"candidate_sha256":digest(out/"candidate.png"),
         "mask_sha256":digest(out/"mask.png"),"before_sha256":digest(out/"before.png"),
         "approved_for_game":False,"approved_for_training":False,"rights_confirmed":False,
         "independent_source":False,"manual_review_required":True,
         "training_blockers":["derivative_of_prior_guided_candidate","manual_art_training_review_pending"]}
    (out/"review.json").write_text(json.dumps(row,indent=2))
    return row

def independent_manifest(dtype):
    spec=guide_manifest(dtype)
    spec["profiles"][0]["id"]="forest_textwide"
    case=spec["cases"][0];case["id"]="forest_elf_textwide";case["seeds"]=[431]
    case["options"].update(size=[512,896],steps=30,guidance_scale=7.,draft=False)
    case["options"].pop("strength",None)
    return spec

def independent(out,dtype):
    from graphics_benchmark import run_manifest
    out=Path(out);spec=independent_manifest(dtype)
    (out/"manifest.json").write_text(json.dumps(spec,indent=2))
    rows=run_manifest(out/"manifest.json",out/"result",max_seconds=2100)
    if len(rows)!=1:raise RuntimeError("Expected one independent trial")
    row=rows[0];actual=row.get("actual") or {}
    if not row.get("image") or actual.get("mode")!="text" or not actual.get("denoising_trace"):
        raise RuntimeError("Missing real independent SDXL generation")
    item=audit(row,out/"result")
    item["independent_source_candidate"]=True
    (out/"intake_audit.json").write_text(json.dumps(item,indent=2))
    return item

def main():
    from cpu_preflight import probe
    from local_engine import EngineConfig,LocalEngine
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial",choices=["forest-retouch","forest-textwide"])
    p.add_argument("output");p.add_argument("--prior");a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    report=probe();(out/"preflight.json").write_text(json.dumps(report,indent=2))
    if report.get("error") and not report.get("cuda_available"):raise RuntimeError(report["error"])
    dtype=report.get("selected_dtype","bfloat16")
    if a.trial=="forest-textwide":independent(out,dtype);return
    if not a.prior:raise ValueError("Prior artifact required")
    raw,matte=load_prior(a.prior)
    engine=LocalEngine(EngineConfig(family="sdxl",cpu_dtype=dtype,model_variant="fp16",scheduler="dpmpp_2m_karras"))
    try:refine(engine,raw,matte,out)
    finally:engine.release()
if __name__=="__main__":main()
