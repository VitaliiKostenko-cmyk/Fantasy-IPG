"""Original forest-elf body and material experiments based on verified CI art.

The registered geometric correction is only a composition guide, never SDXL
evidence. The two actual img2img variants remain unapproved derivatives.
"""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image
from costume_region_lab import apply_edit
from studio_sprite_qc import inspect_sprite

PARENT_SHA = "bfbce97a63cb9ef780dfd95b3f0041910f60ca79092b55f5af09418df71fcfa5"
PARENT_RUN = 52113731860
SOURCE_FAMILY = "klyvra_forest_elf_design"
# source y, destination y, destination horizontal scale around centre.
# The guide compresses the head modestly, lengthens the legs and widens
# the stance; it does not infer joints or assert correct anatomy.
ANCHORS = (
    (0,0,1.), (83,99,.92), (184,191,.92), (208,213,1.04),
    (273,275,1.045), (315,314,1.0), (405,395,1.06),
    (460,451,1.08), (548,543,1.13), (669,669,1.12), (768,768,1.),
)
FULL_BOX=(96,60,416,700)
LOWER_REGION={"box":(128,344,384,696),
              "polygon":[(139,360),(374,360),(374,688),(139,688)]}
TRIALS={
    "forest-anatomy": {
        "box":FULL_BOX, "size":(448,896), "seed":211, "strength":.57, "steps":32, "guidance":6.,
        "prompt":"Full body adult forest elf adventurer, warm tan skin, amber eyes, dark moss green braids, "
                 "sage green medieval tunic, brown leather belt, dark umber trousers and tall leather boots, "
                 "relaxed asymmetrical stance, balanced adult proportions, believable knees and hands, "
                 "precise ink linework, graphic cel shadows, fabric folds, plain ivory backdrop",
        "negative":"cropped head, cropped feet, missing fingers, extra limbs, tiny body, chibi, doll, "
                   "green skin, black hair, new outfit, scenery, ground shadow, signature, muddy shading, 3d render",
    },
    "forest-limbs": {
        "box":LOWER_REGION["box"], "size":(512,704), "seed":211, "strength":.54, "steps":32, "guidance":6.,
        "prompt":"Detailed lower half of adult medieval forest elf adventurer, forest green tunic hem, "
                 "natural cloth folds in dark umber trousers, articulate relaxed hands with anatomically coherent fingers, "
                 "defined knee structure, brown leather tall boots with stitched seams, crisp tapered ink, angular two-tone cel shadows",
        "negative":"extra fingers, fused fingers, extra legs, feet cut off, heels, changed outfit, random armor, "
                   "rubber mannequin, flat fill, photorealism, blur, shadow on background",
    },
}

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_parent(folder):
    path=Path(folder)/"candidate.png"
    if digest(path)!=PARENT_SHA:
        raise ValueError("Prior retouch artifact digest mismatch")
    with Image.open(path) as im:
        if im.size!=(512,768) or im.mode!="RGBA":
            raise ValueError("Invalid prior retouch dimensions or alpha")
        return im.copy()

def proportion_guide(im):
    if im.mode!="RGBA" or im.size!=(512,768):
        raise ValueError("Expected registered 512x768 RGBA art")
    w,h=im.size;cx=w/2
    mesh=[]
    for (sy0,dy0,s0),(sy1,dy1,s1) in zip(ANCHORS,ANCHORS[1:]):
        x0=cx-cx/s0; x1=cx-cx/s1
        r0=cx+cx/s0; r1=cx+cx/s1
        mesh.append(((0,dy0,w,dy1),(x0,sy0,x1,sy1,r1,sy1,r0,sy0)))
    # PIL interpolates premultiplied RGBA to avoid colour leaking from
    # completely transparent pixels; use bicubic once, not per band.
    return im.transform((w,h),Image.Transform.MESH,mesh,resample=Image.Resampling.BICUBIC,
                        fillcolor=(0,0,0,0))

def run_trial(engine, parent, trial, out):
    from local_engine import flatten
    spec=TRIALS[trial];out=Path(out);out.mkdir(parents=True,exist_ok=True)
    parent.save(out/"before.png")
    guide=proportion_guide(parent)
    guide.save(out/"guide.png")
    crop=guide.crop(spec["box"])
    ref=flatten(crop).resize(spec["size"],Image.Resampling.LANCZOS)
    ref.save(out/"reference.png")
    raw=engine.render(spec["prompt"],print,reference=ref,size=spec["size"],sprite=False,
        preserve_alpha=False,seed=spec["seed"],strength=spec["strength"],steps=spec["steps"],
        guidance_scale=spec["guidance"],negative_detail=spec["negative"])
    actual=engine.last_run or {}
    raw.save(out/"raw.png");(out/"actual.json").write_text(json.dumps(actual,indent=2))
    if (actual.get("family")!="sdxl" or actual.get("mode")!="edit" or
        actual.get("seed")!=spec["seed"] or actual.get("img2img_strength")!=spec["strength"] or
        not actual.get("denoising_trace") or tuple(actual.get("size") or ())!=spec["size"] or raw.size!=spec["size"]):
        raise RuntimeError("No matching actual SDXL image-edit evidence")
    report={"trial":trial,"source_family":SOURCE_FAMILY,"source_run":PARENT_RUN,
            "parent_sha256":PARENT_SHA,"source_family_inherited":True,"independent_source":False,
            "approved_for_training":False,"approved_for_game":False,"rights_confirmed":False,
            "manual_review_required":True,"crop":list(spec["box"]),"guide_anchors":ANCHORS,
            "guide_kind":"deterministic_geometric_adjustment_not_inference",
            "guide_qc":inspect_sprite(guide),"actual":actual,
            "training_blockers":["derived_from_prior_guided_candidate","manual_review_pending"]}
    if trial=="forest-limbs":
        candidate,mask,metrics=apply_edit(guide,raw.resize(crop.size,Image.Resampling.LANCZOS),LOWER_REGION)
        mask.save(out/"mask.png")
        report.update(metrics=metrics,matte_method="exact_guide_alpha",qc=inspect_sprite(candidate))
    else:
        # Geometry can change, so recompute alpha and retain the evidence of
        # any technical rejection instead of borrowing the old silhouette.
        candidate,method,qc,errors=engine.matte_candidate(raw)
        report.update(matte_method=method,qc=qc,matte_errors=errors)
    candidate.save(out/"candidate.png")
    report["candidate_sha256"]=digest(out/"candidate.png")
    report["raw_sha256"]=digest(out/"raw.png")
    report["guide_sha256"]=digest(out/"guide.png")
    report["technical_status"]="needs_art_review" if report["qc"]["passed"] else "rejected"
    (out/"review.json").write_text(json.dumps(report,indent=2))
    return report

def main():
    from cpu_preflight import probe
    from local_engine import EngineConfig,LocalEngine
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("trial",choices=tuple(TRIALS))
    p.add_argument("output");p.add_argument("--prior",required=True);a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    report=probe();(out/"preflight.json").write_text(json.dumps(report,indent=2))
    if report.get("error") and not report.get("cuda_available"):raise RuntimeError(report["error"])
    parent=load_parent(a.prior)
    engine=LocalEngine(EngineConfig(family="sdxl",cpu_dtype=report.get("selected_dtype","bfloat16"),
                                   model_variant="fp16",scheduler="dpmpp_2m_karras"))
    try:run_trial(engine,parent,a.trial,out)
    finally:engine.release()
if __name__=="__main__":main()
