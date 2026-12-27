"""Registered, reproducible A/B SDXL edits on an original costumed character.
The candidates are separate from the approved source and never approved by CI.
"""
import argparse
import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from costume_region_lab import REGIONS, apply_edit
from costume_detail_lab import CONTROL_HASH, source, sha

TRIALS = {
    "tailor": dict(region="costume", size=(512,640), steps=30, strengths=(.33,.56), seed=137,
                  prompt="precise hand-inked original medieval fantasy adventurer's violet fitted cloth jacket, "
                         "gold stitched geometric edging, readable seams and fabric planes, deliberate clean angular "
                         "cel shadows, warm thin gold highlights, matte textile, retain the same collar, "
                         "belt, shoulder outline and costume colors",
                  negative="new garment, changed silhouette, extra accessories, markings on skin, crude noisy "
                           "embroidery, metallic breastplate, plastic texture, photorealism, blurry contour"),
    "portrait": dict(region="face", size=(640,640), steps=30, strengths=(.33,.56), seed=137,
                    prompt="original adult dark elf adventurer, mature elegant face, calm alert expression, "
                           "clear crimson irises, natural eye alignment in three-quarter perspective, "
                           "distinct upper lashes and brows, graceful nose and jaw, warm brown complexion, "
                           "fine tapered ink lines, clean cel shadow shapes, retain silver lilac hair and identity",
                    negative="different identity, changed eye color, crossed eyes, extra pupils, huge eyes, doll face, "
                             "heavy makeup, photographic skin, speckled shading, blurred ink"),
}

def evaluate(engine, original, trial_id, output):
    trial=TRIALS[trial_id]
    reg=deepcopy(REGIONS[trial["region"]])
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    crop=original.crop(reg["box"])
    rows=[]
    for tag,strength in zip(("a","b"),trial["strengths"]):
        start=perf_counter()
        edit=engine.render(trial["prompt"],print,reference=crop,size=trial["size"],sprite=False,
                           preserve_alpha=False,seed=trial["seed"],strength=strength,steps=trial["steps"],
                           guidance_scale=5.,negative_detail=trial["negative"])
        actual=deepcopy(engine.last_run)
        trace=actual.get("denoising_trace") if actual else None
        if (not actual or actual.get("family")!="sdxl" or actual.get("mode")!="edit" or not trace
            or actual.get("seed")!=trial["seed"] or actual.get("img2img_strength")!=strength):
            raise RuntimeError("No matching actual SDXL edit evidence")
        result,mask,metrics=apply_edit(original,edit,reg)
        directory=output/tag;directory.mkdir(exist_ok=False)
        edit.save(directory/"raw.png");mask.save(directory/"mask.png");result.save(directory/"candidate.png")
        row={"variant":tag,"strength":strength,"seed":trial["seed"],"crop":reg["box"],
             "render_size":list(trial["size"]),"schedule_steps":trial["steps"],
             "actual":actual,"actual_denoising_steps":len(trace),
             "elapsed_seconds":round(perf_counter()-start,3),"metrics":metrics,
             "candidate_sha256":sha(directory/"candidate.png"),"mask_sha256":sha(directory/"mask.png"),
             "source_sha256":CONTROL_HASH,"source_family":"klyvra_dark_elf_design",
             "approved_for_game":False,"approved_for_training":False,"manual_review_required":True}
        (directory/"review.json").write_text(json.dumps(row,indent=2))
        rows.append(row)
        (output/"ab.json").write_text(json.dumps({"trial":trial_id,"complete":len(rows)==2,
              "comparison_only":True,"variants":rows},indent=2))
    return rows

def run(trial_id, output):
    from cpu_preflight import probe
    from local_engine import EngineConfig,LocalEngine
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    report=probe();(output/"preflight.json").write_text(json.dumps(report,indent=2))
    if report.get("error") and not report.get("cuda_available"):
        raise RuntimeError(report["error"])
    engine=LocalEngine(EngineConfig(family="sdxl",cpu_dtype=report.get("selected_dtype","bfloat16"),
                                   model_variant="fp16",scheduler="dpmpp_2m_karras"))
    try:evaluate(engine,source(),trial_id,output)
    finally:engine.release()

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial",choices=TRIALS);p.add_argument("output")
    a=p.parse_args();run(a.trial,a.output)
