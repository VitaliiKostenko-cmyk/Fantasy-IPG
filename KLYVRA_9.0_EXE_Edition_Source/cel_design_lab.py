"""Checkpoint-controlled 2D cel experiment on original clothed adult designs.

Base and anime-tuned SDXL run the exact same forest prompt, seed, dimensions,
steps and scheduler. Guard tests a second design. No protected references,
external character names, trained adapters or automatic art approvals.
"""
import argparse
import hashlib
import json
from pathlib import Path

REVISION="original_cel_checkpoint_v2"
BASE="stabilityai/stable-diffusion-xl-base-1.0"
ANIME="cagliostrolab/animagine-xl-3.1"
SIZE=(640,960)
STEPS=26
GUIDANCE=6.0
SCHEDULER="dpmpp_2m_karras"
CEL_PROMPTS={
    "forest_elf": "adult elf woman, solo, original character, full body, standing, pointed ears, dark green braided hair, amber eyes, sage tunic, ochre cuffs, brown trousers, leather boots, empty hands, anime 2d game sprite, cel shading, flat colors, clean lineart, solid pink background",
    "guard": "adult human woman, solo, original character, full body, standing, short indigo hair, gray eyes, navy quilted gambeson, silver shoulder plates, dark trousers, black boots, empty hands, anime 2d game sprite, cel shading, flat colors, clean lineart, solid pink background",
}
NEGATIVE="child, chibi, nude, nsfw, photorealistic, 3d, realistic painting, color gradients, sketch, messy lines, white outline, weapon, spear, sword, staff, extra limbs, bad hands, cropped, scenery, cast shadow, frame, text, watermark"
TRIALS={
    "cel-base":("forest_elf",BASE,412),
    "cel-anime":("forest_elf",ANIME,412),
    "cel-guard":("guard",ANIME,733),
}

def cel_conditioning(pipe,profile):
    prompt=CEL_PROMPTS[profile]
    result={}
    for suffix,tok in (("",getattr(pipe,"tokenizer",None)),("_2",getattr(pipe,"tokenizer_2",None))):
        if tok is None:raise ValueError("Both SDXL tokenizers required")
        limit=tok.model_max_length-tok.num_special_tokens_to_add(pair=False)
        for text in (prompt,NEGATIVE):
            if len(tok.encode(text,add_special_tokens=False))>limit:
                raise ValueError("Cel design exceeds actual CLIP token budget")
        result["prompt"+suffix]=prompt
        result["negative_prompt"+suffix]=NEGATIVE
    return result

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def run_trial(engine,trial,out):
    from character_profiles import profile_record,profile_sha256
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    profile,model,seed=TRIALS[trial]
    raw=engine.render(CEL_PROMPTS[profile],print,sprite=False,preserve_alpha=False,size=SIZE,
                      seed=seed,steps=STEPS,guidance_scale=GUIDANCE,design_profile=profile,design_variant="cel")
    actual=engine.last_run or {}
    raw.save(out/"raw.png")
    (out/"actual.json").write_text(json.dumps(actual,indent=2))
    cond=actual.get("conditioning") or {}
    if (actual.get("family")!="sdxl" or actual.get("model")!=model or actual.get("mode")!="text"
        or actual.get("seed")!=seed or actual.get("steps")!=STEPS or len(actual.get("denoising_trace",[]))!=STEPS
        or tuple(actual.get("size",()))!=SIZE or raw.size!=SIZE or actual.get("design_revision")!=REVISION
        or actual.get("design_variant")!="cel" or actual.get("design_profile")!=profile
        or actual.get("scheduler")!=SCHEDULER or cond.get("guidance_scale")!=GUIDANCE
        or any(cond.get(k)!=CEL_PROMPTS[profile] for k in ("prompt","prompt_2"))
        or any(cond.get(k)!=NEGATIVE for k in ("negative_prompt","negative_prompt_2"))):
        raise RuntimeError("No matching actual SDXL cel checkpoint evidence")
    candidate,method,qc,errors=engine.matte_candidate(raw)
    if not qc.get("passed"):
        from cel_matte import row_gradient_matte
        try:
            candidate,qc=row_gradient_matte(raw)
            method="row_adaptive_connected_color"
        except ValueError as exc:
            errors=list(errors)+["row_adaptive_connected_color: "+str(exc)]
    candidate.save(out/"candidate.png")
    report={"trial":trial,"profile":profile,"profile_sha256":profile_sha256(profile),
            "source_family":profile_record(profile)["source_family"],"independent_generation":True,
            "independent_source":False,"reference_used":False,"composition_draft":False,
            "approved_for_training":False,"approved_for_game":False,"rights_confirmed":False,
            "manual_review_required":True,"training_blockers":["manual_review_pending","rights_pending","source_family_review_pending"],
            "actual":actual,"qc":qc,"matte_method":method,"matte_errors":errors,
            "raw_sha256":sha(out/"raw.png"),"candidate_sha256":sha(out/"candidate.png"),
            "technical_status":"needs_art_review" if qc.get("passed") else "rejected"}
    (out/"review.json").write_text(json.dumps(report,indent=2))
    return report

def main():
    from cpu_preflight import probe
    from local_engine import EngineConfig,LocalEngine
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("trial",choices=TRIALS);p.add_argument("output")
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    pre=probe();(out/"preflight.json").write_text(json.dumps(pre,indent=2))
    if pre.get("error") and not pre.get("cuda_available"):raise RuntimeError(pre["error"])
    profile,model,seed=TRIALS[a.trial]
    engine=LocalEngine(EngineConfig(family="sdxl",model="" if model==BASE else model,
           cpu_dtype=pre.get("selected_dtype","bfloat16"),model_variant="fp16" if model==BASE else "",
           scheduler=SCHEDULER))
    try:run_trial(engine,a.trial,out)
    finally:engine.release()
if __name__=="__main__":main()
