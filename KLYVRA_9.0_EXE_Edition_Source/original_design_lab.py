"""Independent, text-only original character design with dual CLIP conditioning.

The paired experiment keeps checkpoint, sampler, seed, size and guidance fixed.
No raster reference or draft is used. Technical QC is not art approval.
"""
import argparse
import hashlib
import json
from pathlib import Path

REVISION = "original_dual_clip_design_v1"
SIZE = (640, 960)
SEED = 412
STEPS = 28
GUIDANCE = 6.0
DESIGNS = {
    "forest_elf": {
        "shared": "Full length illustration of an adult forest elf woman, warm tan skin, moss green braided hair, amber eyes, sage medieval tunic with ochre cuffs, brown trousers, tall leather boots, relaxed standing pose, blank ivory backdrop, refined ink contours, cel shading",
        "structure": "Full length character concept, centered solitary adult elf woman standing at ease, head and boots completely visible, generous blank ivory space all around, warm tan skin, pointed ears, moss green braided hair, amber eyes, sage tunic, ochre cuffs, brown trousers, leather boots",
        "finish": "Polished hand drawn fantasy RPG illustration, one full length adult elf, moss green braided hair, amber eyes, warm tan skin, fine expressive facial features, sage tailored tunic, ochre embroidery, leather belt, brown trousers, tall leather boots, crisp tapered ink contours, sculpted cel shadows",
    },
}
NEGATIVE_STRUCTURE = "cropped head, cropped feet, portrait, multiple people, character sheet, scenery, trees, floor line, cast shadow, extra limbs, malformed hands, extra fingers, child, chibi, green skin, nudity"
NEGATIVE_FINISH = "poorly drawn face, vacant eyes, bad anatomy, malformed fingers, flat mannequin, rubber, plastic, 3d render, photograph, painterly smears, noisy lines, muddy colors, scenery, watermark, text, cropped feet, nudity"
TRIALS = {"design-shared":"shared", "design-split":"split"}

def design_prompt(profile,variant=None):
    if variant=="native_anime":
        from native_design_lab import PROMPTS
        if profile not in PROMPTS:raise ValueError("Unknown native design")
        return PROMPTS[profile]
    if variant=="cel":
        from cel_design_lab import CEL_PROMPTS
        if profile not in CEL_PROMPTS:raise ValueError("Unknown cel design")
        return CEL_PROMPTS[profile]
    if profile not in DESIGNS:
        raise ValueError("Unknown experimental design")
    return DESIGNS[profile]["shared"]

def design_conditioning(pipe, profile, variant):
    """Keep complete framing, outfit and finish clauses across two encoders.

    Deliberately reject over-budget presets; silently truncating these would
    invalidate the experiment. Both encoders use the actual model tokenizers.
    """
    if variant=="native_anime":
        from native_design_lab import conditioning
        return conditioning(pipe,profile)
    if variant=="cel":
        from cel_design_lab import cel_conditioning
        return cel_conditioning(pipe,profile)
    if profile not in DESIGNS or variant not in TRIALS.values():
        raise ValueError("Unknown experimental design or variant")
    spec=DESIGNS[profile]
    result={}
    for suffix, tok, positive, negative in (
        ("", getattr(pipe,"tokenizer",None), spec["shared"] if variant=="shared" else spec["structure"], NEGATIVE_STRUCTURE),
        ("_2", getattr(pipe,"tokenizer_2",None), spec["shared"] if variant=="shared" else spec["finish"], NEGATIVE_STRUCTURE if variant=="shared" else NEGATIVE_FINISH),
    ):
        if suffix and tok is None:
            raise ValueError("Original design requires both SDXL tokenizers")
        if tok is not None:
            limit=tok.model_max_length-tok.num_special_tokens_to_add(pair=False)
            for value in (positive,negative):
                if len(tok.encode(value,add_special_tokens=False))>limit:
                    raise ValueError("Design exceeds actual CLIP token budget")
        result["prompt"+suffix]=positive
        result["negative_prompt"+suffix]=negative
    return result

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def run_trial(engine,trial,out):
    variant=TRIALS[trial];out=Path(out);out.mkdir(parents=True,exist_ok=True)
    raw=engine.render(design_prompt("forest_elf"),print, sprite=False, preserve_alpha=False,
        size=SIZE,seed=SEED,steps=STEPS,guidance_scale=GUIDANCE,design_profile="forest_elf",design_variant=variant)
    actual=engine.last_run or {}
    raw.save(out/"raw.png")
    (out/"actual.json").write_text(json.dumps(actual,indent=2))
    if (actual.get("family")!="sdxl" or actual.get("mode")!="text" or actual.get("seed")!=SEED or
        actual.get("steps")!=STEPS or len(actual.get("denoising_trace",[]))!=STEPS or
        tuple(actual.get("size",()))!=SIZE or raw.size!=SIZE or actual.get("design_revision")!=REVISION or
        actual.get("design_variant")!=variant or (actual.get("conditioning") or {}).get("guidance_scale")!=GUIDANCE):
        raise RuntimeError("No matching actual SDXL independent design evidence")
    candidate,method,qc,errors=engine.matte_candidate(raw)
    candidate.save(out/"candidate.png")
    report={"trial":trial,"source_family":"klyvra_forest_elf_design","independent_generation":True,
        "independent_source":False, # Same design family; never count variants as new groups.
        "reference_used":False,"composition_draft":False,
        "approved_for_training":False,"approved_for_game":False,"rights_confirmed":False,
        "manual_review_required":True,"training_blockers":["manual_review_pending","same_design_family"],
        "actual":actual,"qc":qc,"matte_method":method,"matte_errors":errors,
        "candidate_sha256":sha(out/"candidate.png"),"raw_sha256":sha(out/"raw.png"),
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
    engine=LocalEngine(EngineConfig(family="sdxl",cpu_dtype=pre.get("selected_dtype","bfloat16"),
                                    model_variant="fp16",scheduler="dpmpp_2m_karras"))
    try:run_trial(engine,a.trial,out)
    finally:engine.release()

if __name__=="__main__":main()
