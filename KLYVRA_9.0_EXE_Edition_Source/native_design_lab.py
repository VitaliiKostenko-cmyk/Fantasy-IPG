"""Checkpoint-specific original, clothed adult illustration tests.

Keep previous cel trials intact. Native guard tests the model card's portrait
resolution, while the forest trial retains the old resolution and seed.
No existing game art, external character name or training-source promotion.
"""
import argparse
import hashlib
import json
from pathlib import Path

from cel_design_lab import ANIME
REVISION = "original_anime_illustration_v3"
VARIANT = "native_anime"
SCHEDULER = "euler_ancestral"
STEPS = 24
CFG = 6.0
TRIALS = {
    "native-forest": ("forest_elf", (640, 960), 412),
    "native-guard": ("guard", (832, 1216), 733),
}
# No "game sprite", "pixel", or other positive low-detail tags.
PROMPTS = {
    "forest_elf": "masterpiece, best quality, very aesthetic, absurdres, adult elf woman, solo, full body, centered, dark green braided hair, amber eyes, pointed ears, sage tunic, brown trousers, leather boots, detailed eyes, refined lineart, cel shading, pink backdrop, wide margins",
    "guard": "masterpiece, best quality, very aesthetic, absurdres, adult woman, solo, full body, centered, short indigo hair, gray eyes, navy quilted gambeson, silver pauldrons, dark trousers, black boots, detailed eyes, refined lineart, cel shading, pink backdrop, wide margins",
}
NEGATIVE = "nsfw, nude, child, chibi, pixel art, lowres, jagged lines, thick outlines, flat mannequin, bad anatomy, extra fingers, malformed hands, worst quality, low quality, cropped, weapon, scenery, shadow, text, watermark"


def conditioning(pipe, profile):
    prompt = PROMPTS[profile]
    result = {}
    for suffix, tok in (("", getattr(pipe, "tokenizer", None)), ("_2", getattr(pipe, "tokenizer_2", None))):
        if tok is None:
            raise ValueError("Native illustration requires both SDXL tokenizers")
        for value in (prompt, NEGATIVE):
            if len(tok.encode(value, add_special_tokens=False)) > tok.model_max_length - tok.num_special_tokens_to_add(pair=False):
                raise ValueError("Native illustration exceeds actual CLIP token budget")
        result["prompt"+suffix] = prompt
        result["negative_prompt"+suffix] = NEGATIVE
    return result


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_trial(engine, trial, out, segmenter=None):
    from character_profiles import profile_record, profile_sha256
    from native_matte import evaluate_mattes
    profile, size, seed = TRIALS[trial]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    raw = engine.render(PROMPTS[profile], print, sprite=False, preserve_alpha=False,
                        size=size, seed=seed, steps=STEPS, guidance_scale=CFG,
                        design_profile=profile, design_variant=VARIANT)
    actual = engine.last_run or {}
    raw.save(out/"raw.png")
    (out/"actual.json").write_text(json.dumps(actual,indent=2))
    cond = actual.get("conditioning") or {}
    if (actual.get("family")!="sdxl" or actual.get("model")!=ANIME or actual.get("mode")!="text"
        or actual.get("seed")!=seed or tuple(actual.get("size",()))!=size or raw.size!=size
        or actual.get("steps")!=STEPS or len(actual.get("denoising_trace",[]))!=STEPS
        or actual.get("scheduler")!=SCHEDULER or actual.get("scheduler_class")!="EulerAncestralDiscreteScheduler"
        or actual.get("design_revision")!=REVISION or actual.get("design_variant")!=VARIANT
        or actual.get("design_profile")!=profile or cond.get("guidance_scale")!=CFG
        or any(cond.get(k)!=PROMPTS[profile] for k in ("prompt","prompt_2"))
        or any(cond.get(k)!=NEGATIVE for k in ("negative_prompt","negative_prompt_2"))):
        raise RuntimeError("No matching actual native SDXL illustration evidence")
    # Do not retain ~7 GiB of diffusion weights during ONNX segmentation.
    engine.release()
    candidate, method, qc, audit = evaluate_mattes(raw,out,segmenter=segmenter)
    candidate.save(out/"candidate.png")
    report = dict(trial=trial, profile=profile, profile_sha256=profile_sha256(profile),
                  source_family=profile_record(profile)["source_family"],
                  independent_source=False, reference_used=False, composition_draft=False,
                  approved_for_training=False, rights_confirmed=False, approved_for_game=False,
                  manual_review_required=True, training_blockers=["manual_review_pending","rights_pending","same_design_family"],
                  actual=actual, qc=qc, matte_method=method, matte_audit=audit,
                  raw_sha256=sha(out/"raw.png"),candidate_sha256=sha(out/"candidate.png"),
                  technical_status="needs_art_review" if qc.get("passed") else "rejected")
    (out/"review.json").write_text(json.dumps(report,indent=2))
    return report


def main():
    from cpu_preflight import probe
    from local_engine import EngineConfig, LocalEngine
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial",choices=TRIALS)
    p.add_argument("output")
    args=p.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    pre=probe();(out/"preflight.json").write_text(json.dumps(pre,indent=2))
    if pre.get("error") and not pre.get("cuda_available"):
        raise RuntimeError(pre["error"])
    engine=LocalEngine(EngineConfig(family="sdxl",model=ANIME,
                       cpu_dtype=pre.get("selected_dtype","bfloat16"),scheduler=SCHEDULER))
    try:
        return run_trial(engine,args.trial,out)
    finally:
        engine.release()

if __name__=="__main__":
    main()
