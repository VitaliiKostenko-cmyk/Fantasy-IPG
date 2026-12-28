"""Controlled original guard A/B: native img2img polish and matched profile A/B.
Reference is our own prior SDXL output, hash-checked. No game screenshot or
independent LoRA sample is inferred from a derivative. Visual review is mandatory.
"""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image
from native_design_lab import ANIME, SCHEDULER, CFG, NEGATIVE

REVISION = "original_guard_identity_v1"
PARENT_RAW = "871d530d07e0c8d5ab8387fa3389a3a72d79a96f13c116a0ab8442765f1267e3"
PARENT_MATTE = "6b91b817dcbed33345fa43c27981c3d69ef004fc2bfe499fa3045a197387ac59"
PARENT_SIZE = (832,1216)
IDENTITY_BOX = (238,45,607,525)
SCALE=.65
COMMON = "masterpiece, best quality, very aesthetic, adult woman, solo, full body"
COSTUME = "indigo bob, gray eyes, navy quilted gambeson, gold clasps, gray trousers, black tall boots"
FINISH = "refined lineart, detailed eyes, cel shading, pink backdrop, wide margins"
PROFILE_PROMPT = f"{COMMON}, side profile, facing left, {COSTUME}, {FINISH}"
POLISH_PROMPT = f"{COMMON}, balanced stance, {COSTUME}, {FINISH}, fabric folds"
TRIALS = {
    "guard-polish": dict(mode="edit",size=PARENT_SIZE,steps=26,strength=.38,seed=733,prompt=POLISH_PROMPT,view="original_pose",ip=False),
    "guard-text-profile": dict(mode="text",size=(640,960),steps=24,seed=757,prompt=PROFILE_PROMPT,view="left_profile",ip=False),
    "guard-ip-profile": dict(mode="text",size=(640,960),steps=24,seed=757,prompt=PROFILE_PROMPT,view="left_profile",ip=True),
}

# Same source, resolution and seed; only the denoising strength differs.
FACE_PROMPT = "masterpiece, best quality, adult woman, close-up portrait, indigo bob, grey blue eyes, clear pupils, fine eyelashes, natural nose and lips, calm expression, clean thin lineart, two tone cel shading"
FACE_NEGATIVE = "nsfw, nude, child, chibi, pixel art, photo, 3d, bad anatomy, crossed eyes, malformed eyes, extra eyes, blurry eyes, thick outlines, lowres, watermark, text"
FACE_TRIALS = {
    "guard-face-gentle":dict(mode="edit",size=(512,512),steps=20,strength=.40,seed=919,prompt=FACE_PROMPT,view="original_pose",ip=False,negative=FACE_NEGATIVE),
    "guard-face-strong":dict(mode="edit",size=(512,512),steps=20,strength=.55,seed=919,prompt=FACE_PROMPT,view="original_pose",ip=False,negative=FACE_NEGATIVE),
    "guard-face-neutral":dict(mode="edit",size=(512,512),steps=22,strength=.46,seed=919,
        prompt="masterpiece, best quality, adult woman, close-up portrait, indigo bob, silver gray irises, dark pupils, restrained catchlights, delicate lashes, natural features, calm expression, clean thin lineart, two tone cel shading",
        view="original_pose",ip=False,negative="nsfw, nude, child, chibi, pixel art, photo, 3d, crossed eyes, malformed eyes, extra eyes, cyan eyes, glowing eyes, neon colors, pink nose, lipstick, distorted pupils, blurry, watermark, text",eyes_only=True),

}
# Full-frame conditioning: explicitly avoid the prior close-cropped torso reference.
WIDE_NEGATIVE = "nsfw, nude, child, chibi, portrait, close-up, cropped, cut off feet, missing limbs, bad anatomy, extra fingers, pixel art, photorealism, 3d, thick outlines, scenery, text, watermark"
WIDE_COSTUME = "adult woman, indigo bob, gray eyes, navy quilted gambeson, gold clasps, gray trousers, black knee boots"
WIDE_FRAME = "full body, head to toe, entire figure, both boots visible, centered, wide margins"
WIDE_FINISH = "clean lineart, two tone cel shading, fabric folds, plain pink backdrop, masterpiece"
WIDE_TRIALS = {
    "guard-wide-profile": dict(mode="text",size=(640,960),steps=22,seed=757,
        prompt=f"{WIDE_FRAME}, standing side profile facing left, {WIDE_COSTUME}, {WIDE_FINISH}",
        view="left_profile",ip=True,ip_scale=.55,negative=WIDE_NEGATIVE),
    "guard-wide-polish": dict(mode="edit",size=(640,960),steps=24,strength=.43,seed=919,
        prompt=f"{WIDE_FRAME}, relaxed balanced stance, {WIDE_COSTUME}, {WIDE_FINISH}",
        view="original_pose",ip=False,negative=WIDE_NEGATIVE),
}

# One repaired original pose guide, fixed seed/resolution/strength, optional
# full-frame IP identity. A/B changes only the conditioning method.
ANCHOR_PROMPT = "masterpiece, full body, head to toe, side view, adult woman, indigo bob, gray eyes, navy quilted jacket, gold clasps, gray trousers, matching black leather boots, clean thin lineart, two tone cel shading, plain pink backdrop"
ANCHOR_NEGATIVE = "nsfw, nude, child, chibi, cropped, extra limbs, extra hands, mismatched boots, purple boots, ground shadow, blurry, 3d, photo, text, watermark"
ANCHOR_TRIALS = {
    "guard-anchor-edit":dict(mode="edit",size=(640,960),steps=24,strength=.42,seed=757,prompt=ANCHOR_PROMPT,negative=ANCHOR_NEGATIVE,view="left_profile",ip=False),
    "guard-anchor-ip":dict(mode="edit",size=(640,960),steps=24,strength=.42,seed=757,prompt=ANCHOR_PROMPT,negative=ANCHOR_NEGATIVE,view="left_profile",ip=True,ip_scale=.40),
    "guard-anchor-detail":dict(mode="edit",size=(640,960),steps=28,strength=.50,seed=757,
        prompt="masterpiece, full body, side view, adult woman, indigo bob, clear gray eye, defined nose, expressive face, navy quilted jacket, gold clasps, gray trousers, matching black boots, thin clean lineart, crisp cel shading, pink backdrop",
        negative=ANCHOR_NEGATIVE,view="left_profile",ip=False),
}

def trial_spec(trial):
    return (TRIALS | FACE_TRIALS | WIDE_TRIALS | ANCHOR_TRIALS)[trial]

def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def pixel_sha(image):
    return hashlib.sha256(image.convert("RGBA").tobytes()).hexdigest()

def load_parent(folder):
    root=Path(folder)
    raw,matte=root/"raw.png",root/"candidate.png"
    if file_sha(raw)!=PARENT_RAW or file_sha(matte)!=PARENT_MATTE:
        raise ValueError("Guard parent artifact hash mismatch")
    with Image.open(raw) as r, Image.open(matte) as m:
        if r.size!=PARENT_SIZE or m.size!=PARENT_SIZE or m.mode!="RGBA" or r.convert("RGB").tobytes()!=m.convert("RGB").tobytes():
            raise ValueError("Guard parent frame or RGB provenance mismatch")
        return r.convert("RGB"),m.copy()

def conditioning(pipe,trial):
    spec=trial_spec(trial);p=spec["prompt"];negative=spec.get("negative",NEGATIVE)
    result={}
    for suffix,tok in (("",getattr(pipe,"tokenizer",None)),("_2",getattr(pipe,"tokenizer_2",None))):
        if tok is None:raise ValueError("Guard trial requires both real tokenizers")
        for text in (p,negative):
            if len(tok.encode(text,add_special_tokens=False))>tok.model_max_length-tok.num_special_tokens_to_add(pair=False):
                raise ValueError("Guard trial exceeds actual CLIP token budget")
        result["prompt"+suffix]=p
        result["negative_prompt"+suffix]=negative
    return result

def validate_request(config,trial,prompt,reference,identity,size,steps,seed,strength,guidance_scale):
    spec=trial_spec(trial)
    if (config.family!="sdxl" or config.model!=ANIME or config.scheduler!=SCHEDULER or config.lora
        or prompt!=spec["prompt"] or tuple(size or ())!=spec["size"] or steps!=spec["steps"]
        or seed!=spec["seed"] or guidance_scale!=CFG or bool(reference is not None)!=(spec["mode"]=="edit")
        or bool(identity is not None)!=spec["ip"] or (spec["mode"]=="edit" and strength!=spec["strength"])
        or (spec["ip"] and (config.ip_variant!="base" or config.ip_scale!=spec.get("ip_scale",SCALE)))):
        raise ValueError("Guard trial does not match fixed A/B specification")

def validate_actual(actual,trial,raw,reference,identity):
    spec=trial_spec(trial);c=actual.get("conditioning") or {}
    expected_steps=int(spec["steps"]*spec["strength"]) if spec["mode"]=="edit" else spec["steps"]
    if (actual.get("family")!="sdxl" or actual.get("model")!=ANIME or actual.get("mode")!=spec["mode"]
        or actual.get("seed")!=spec["seed"] or tuple(actual.get("size",()))!=spec["size"] or raw.size!=spec["size"]
        or actual.get("steps")!=spec["steps"] or len(actual.get("denoising_trace",[]))!=expected_steps
        or actual.get("scheduler_class")!="EulerAncestralDiscreteScheduler" or actual.get("scheduler")!=SCHEDULER
        or actual.get("guard_trial")!=trial or actual.get("guard_revision")!=REVISION
        or actual.get("reference_pixel_sha256")!=(pixel_sha(reference) if reference is not None else None)
        or actual.get("identity_pixel_sha256")!=(pixel_sha(identity) if identity is not None else None)
        or actual.get("img2img_strength")!=spec.get("strength")
        or (actual.get("adapter_scales") or {}).get("identity")!=(spec.get("ip_scale",SCALE) if spec["ip"] else None)
        or actual.get("ip_variant")!=("base" if spec["ip"] else None)
        or c.get("guidance_scale")!=CFG or any(c.get(k)!=spec["prompt"] for k in ("prompt","prompt_2"))
        or any(c.get(k)!=spec.get("negative",NEGATIVE) for k in ("negative_prompt","negative_prompt_2"))):
        raise RuntimeError("Actual SDXL evidence does not match controlled guard trial")

def run_trial(engine,trial,out,parent,segmenter=None):
    from native_matte import evaluate_mattes
    spec=TRIALS[trial];out=Path(out);out.mkdir(parents=True,exist_ok=True)
    raw_parent,matte=parent
    identity=matte.crop(IDENTITY_BOX) if spec["ip"] else None
    reference=raw_parent if spec["mode"]=="edit" else None
    if identity is not None:identity.save(out/"identity_crop.png")
    args=dict(reference=reference,identity=identity,size=spec["size"],steps=spec["steps"],
              seed=spec["seed"],guidance_scale=CFG,sprite=False,preserve_alpha=False,guard_trial=trial)
    if "strength" in spec:args["strength"]=spec["strength"]
    raw=engine.render(spec["prompt"],print,**args)
    actual=engine.last_run or {}
    raw.save(out/"raw.png");(out/"actual.json").write_text(json.dumps(actual,indent=2))
    validate_actual(actual,trial,raw,reference,identity)
    engine.release() # release diffusion / image encoder before ONNX CPU mask
    cand,method,qc,audit=evaluate_mattes(raw,out,segmenter=segmenter)
    cand.save(out/"candidate.png")
    report=dict(trial=trial,requested_view=spec["view"],view_verified=False,identity_verified=False,
                reference_used=reference is not None or identity is not None,
                parent_raw_sha256=PARENT_RAW,parent_matte_sha256=PARENT_MATTE,source_family="klyvra_guard_design",
                independent_source=False,approved_for_training=False,approved_for_game=False,rights_confirmed=False,
                manual_review_required=True,training_blockers=["same_design_family","manual_art_training_review_pending"],
                actual=actual,qc=qc,matte_method=method,matte_audit=audit,raw_sha256=file_sha(out/"raw.png"),
                candidate_sha256=file_sha(out/"candidate.png"),technical_status="needs_art_review" if qc["passed"] else "rejected")
    (out/"review.json").write_text(json.dumps(report,indent=2));return report

def main():
    from cpu_preflight import probe
    from local_engine import EngineConfig,LocalEngine
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial",choices=TRIALS);p.add_argument("out");p.add_argument("--prior",required=True)
    args=p.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    pre=probe();(out/"preflight.json").write_text(json.dumps(pre,indent=2))
    if pre.get("error") and not pre.get("cuda_available"):raise RuntimeError(pre["error"])
    parent=load_parent(args.prior)
    engine=LocalEngine(EngineConfig(family="sdxl",model=ANIME,cpu_dtype=pre.get("selected_dtype","bfloat16"),
                                   scheduler=SCHEDULER,ip_scale=SCALE,cache_identity_embeddings=False))
    try:run_trial(engine,args.trial,out,parent)
    finally:engine.release()

if __name__=="__main__":main()
