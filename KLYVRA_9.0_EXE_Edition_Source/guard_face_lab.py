"""Review-only crop refinements from the independently generated KLYVRA guard.

Render actual SDXL img2img crops at 512²; only a feathered facial selection is
composited onto the native transparent sprite. All silhouette, hair outside
selection, costume and pixels outside the selection stay exactly unchanged.
"""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageChops, ImageDraw, ImageFilter
import numpy as np
from guard_view_lab import ANIME, SCHEDULER, CFG, file_sha, pixel_sha, validate_actual

RAW_SHA="67cd3957d82699da0009e5efb14ff062fe9a2d39b09401c4de1a1b5ddb52b719"
MATTE_SHA="eddb2dd7e08038ea6a07be3dafde1e4c4ba1b16a14750f316848222ce1a5c169"
FRAME=(832,1216)
CROP=(270,44,510,284)
# Original native coordinates, manually located facial features (not hairstyle).
REGIONS=((340,155,376,185),(406,166,435,191),(370,186,405,224))
FEATHER=2

def load_source(folder):
    p=Path(folder)
    a,b=p/"raw.png",p/"candidate.png"
    if file_sha(a)!=RAW_SHA or file_sha(b)!=MATTE_SHA:
        raise ValueError("Polished guard source hash mismatch")
    with Image.open(a) as raw,Image.open(b) as matte:
        if raw.size!=FRAME or matte.size!=FRAME or matte.mode!="RGBA" or raw.convert("RGB").tobytes()!=matte.convert("RGB").tobytes():
            raise ValueError("Guard source frame and RGB mismatch")
        return raw.convert("RGB"),matte.copy()

def facial_mask(source,regions=REGIONS):
    if source.mode!="RGBA" or source.size!=FRAME:
        raise ValueError("Expected exact native RGBA frame")
    selected=Image.new("L",FRAME)
    d=ImageDraw.Draw(selected)
    for region in regions: d.ellipse(region,fill=255)
    # Feather in a bounded support; mask never changes antialiased silhouette.
    selected=selected.filter(ImageFilter.GaussianBlur(FEATHER))
    return ImageChops.multiply(selected,source.getchannel("A").point(lambda v:255 if v==255 else 0))

def compose(source,generated,regions=REGIONS):
    if generated.size!=(512,512):
        raise ValueError("Unexpected generated crop dimensions")
    mask=facial_mask(source,regions)
    original=source.crop(CROP)
    detail=generated.convert("RGBA").resize(original.size,Image.Resampling.LANCZOS)
    detail.putalpha(original.getchannel("A"))
    out=source.copy()
    out.paste(Image.composite(detail,original,mask.crop(CROP)),CROP[:2])
    a,b=np.asarray(source),np.asarray(out)
    diff=np.any(a!=b,axis=2)
    outside=int(np.count_nonzero(diff & (np.asarray(mask)==0)))
    alpha=bool(np.array_equal(a[:,:,3],b[:,:,3]))
    if outside or not alpha or not np.any(diff):
        raise RuntimeError("Face edit failed bounded-pixel invariants")
    return out,mask,{"changed_pixels": int(np.count_nonzero(diff)),
        "outside_mask_changed_pixels":outside,"alpha_unchanged":alpha,
        "mask_nonzero_pixels":int(np.count_nonzero(np.asarray(mask))),
        "native_dimensions":list(FRAME),"crop_box":list(CROP),
        "regions":[list(r) for r in regions]}

def run(engine,trial,out,source):
    from guard_view_lab import FACE_TRIALS
    spec=FACE_TRIALS[trial]; out=Path(out);out.mkdir(parents=True,exist_ok=True)
    raw,matte=source
    # Resize an exact square context before diffusion, so the output is stored
    # at its actual generation resolution rather than an engine-downsample.
    reference=raw.crop(CROP).resize(spec["size"],Image.Resampling.LANCZOS)
    reference.save(out/"crop_before.png")
    gen=engine.render(spec["prompt"],print,reference=reference,size=spec["size"],steps=spec["steps"],
                      strength=spec["strength"],seed=spec["seed"],guidance_scale=CFG,
                      sprite=False,preserve_alpha=False,guard_trial=trial)
    actual=engine.last_run or {};gen.save(out/"crop_generated.png")
    (out/"actual.json").write_text(json.dumps(actual,indent=2))
    validate_actual(actual,trial,gen,reference,None)
    # Release diagnostic snapshots are specific to the actual device; CPU
    # memory is never passed off as VRAM. Measurements are advisory only.
    def memory_snapshot():
        import psutil
        rss=round(psutil.Process().memory_info().rss/2**20,2)
        vram=engine._vram_measure(actual["device"]) if actual.get("device") not in (None,"cpu") and hasattr(engine,"_vram_measure") else None
        return {"rss_mib":rss,"vram":vram}
    memory_before=memory_snapshot();engine.release();memory_after=memory_snapshot()
    cand,mask,info=compose(matte,gen,REGIONS[:2] if spec.get("eyes_only") else REGIONS)
    cand.save(out/"candidate.png");mask.save(out/"selection.png")
    report=dict(info,trial=trial,actual=actual,release_memory={"before":memory_before,"after":memory_after},source_raw_sha256=RAW_SHA,source_matte_sha256=MATTE_SHA,
          candidate_sha256=file_sha(out/"candidate.png"),source_family="klyvra_guard_design",
          independent_source=False,identity_verified=False,anatomy_verified=False,style_verified=False,
          approved_for_game=False,approved_for_training=False,rights_confirmed=False,manual_review_required=True)
    (out/"review.json").write_text(json.dumps(report,indent=2))
    return report

def main():
    from cpu_preflight import probe
    from local_engine import EngineConfig, LocalEngine
    from guard_view_lab import FACE_TRIALS
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial",choices=FACE_TRIALS);p.add_argument("out");p.add_argument("--prior",required=True)
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    pre=probe();(out/"preflight.json").write_text(json.dumps(pre,indent=2))
    if pre.get("error") and not pre.get("cuda_available"):raise RuntimeError(pre["error"])
    source=load_source(a.prior)
    e=LocalEngine(EngineConfig(family="sdxl",model=ANIME,cpu_dtype=pre.get("selected_dtype","bfloat16"),scheduler=SCHEDULER))
    try: run(e,a.trial,out,source)
    finally:e.release()
if __name__=="__main__":main()
