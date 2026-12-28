"""Full-frame guard identity experiments; original derivative, not an independent source."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
from guard_view_lab import ANIME,SCHEDULER,CFG,WIDE_TRIALS,SCALE,file_sha,pixel_sha,validate_actual
from native_matte import evaluate_mattes

# Verified predecessor artifacts from run 52320363726; never accept arbitrary files.
EYES_SHA="17ca44184b532174024eed30277f81feacd6557dfaf7afb9a9bd4c9876d8e83c"
FRINGE_SHA="2f1785a389dcd2a3d165094bc2a8d0c6bc6d24e618cc044cf7ca5a81e6d154d1"
FRAME=(832,1216)
BACKGROUND=(238,166,218)
def load_source(eyes,matte):
    if file_sha(eyes)!=EYES_SHA or file_sha(matte)!=FRINGE_SHA:
        raise ValueError("Expected exact neutral-eye and fringe predecessor artifacts")
    with Image.open(eyes) as e, Image.open(matte) as m:
        if e.size!=FRAME or m.size!=FRAME or e.mode!="RGBA" or m.mode!="RGBA":
            raise ValueError("Native predecessor mismatch")
        a,b=np.asarray(e),np.asarray(m)
        if np.any(b[:,:,3]>a[:,:,3]) or np.any((a[:,:,3]>=128)!=(b[:,:,3]>=128)):
            raise ValueError("Fringe variant must preserve majority foreground")
        d=np.any(a[:,:,:3]!=b[:,:,:3],axis=2)
        if d.sum()!=2301 or np.any(d & (a[:,:,3]!=255)):
            raise ValueError("Unexpected RGB difference between source variants")
        result=e.copy();result.putalpha(m.getchannel("A"))
        return result

def full_frame(source,size,occupancy=.83):
    """Fit the complete RGBA subject, no crop or stretch; even top/bottom margins."""
    if source.mode!="RGBA":raise ValueError("RGBA required")
    box=source.getchannel("A").getbbox()
    if not box or any(v<1 for v in size):raise ValueError("Empty source or invalid frame")
    fg=source.crop(box)
    scale=min(size[0]*.80/fg.width,size[1]*occupancy/fg.height)
    dims=tuple(max(1,round(n*scale)) for n in fg.size)
    fg=fg.resize(dims,Image.Resampling.LANCZOS)
    canvas=Image.new("RGBA",size,(*BACKGROUND,255))
    pos=((size[0]-dims[0])//2,(size[1]-dims[1])//2)
    canvas.alpha_composite(fg,pos)
    return canvas.convert("RGB"),{"source_box":list(box),"placed_box":[*pos,pos[0]+dims[0],pos[1]+dims[1]],"scale":scale,"source_size":list(source.size)}

def memory(engine,actual):
    import psutil
    return {"rss_mib":round(psutil.Process().memory_info().rss/2**20,2),
            "vram":engine._vram_measure(actual["device"]) if actual.get("device") not in (None,"cpu") and hasattr(engine,"_vram_measure") else None}

def run(engine,trial,out,source,segmenter=None):
    spec=WIDE_TRIALS[trial];out=Path(out);out.mkdir(parents=True,exist_ok=True)
    # The square CLIP input contains the entire figure, not an upper-body crop.
    # The edit reference is separately fit to the portrait canvas.
    reference,layout=full_frame(source,spec["size"])
    reference.save(out/"framed_source.png")
    ident,ident_layout=full_frame(source,(768,768),.90)
    identity=ident if spec["ip"] else None
    if identity is not None:identity.save(out/"identity_full.png")
    ref=reference if spec["mode"]=="edit" else None
    args=dict(reference=ref,identity=identity,size=spec["size"],steps=spec["steps"],seed=spec["seed"],guidance_scale=CFG,sprite=False,preserve_alpha=False,guard_trial=trial)
    if "strength" in spec:args["strength"]=spec["strength"]
    raw=engine.render(spec["prompt"],print,**args)
    actual=engine.last_run or {};raw.save(out/"raw.png");(out/"actual.json").write_text(json.dumps(actual,indent=2))
    validate_actual(actual,trial,raw,ref,identity)
    before=memory(engine,actual);engine.release();after=memory(engine,actual)
    cand,method,qc,audit=evaluate_mattes(raw,out,segmenter=segmenter)
    cand.save(out/"candidate.png")
    report=dict(trial=trial,requested_view=spec["view"],actual=actual,
        framing=layout,identity_framing=ident_layout if identity is not None else None,
        reference_used=True,parent_eye_sha256=EYES_SHA,parent_matte_sha256=FRINGE_SHA,
        source_family="klyvra_guard_design",independent_source=False,
        approved_for_training=False,approved_for_game=False,rights_confirmed=False,
        identity_verified=False,anatomy_verified=False,style_verified=False,view_verified=False,
        manual_review_required=True,release_memory={"before":before,"after":after},
        qc=qc,matte_method=method,matte_audit=audit,raw_sha256=file_sha(out/"raw.png"),
        candidate_sha256=file_sha(out/"candidate.png"),technical_status="needs_art_review" if qc["passed"] else "rejected")
    (out/"review.json").write_text(json.dumps(report,indent=2))
    return report

def main():
    from cpu_preflight import probe
    from local_engine import EngineConfig,LocalEngine
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("trial",choices=WIDE_TRIALS);p.add_argument("out");p.add_argument("--eyes",required=True);p.add_argument("--matte",required=True)
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    pre=probe();(out/"preflight.json").write_text(json.dumps(pre,indent=2))
    if pre.get("error") and not pre.get("cuda_available"):raise RuntimeError(pre["error"])
    source=load_source(a.eyes,a.matte);spec=WIDE_TRIALS[a.trial]
    e=LocalEngine(EngineConfig(family="sdxl",model=ANIME,scheduler=SCHEDULER,cpu_dtype=pre.get("selected_dtype","bfloat16"),ip_scale=spec.get("ip_scale",SCALE)))
    try:run(e,a.trial,out,source)
    finally:e.release()
if __name__=="__main__":main()
