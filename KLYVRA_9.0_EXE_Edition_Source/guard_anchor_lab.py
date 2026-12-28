"""Pose-anchored SDXL A/B for the original adult guard. Never auto-promote.

Input is the verified rejected wide profile, not an external character.
A narrow colour-only correction preconditions the mismatched purple boot.
The entire frame is fit with margins; SDXL still generates the full raster.
"""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_propagation
from guard_view_lab import ANIME,SCHEDULER,CFG,SCALE,ANCHOR_TRIALS,file_sha,validate_actual
from guard_wide_lab import memory
from native_matte import evaluate_mattes

RAW_SHA="9e221a8e6b2f923306d97b91319d34711e960b4f5f0eec02b83a4fef5c5217ea"
IDENTITY_SHA="c91b51447657470afc0a21a085d045a8d2f7f67ec4e3180f14c009d50e50430a"
FRAME=(640,960)

def load_source(folder):
    p=Path(folder);raw=p/"raw.png";identity=p/"identity_full.png"
    if file_sha(raw)!=RAW_SHA or file_sha(identity)!=IDENTITY_SHA:
        raise ValueError("Expected exact previous full-profile and identity artifacts")
    with Image.open(raw) as r, Image.open(identity) as i:
        if r.size!=FRAME or i.size!=(768,768) or r.mode!="RGB" or i.mode!="RGB":
            raise ValueError("Anchor source dimensions or mode mismatch")
        return r.copy(),i.copy()

def repaired_guide(raw):
    if raw.mode!="RGB" or raw.size!=FRAME:raise ValueError("Expected portrait RGB")
    a=np.asarray(raw,dtype=np.int16);r,g,b=np.moveaxis(a,2,0)
    # Verified purple boot (seed in its dark body) + connected matching pixels.
    roi=np.zeros(r.shape,bool);roi[600:950,75:270]=True
    match=roi&(b-r>=13)&(b-g>=25)&(g<145)&(r<175)
    seed=np.zeros(r.shape,bool);seed[750,180]=True
    if not match[750,180]:raise ValueError("Boot colour seed not found")
    hits=binary_propagation(seed,mask=match)
    if not 3000<=hits.sum()<=34000:raise ValueError("Boot guide size outside review bounds")
    corrected=a.copy()
    # Compress tint and luminance towards a dark neutral leather palette.
    v=np.rint(np.clip((r*0.21+g*0.72+b*0.07)-32,0,180)*.85+8).astype(np.int16)
    for ch,delta in enumerate((0,0,3)):corrected[:,:,ch][hits]=(v+delta)[hits]
    if np.any(corrected[~hits]!=a[~hits]):raise RuntimeError("Unbounded guide change")
    # The predecessor has a shallow stylized ground shadow. Only suppress
    # light, low-saturation lavender pixels in the verified ground region.
    ground=np.zeros(r.shape,bool);ground[900:952,153:519]=True
    side=np.median(np.concatenate((a[:,:30,:],a[:,-30:,:]),axis=1),axis=1)
    shadow=ground&(r>=170)&(g>=160)&(b>=175)&((b-g)<45)&((r-g)<40)&(r<side[:,0,None]-6)
    if np.count_nonzero(shadow)>14000:raise ValueError("Shadow selection exceeds bound")
    corrected[shadow]=np.broadcast_to(side[:,None,:],a.shape)[shadow].astype(np.int16)
    if np.any(corrected[~(hits|shadow)]!=a[~(hits|shadow)]):raise RuntimeError("Unbounded reference edits")
    # Fit *entire* prior frame; do not stretch/clamp feet or crop the face.
    fixed=Image.fromarray(corrected.astype(np.uint8))
    scale=.88;dims=tuple(round(n*scale) for n in FRAME)
    bg=tuple(np.median(np.concatenate((a[:,0:20,:].reshape(-1,3),a[:,-20:,:].reshape(-1,3))),axis=0).astype(int))
    ref=Image.new("RGB",FRAME,bg);pos=tuple((n-d)//2 for n,d in zip(FRAME,dims))
    ref.paste(fixed.resize(dims,Image.Resampling.LANCZOS),pos)
    return ref,Image.fromarray(hits.astype(np.uint8)*255),{"boot_guide_pixels":int(hits.sum()),"ground_guide_pixels":int(shadow.sum()),"guide_scale":scale,"guide_placement":[*pos,pos[0]+dims[0],pos[1]+dims[1]],"outside_boot_unchanged_before_fit":True}

def run(engine,trial,out,source,segmenter=None):
    spec=ANCHOR_TRIALS[trial];out=Path(out);out.mkdir(parents=True,exist_ok=True)
    raw_before,ident=source;ref,selection,prep=repaired_guide(raw_before)
    ref.save(out/"pose_guide.png");selection.save(out/"boot_guide_selection.png")
    identity=ident if spec["ip"] else None
    if identity is not None:identity.save(out/"identity_full.png")
    raw=engine.render(spec["prompt"],print,reference=ref,identity=identity,size=spec["size"],steps=spec["steps"],
                      strength=spec["strength"],seed=spec["seed"],guidance_scale=CFG,sprite=False,preserve_alpha=False,guard_trial=trial)
    actual=engine.last_run or {};raw.save(out/"raw.png");(out/"actual.json").write_text(json.dumps(actual,indent=2))
    validate_actual(actual,trial,raw,ref,identity)
    before=memory(engine,actual);engine.release();after=memory(engine,actual)
    cand,method,qc,audit=evaluate_mattes(raw,out,segmenter=segmenter)
    cand.save(out/"candidate.png")
    report=dict(trial=trial,requested_view=spec["view"],actual=actual,guide_preparation=prep,
        parent_profile_sha256=RAW_SHA,parent_identity_sha256=IDENTITY_SHA,reference_used=True,
        source_family="klyvra_guard_design",independent_source=False,approved_for_game=False,approved_for_training=False,rights_confirmed=False,
        identity_verified=False,anatomy_verified=False,style_verified=False,view_verified=False,manual_review_required=True,
        release_memory={"before":before,"after":after},qc=qc,matte_method=method,matte_audit=audit,
        raw_sha256=file_sha(out/"raw.png"),candidate_sha256=file_sha(out/"candidate.png"),
        technical_status="needs_art_review" if qc["passed"] else "rejected")
    (out/"review.json").write_text(json.dumps(report,indent=2));return report

def main():
    from cpu_preflight import probe
    from local_engine import EngineConfig,LocalEngine
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("trial",choices=ANCHOR_TRIALS);p.add_argument("out");p.add_argument("--prior",required=True)
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    pre=probe();(out/"preflight.json").write_text(json.dumps(pre,indent=2))
    if pre.get("error") and not pre.get("cuda_available"):raise RuntimeError(pre["error"])
    spec=ANCHOR_TRIALS[a.trial];source=load_source(a.prior)
    e=LocalEngine(EngineConfig(family="sdxl",model=ANIME,scheduler=SCHEDULER,cpu_dtype=pre.get("selected_dtype","bfloat16"),ip_scale=spec.get("ip_scale",SCALE)))
    try:run(e,a.trial,out,source)
    finally:e.release()
if __name__=="__main__":main()
