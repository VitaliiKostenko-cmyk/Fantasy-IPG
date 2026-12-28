"""Review-only seeded enclosed-background cleanup. No unbounded alpha edits."""
import numpy as np
from PIL import Image
from scipy.ndimage import binary_propagation,median_filter

def remove_seeded_hole(raw,candidate,box,seed,tolerance=24):
    raw=raw.convert("RGBA");candidate=candidate.convert("RGBA")
    if raw.size!=candidate.size or raw.getchannel("A").getextrema()!=(255,255):raise ValueError("Opaque source and matching matte required")
    rgb=np.array(raw)[:,:,:3].astype(float);c=np.array(candidate)
    if not np.array_equal(rgb,c[:,:,:3]):raise ValueError("Matte RGB provenance mismatch")
    h,w=rgb.shape[:2];x,y,X,Y=box;sx,sy=seed
    if not (0<x<sx<X<w and 0<y<sy<Y<h and 5<=tolerance<=24):raise ValueError("Invalid seed, box, or tolerance")
    if (X-x)*(Y-y)>.04*w*h:raise ValueError("Review region too large")
    alpha=c[:,:,3];l,r=max(2,w//32),max(4,w//16)
    if (alpha[:,l:r]>=128).any() or (alpha[:,-r:-l]>=128).any():raise ValueError("Side samples intersect foreground")
    left=np.median(rgb[:,l:r],axis=1);right=np.median(rgb[:,-r:-l],axis=1)
    if np.quantile(np.max(abs(left-right),axis=1),.99)>20:raise ValueError("Backdrop not sufficiently uniform")
    left=median_filter(left,size=(5,1));right=median_filter(right,size=(5,1))
    t=np.linspace(0,1,w)[None,:,None]
    bg=left[:,None,:]*(1-t)+right[:,None,:]*t
    dist=np.max(abs(rgb-bg),axis=2)
    if np.quantile(np.concatenate((dist[:,:l].ravel(),dist[:,-l:].ravel())),.95)>10:raise ValueError("Side holdout does not support background estimate")
    possible=np.zeros((h,w),bool);possible[y:Y,x:X]=dist[y:Y,x:X]<=tolerance
    s=np.zeros((h,w),bool);s[sy,sx]=True
    if not possible[sy,sx] or alpha[sy,sx]==0:raise ValueError("Seed does not identify retained background")
    hit=binary_propagation(s,mask=possible)
    # The selected gap must not run out of the manually reviewed box.
    if hit[y,:].any() or hit[Y-1,:].any() or hit[:,x].any() or hit[:,X-1].any():raise ValueError("Background region escapes review box")
    changed=hit&(alpha>0)
    if changed.sum()<5 or changed.sum()>.025*max(1,(alpha>=128).sum()):raise ValueError("Hole change exceeds supported limits")
    out=c.copy();out[:,:,3][changed]=0
    if np.any(out[:,:,:3]!=c[:,:,:3]) or np.any(out[:,:,3][~changed]!=alpha[~changed]):raise RuntimeError("Unbounded changes")
    return Image.fromarray(out),{"method":"seeded_enclosed_backdrop_v1","box":list(box),"seed":list(seed),"pixels_removed":int(changed.sum()),"majority_removed":int((changed&(alpha>=128)).sum()),"rgb_preserved":True,"review_only":True,"manual_review_required":True}

def main():
    import argparse,json,hashlib
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument("prior");p.add_argument("out");a=p.parse_args()
    prior,out=Path(a.prior),Path(a.out);out.mkdir(parents=True,exist_ok=False)
    raw,candidate=prior/"raw.png",prior/"candidate.png"
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    if sha(raw)!="97383029f767b39b4f720a0b3cfb6e3bac11a58aad9c0b0a4078f21ca1e477fc" or sha(candidate)!="37cae722de8eb2323ae8540d1c2cde7e6cd0031ee7b7c4ae6b0a09e9dccf2d87":raise ValueError("Exact matte replay artifacts required")
    with Image.open(raw) as r, Image.open(candidate) as m:
        outim,audit=remove_seeded_hole(r,m,(360,285,425,360),(390,315))
    outim.save(out/"candidate.png")
    audit.update(raw_sha256=sha(raw),parent_matte_sha256=sha(candidate),candidate_sha256=sha(out/"candidate.png"),approved_for_training=False,approved_for_game=False)
    (out/"review.json").write_text(json.dumps(audit,indent=2))
if __name__=="__main__":main()
