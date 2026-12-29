"""Conservative alpha-only despill for a verified near-flat backdrop.

Estimate the row-by-row color from unobstructed inset strips. Change only
low-alpha, background-matching pixels connected to the transparent exterior.
Never change opaque or majority-foreground pixels, RGB, or frame size.
"""
import numpy as np
from PIL import Image

def trim_low_alpha_backdrop(raw,candidate):
    from scipy.ndimage import binary_propagation, median_filter
    raw=raw.convert("RGBA");candidate=candidate.convert("RGBA")
    if raw.size!=candidate.size or min(raw.size)<128 or raw.getchannel("A").getextrema()!=(255,255):
        raise ValueError("Requires matching original opaque source and candidate")
    rgb=np.asarray(raw)[:,:,:3].astype(np.float64)
    if not np.array_equal(rgb,np.asarray(candidate)[:,:,:3]):
        raise ValueError("Candidate RGB must match raw diffusion pixels")
    h,w=rgb.shape[:2]; alpha=np.asarray(candidate.getchannel("A"))
    l,r=int(w*.03),int(w*.07); rr,rl=w-r,w-l
    if np.any(alpha[:,l:r]>=128) or np.any(alpha[:,rr:rl]>=128):
        raise ValueError("Inset backdrop contaminated by supported foreground")
    left=np.median(rgb[:,l:r],axis=1);right=np.median(rgb[:,rr:rl],axis=1)
    # estimate only near-flat backgrounds; smooth side estimates without
    # absorbing edge artifacts at the last rows.
    if np.quantile(np.max(np.abs(left-right),axis=1),.99)>20:
        raise ValueError("Backdrop varies too strongly across each row")
    left=median_filter(left,size=(5,1),mode="nearest")
    right=median_filter(right,size=(5,1),mode="nearest")
    x=np.clip((np.arange(w)-(l+r-1)/2)/(w-l-r+1),0,1)[None,:,None]
    bg=left[:,None,:]*(1-x)+right[:,None,:]*x
    dist=np.max(np.abs(rgb-bg),axis=2)
    # Validate unseen opposite side strips as well as inset training strips.
    n=max(3,int(w*.02))
    if np.quantile(np.concatenate((dist[:,:n].ravel(),dist[:,-n:].ravel())),.99)>20:
        raise ValueError("Side holdout reveals textured backdrop")
    if np.quantile(np.concatenate((dist[:,:n].ravel(),dist[:,l:r].ravel(),dist[:,rr:rl].ravel())),.95)>9:
        raise ValueError("Backdrop color estimation unstable")
    plausible=(alpha==0)|((alpha<128)&(dist<=14))
    seed=np.zeros(alpha.shape,dtype=bool)
    seed[0,:]=plausible[0,:];seed[-1,:]=plausible[-1,:]
    seed[:,0]=plausible[:,0];seed[:,-1]=plausible[:,-1]
    exterior=binary_propagation(seed,mask=plausible)
    remove=exterior & (alpha>0)&(alpha<128)&(dist<=14)
    if remove.sum()>.015*max(1,np.count_nonzero(alpha>=128)):
        raise ValueError("Fringe removal exceeds conservative foreground-relative limit")
    outalpha=alpha.copy();outalpha[remove]=0
    out=candidate.copy();out.putalpha(Image.fromarray(outalpha))
    if not np.array_equal(alpha>=128,outalpha>=128):
        raise RuntimeError("Foreground silhouette changed")
    return out,{"method":"row_inset_fringe_trim_v1","pixels_removed":int(remove.sum()),
               "low_alpha_only":True,"majority_foreground_unchanged":True,
               "rgb_preserved":True,"manual_review_required":True,"threshold":14}


def clear_negligible_alpha(source):
    """Explicit matte/export operation, never an inpainting side effect.

    Alpha 1 and 2 are invisible to normal compositing but appear as colored
    dust in thresholded sprite previews and masks. Clear only this tiny
    coverage, without changing RGB, the alpha >=3 contour, or a source file.
    """
    im=source.convert("RGBA")
    alpha=im.getchannel("A")
    hist=alpha.histogram()
    cleaned=alpha.point(lambda value:0 if value<=2 else value)
    out=im.copy();out.putalpha(cleaned)
    return out,{"method":"negligible_alpha_floor_v1","pixels_removed":hist[1]+hist[2],
                "alpha_threshold":2,"max_coverage_removed":round(2/255,6),
                "alpha_ge_3_unchanged":True,"rgb_preserved":True,"manual_review_required":True}
