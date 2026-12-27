"""Conservative row-adaptive background matte for opaque original 2D sprites.

Estimate a slowly varying backdrop using both unobstructed side strips,
not the subject. Remove only connected near-background pixels. Keep RGB
unchanged and reject tolerance-sensitive silhouettes or raw edge evidence.
"""
from PIL import Image,ImageOps,ImageDraw,ImageChops
import numpy as np
from sprite_composition import raw_edge_evidence
from studio_sprite_qc import inspect_sprite
from sprite_matte import looks_like_filled_panel

def row_gradient_matte(image):
    im=image.convert("RGBA");w,h=im.size
    if min(w,h)<64 or im.getchannel("A").getextrema()!=(255,255):
        raise ValueError("Expected a complete opaque source")
    if raw_edge_evidence(im):
        raise ValueError("Original frame has boundary contrast evidence")
    rgb=np.asarray(im.convert("RGB"),dtype=np.int16)
    n=max(3,min(12,w//40))
    left=np.median(rgb[:,:n],axis=1);right=np.median(rgb[:,-n:],axis=1)
    # Allow only very similar sides at every row: a side-touching character,
    # border vignette or scenery should not be called a plain backdrop.
    if np.max(np.abs(left-right))>20:
        raise ValueError("Opposite background strips disagree")
    bg=(left+right)/2
    if np.max(np.abs(np.diff(bg,axis=0)))>8:
        raise ValueError("Backdrop changes abruptly")
    dist=np.max(np.abs(rgb-bg[:,None,:]),axis=2)
    if np.quantile(np.concatenate((dist[:,:n].ravel(),dist[:,-n:].ravel())),.99)>14:
        raise ValueError("Side strips are not uniform")
    if np.quantile(dist[[0,-1]].ravel(),.99)>14:
        raise ValueError("Top or bottom does not match backdrop")
    def alpha(tolerance):
        possible=Image.fromarray(np.uint8(dist<=tolerance)*255,"L")
        pad=ImageOps.expand(possible,border=1,fill=255)
        ImageDraw.floodfill(pad,(0,0),128)
        removed=pad.crop((1,1,w+1,h+1)).point(lambda x:255 if x==128 else 0)
        return ImageChops.invert(removed)
    strict=alpha(18);loose=alpha(28)
    retained=strict.histogram()[255]
    unstable=ImageChops.subtract(strict,loose).histogram()[255]
    if not retained or unstable/max(1,retained)>.035:
        raise ValueError("Foreground is too sensitive to background threshold")
    candidate=im.copy();candidate.putalpha(strict)
    qc=inspect_sprite(candidate)
    if looks_like_filled_panel(strict) or not qc["passed"]:
        raise ValueError("Adaptive matte fails sprite QC: "+",".join(qc["issues"]))
    qc["gradient_matte"]={"strict_tolerance":18,"relaxed_tolerance":28,"unstable_fraction":round(unstable/retained,5),
                         "backdrop_range":np.ptp(bg,axis=0).tolist(),"rgb_preserved":True,"manual_review_required":True}
    return candidate,qc
