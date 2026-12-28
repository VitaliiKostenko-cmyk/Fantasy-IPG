"""Diagnostic opacity recovery for flat-backdrop sprites, including clipped rejects.

Use independent color and ISNet masks. Never invent RGB or missing anatomy.
Unlike edge-only cleanup, repair ghosted opaque fabric where strong raw-color
evidence and nearby ISNet support agree. A clipped sprite remains rejected.
"""
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt,label

def restore_supported_opacity(raw,color,segment):
    raw=raw.convert("RGBA");color=color.convert("RGBA");segment=segment.convert("RGBA")
    if len({raw.size,color.size,segment.size})!=1 or min(raw.size)<128 or raw.getchannel("A").getextrema()!=(255,255):
        raise ValueError("Requires original opaque image and two matching masks")
    rgb=np.asarray(raw)[:,:,:3].astype(np.int16)
    if any(not np.array_equal(rgb,np.asarray(im)[:,:,:3]) for im in (color,segment)):
        raise ValueError("Matte RGB provenance mismatch")
    h,w=rgb.shape[:2]
    edges=np.concatenate((rgb[0],rgb[-1],rgb[:,0],rgb[:,-1]))
    bg=np.median(edges,axis=0)
    edge_match=float(np.mean(np.max(abs(edges-bg),axis=1)<=16))
    if edge_match<.88:raise ValueError("Flat backdrop not sufficiently supported by frame")
    # At least three corners must agree; the fourth may contain a clipped figure.
    corners=[rgb[:8,:8],rgb[:8,-8:],rgb[-8:,:8],rgb[-8:,-8:]]
    if sum(np.mean(np.max(abs(c-bg),axis=2)<=16)>.90 for c in corners)<3:
        raise ValueError("Corner holdout does not corroborate backdrop")
    dist=np.max(abs(rgb-bg),axis=2)
    ca=np.asarray(color.getchannel("A"));sa=np.asarray(segment.getchannel("A"))
    c=ca>=128;s=sa>=128
    if not c.any() or not s.any():raise ValueError("Empty source mask")
    interior=distance_transform_edt(c)
    support_distance=distance_transform_edt(~s)
    # Avoid crossing color-mask boundaries or filling wide unsupported shapes.
    # Do not fill actual near-background enclosed gaps, even if color floodfill retained them.
    valid=(ca==255)&(interior>=4)&(dist>32)&(support_distance<=12)&(sa<251)
    if not valid.any():raise ValueError("No strong, supported opaque interior loss")
    lm,n=label(valid,structure=np.ones((3,3)))
    counts=np.bincount(lm.ravel(),minlength=n+1);keep=np.flatnonzero(counts>=8);valid=np.isin(lm,keep[keep>0])
    if not valid.any() or valid.sum()>.15*s.sum():raise ValueError("Opacity repair absent or exceeds conservative limit")
    # Fade correction toward the edge and toward the maximum support radius.
    strength=np.minimum(np.clip((interior-3)/5,0,1),np.clip((13-support_distance)/5,0,1))
    target=np.rint(sa.astype(float)+(255-sa.astype(float))*strength).astype(np.uint8)
    alpha=sa.copy();alpha[valid]=target[valid]
    repaired=segment.copy();repaired.putalpha(Image.fromarray(alpha))
    old_iou=np.count_nonzero(c&s)/max(1,np.count_nonzero(c|s))
    new=alpha>=128;new_iou=np.count_nonzero(c&new)/max(1,np.count_nonzero(c|new))
    changed=(alpha!=sa)
    if not changed.any() or new_iou<old_iou or np.any(alpha<sa) or np.any(changed & (dist<=32)):
        raise RuntimeError("Opacity recovery invariants failed")
    return repaired,{"method":"dual_matte_supported_opacity_v1","pixels_changed":int(changed.sum()),
        "low_alpha_restored":int(np.count_nonzero(changed&(sa<128))),
        "interior_soft_alpha_corrected":int(np.count_nonzero(changed&(sa>=128))),
        "restored_to_opaque":int(np.count_nonzero(changed&(alpha==255))),
        "background_rgb":bg.tolist(),"edge_match":round(edge_match,5),
        "iou_before":round(old_iou,5),"iou_after":round(new_iou,5),
        "rgb_preserved":True,"review_only":True,"manual_review_required":True}
