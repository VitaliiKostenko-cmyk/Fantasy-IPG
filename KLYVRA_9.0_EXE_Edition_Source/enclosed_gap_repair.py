"""Conservative alpha-only correction of isolated near-background pockets.

This is a candidate matte heuristic, not semantic segmentation. Only run on
unreferenced original draft output, after successful border-connected matting.
Do not touch existing artistic transparency or use the result as training art.
"""
from PIL import Image, ImageFilter
from ground_shadow_repair import _components, _hash
from studio_sprite_qc import inspect_sprite, apply_draft_detail_gate


def repair_enclosed_gaps(source, background, *, pose=None, raw_edges=None, profile_id=None):
    import numpy as np
    im=source.convert("RGBA")
    before=apply_draft_detail_gate(im,inspect_sprite(im))
    mask=Image.new("L",im.size)
    audit={"attempted":False,"applied":False,"method":"enclosed_background_pockets_v1",
           "before_pixel_sha256":_hash(im),"requires_human_review":True,
           "approved_for_game":False,"approved_for_training":False,"regions":[]}
    def fail(reason, *, flag=False):
        audit["reason"]=reason
        if flag:
            before["issues"]=list(dict.fromkeys(before["issues"]+["possible_enclosed_background"]))
            before["passed"]=False
        return im,before,mask,audit
    if (pose not in ("neutral","alert") or raw_edges or not before["passed"]
            or max(im.size)>1536):
        return fail("ineligible_pose_or_other_technical_defect")
    if (not isinstance(background,(tuple,list)) or len(background)!=3
            or any(type(c) is not int or not 0<=c<=255 for c in background)):
        return fail("invalid_background")
    # For the dark explorer jacket only, allow a pale blue-gray backdrop
    # when two opposed, ink-enclosed arm pockets independently match it.
    tinted=min(background)<225 or max(background)-min(background)>18
    if tinted and not (profile_id=="catfolk" and min(background)>=200 and
                       max(background)-min(background)<=40 and background[2]>=background[0]):
        return fail("background_not_plain_near_white")
    # Hard alpha is a prerequisite: we do not color-key a preexisting soft mask.
    if sum(im.getchannel("A").histogram()[1:255]):
        return fail("not_a_hard_connected_matte")
    audit["attempted"]=True
    pixels=np.asarray(im).astype(np.int16)
    solid=pixels[:,:,3]>=128
    fg=int(solid.sum())
    bg=np.asarray(background,dtype=np.int16)
    dist=np.max(abs(pixels[:,:,:3]-bg),axis=2)
    near=solid & (dist<=28)
    if near.sum()>min(200000,fg*.22):
        return fail("too_much_near_background_color")
    x,y,X,Y=before["bbox"];w=X-x;h=Y-y
    # Estimate only a horizontal upper-silhouette center. This is NOT a face
    # detector or a body-part measurement; a held item can widen the full bbox.
    mid=[]
    for row in range(y+round(.08*h),y+round(.15*h)):
        xs=np.flatnonzero(solid[row])
        if len(xs):mid.append((xs[0]+xs[-1])/2)
    if not mid:return fail("no_stable_upper_center")
    cx=float(np.median(mid))
    picked=np.zeros(solid.shape,dtype=np.uint8)
    for coords in _components(near):
        yy,xx=coords.T;n=len(xx)
        if n<max(24,round(fg*.001)) or n>fg*.06:continue
        x0,y0,x1,y1=int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)
        pw,ph=x1-x0,y1-y0
        lateral=abs(float(xx.mean())-cx)/w
        if pw<3 or ph<5:continue
        # Arm/torso and narrow hair/neck windows only; do not key out centrally
        # placed white clothing, eyes, large patches or light trouser panels.
        arm=(n>=fg*.0025 and ph>=pw*1.05 and pw<=w*.30 and
             y0>=y+h*.20 and y1<=y+h*.64 and lateral>=.13)
        hair=(n<=fg*.012 and pw<=w*.105 and ph>=pw*1.2 and
              y0>=y+h*.065 and y1<=y+h*.20 and lateral>=.085)
        if not (arm or hair):continue
        rgb=pixels[yy,xx,:3]
        median_delta=float(np.max(abs(np.median(rgb,axis=0)-bg)))
        p90=float(np.percentile(dist[yy,xx],90))
        # Original bartender v13 had an ink-enclosed left arm window with
        # a slight color gradient. Permit one additional color step ONLY
        # within a near-white arm window with very close median match.
        extended_light=profile_id=="bartender" and not tinted and arm and median_delta<=2 and 13<p90<=15
        if median_delta>4 or (p90>13 and not extended_light):continue
        # Most of the ring must be distinctly different from background,
        # demonstrating an enclosed ink boundary, not a light exposed edge.
        radius=max(2,round(min(im.size)*.004))
        l,t,r,b=max(0,x0-radius),max(0,y0-radius),min(im.width,x1+radius),min(im.height,y1+radius)
        local=np.zeros((b-t,r-l),dtype=np.uint8);local[yy-t,xx-l]=255
        ring=(np.asarray(Image.fromarray(local).filter(ImageFilter.MaxFilter(2*radius+1)))>0)&(local==0)
        if not ring.any():continue
        contrast=float(np.mean(dist[t:b,l:r][ring]>=50))
        exterior=float(np.mean(~solid[t:b,l:r][ring]))
        if contrast<.80 or exterior>.08:continue
        if extended_light and (contrast<.85 or exterior>.02):continue
        # Require adjacency to the outer silhouette rather than an isolated
        # white insert in the center of a robe. Distances are row-wise.
        depths=[]
        for j in range(y0,y1):
            region_x=xx[yy==j]
            if not region_x.size:continue
            row_x=np.flatnonzero(solid[j])
            depths.append(min(region_x.min()-row_x.min(),row_x.max()-region_x.max())/w)
        depth=float(np.median(depths))
        # The catfolk v13 tail widened the silhouette bounding box and a
        # third genuine arm window narrowly missed the original .19 limit.
        # Require extremely close color and very strong enclosing ink.
        extended_depth=(tinted and profile_id=="catfolk" and arm and
                        median_delta<=2 and p90<=8 and contrast>=.94 and exterior<=.02)
        if depth>(.20 if extended_depth else .19 if arm else .07):continue
        if extended_light and depth>.12:continue
        picked[yy,xx]=255
        audit["regions"].append({"kind":"side_gap" if arm else "hair_gap",
             "box":[x0,y0,x1,y1],"pixels":n,"median_background_delta":round(median_delta,3),
             "p90_background_delta":round(p90,3),"rim_contrast_fraction":round(contrast,4),
             "median_outer_row_depth_fraction":round(depth,4),
             "strict_extended_depth":bool(extended_depth and depth>.19),
             "strict_extended_light":bool(extended_light)})
    n=int(np.count_nonzero(picked))
    if not n:return fail("no_confident_pockets")
    if tinted:
        regions=[r for r in audit["regions"] if r["kind"]=="side_gap"]
        left=[r for r in regions if r["box"][2]<cx]
        right=[r for r in regions if r["box"][0]>cx]
        paired=any(min(a["box"][3],b["box"][3])-max(a["box"][1],b["box"][1])>=h*.06
                   for a in left for b in right)
        if not paired or len(regions)!=len(audit["regions"]):
            return fail("tinted_pocket_pair_ambiguous",flag=True)
        audit["method"]="paired_tinted_side_pockets_v3"
    if n>fg*.085:return fail("combined_pocket_area_ambiguous",flag=True)
    selection=Image.fromarray(picked)
    out=im.copy();alpha=out.getchannel("A");alpha.paste(0,mask=selection);out.putalpha(alpha)
    after=apply_draft_detail_gate(out,inspect_sprite(out))
    if not after["passed"] or after["major_regions"]!=before["major_regions"]:
        return fail("post_cleanup_qc_failed",flag=True)
    changed=np.asarray(alpha)!=pixels[:,:,3]
    if not np.array_equal(changed,picked>0) or out.convert("RGB").tobytes()!=im.convert("RGB").tobytes():
        return fail("alpha_only_invariant_failed",flag=True)
    audit.update(applied=True,removed_pixels=n,after_pixel_sha256=_hash(out),
                 mask_pixel_sha256=_hash(selection),reason="technical_candidate_only")
    return out,after,selection,audit
