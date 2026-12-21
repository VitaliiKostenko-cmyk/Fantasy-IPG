"""Conservative alpha-only cleanup of a flat ground shadow in original draft sprites.

Not semantic segmentation: only a wide, nearly uniform horizontal patch near
the feet is eligible. Never use on reference/masked edits, existing artistic
alpha, a seated composition, or a clipped source. Preserve every RGB channel
and opaque pixel outside the resulting mask; ambiguous cases remain rejected.
"""
from PIL import Image, ImageDraw, ImageFilter
from studio_sprite_qc import inspect_sprite, apply_draft_detail_gate
import hashlib


def _hash(im):
    return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()


def _components(active):
    """Bounded 4-connected regions, used only for small residual masks."""
    import numpy as np
    remaining=set(map(tuple,np.argwhere(active)))
    while remaining:
        start=remaining.pop();stack=[start];coords=[start]
        while stack:
            y,x=stack.pop()
            for q in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                if q in remaining:
                    remaining.remove(q);stack.append(q);coords.append(q)
        yield np.asarray(coords,dtype=np.int32)


def repair_ground_shadow(source, background, *, pose=None, raw_edges=None):
    import numpy as np
    im=source.convert("RGBA")
    before=apply_draft_detail_gate(im,inspect_sprite(im))
    mask=Image.new("L",im.size)
    audit={"attempted":False,"applied":False,"method":"flat_ground_shadow_v2",
           "before_pixel_sha256":_hash(im),"approved_for_game":False,
           "approved_for_training":False,"requires_human_review":True}
    def fail(reason):
        audit["reason"]=reason
        return im,before,mask,audit
    if max(im.size)>1536 or pose not in ("neutral","alert") or raw_edges or set(before["issues"])!={"possible_ground_shadow"}:
        return fail("ineligible_pose_or_other_technical_defect")
    if not isinstance(background,(tuple,list)) or len(background)!=3 or min(background)<225 or max(background)-min(background)>18:
        return fail("background_not_plain_near_white")
    audit["attempted"]=True
    x,y,X,Y=before["bbox"]; width=X-x;height=Y-y
    # Include a guard above the eligibility band: if the color region
    # connects to clothing beyond it, do not silently truncate the mask.
    top=max(0,Y-round(height*.21))
    roi=im.crop((0,top,im.width,Y))
    arr=np.asarray(roi)
    colors=arr[:,:,:3].astype(np.float32)
    solid=arr[:,:,3]>=128
    chroma=colors.max(2)-colors.min(2); lum=colors.mean(2)
    near_neutral=solid & (chroma<=32) & (lum>=65) & (lum<=240)
    best=(0,0,0,0)
    for row in range(max(0,Y-round(height*.16)-top),Y-top):
        transitions=np.diff(np.pad(near_neutral[row].astype(np.int8),(1,1)))
        for a,b in zip(np.flatnonzero(transitions==1),np.flatnonzero(transitions==-1)):
            if b-a>best[0]:best=(int(b-a),row,int(a),int(b))
    length,row,left,right=best
    if length<max(16,round(width*.45)):return fail("no_wide_shadow_seed")
    line=colors[row,left:right]
    center=np.median(line,axis=0)
    seedx=(left+right)//2
    if np.max(center)-np.min(center)>33 or np.any(np.percentile(abs(line-center),85,axis=0)>9):
        # A broad tinted shadow may include the dark toe of a boot and
        # fade toward white at the opposite end. Only use a sufficiently
        # long homogeneous sub-run; require the same connected geometry
        # guard below, not global color-keying.
        span=max(16,round(length*.36))
        candidates=[]
        for i in range(0,length-span+1,max(1,span//8)):
            segment=line[i:i+span]
            median=np.median(segment,axis=0)
            spread=float(np.max(np.percentile(abs(segment-median),85,axis=0)))
            if 130<=median.mean()<=232 and np.ptp(median)<=33 and spread<=7:
                candidates.append((spread, float(median.mean()), i, median))
        if not candidates:return fail("shadow_seed_not_uniform")
        _,_,i,center=min(candidates,key=lambda c:(c[0],c[1]))
        seedx=left+i+span//2
        audit["seed_subrun"]=[int(left+i),int(left+i+span)]

    bg=np.array(background,dtype=np.float32)
    direction=bg-center; denom=float(np.dot(direction,direction))
    if denom<28**2:return fail("low_contrast_seed")
    # A shadow's edge blends toward the original near-white background.
    # Do not color-key the entire sprite: select only a connected component
    # containing this horizontal seed, within the geometry constraints.
    delta=colors-center
    t=(delta*direction).sum(2)/denom
    residual=np.max(abs(delta-t[:,:,None]*direction),axis=2)
    match=solid & (t>=-.17) & (t<=.88) & (residual<=9)
    if not match[row,seedx]:return fail("shadow_seed_not_connected")
    component=Image.fromarray((match*255).astype(np.uint8)).copy()
    ImageDraw.floodfill(component,(seedx,row),128)
    candidate=np.asarray(component)==128
    yy,xx=np.where(candidate); count=len(xx)
    if not count:return fail("missing_connected_shadow")
    bounds=[int(xx.min()),int(yy.min()+top),int(xx.max()+1),int(yy.max()+1+top)]
    fraction=count/max(1,round(before["foreground_fraction"]*im.width*im.height))
    audit.update(seed_rgb=[int(round(v)) for v in center],shadow_box=bounds,
                 removed_fraction_of_foreground=round(fraction,5))
    if (bounds[1]<=top or bounds[1]<Y-round(height*.12) or
        bounds[3]-bounds[1]>height*.085 or bounds[2]-bounds[0]<width*.45 or
        not .003<=fraction<=.085):
        return fail("patch_not_a_thin_ground_plane")
    # Require this patch to touch transparency along its long bottom boundary.
    # A same-color clothing strip entirely surrounded by a solid silhouette
    # is not eligible. Also require some unchanged subject pixels directly
    # under/above the strip (foot contact).
    local_mask=Image.fromarray((candidate*255).astype(np.uint8))
    rim=np.asarray(local_mask.filter(ImageFilter.MaxFilter(3)))>0
    boundary=rim & ~candidate
    near_white=np.max(abs(colors-bg),axis=2)<=28
    exposed=~solid | near_white
    audit["rim_background_fraction"]=round(float((boundary & exposed).sum()/max(1,boundary.sum())),4)
    if not boundary.any() or (boundary & exposed).sum()/boundary.sum()<.42 or not (boundary & solid & ~near_white).any():
        return fail("not_an_exposed_contact_shadow")
    # Include matching thin detached ends of the same shadow near its seed
    # baseline (e.g. divided by a dark boot). Do not delete other items.
    if np.count_nonzero(match & ~candidate)>200000:return fail("shadow_region_too_complex")
    for coords in _components(match & ~candidate):
        ey,ex=coords.T
        if (ey.min()+top>=bounds[1]-5 and ey.max()+top<=bounds[3]+5 and
            ey.max()-ey.min()+1<=height*.085 and len(ex)<=count*.45):
            candidate[ey,ex]=True
    local_mask=Image.fromarray((candidate*255).astype(np.uint8))
    tentative=mask.copy(); tentative.paste(local_mask,(0,top))
    # Only alpha is changed. Preserve hidden RGB so an exact recomposition
    # audit can verify that no surviving part of the subject was retouched.
    out=im.copy()
    a=out.getchannel("A")
    a.paste(0,mask=tentative)
    out.putalpha(a)
    # Removing a ground strip can open a previously enclosed white area
    # between the boots/legs. Recompute border connectivity without touching
    # colors outside the original near-white tolerance. Limit new removal
    # to the lower part of the sprite, and refuse if connected into upper art.
    from PIL import ImageChops, ImageOps
    source_rgb=im.convert("RGB")
    diff=ImageChops.difference(source_rgb,Image.new("RGB",im.size,tuple(background))).split()
    dist=ImageChops.lighter(ImageChops.lighter(diff[0],diff[1]),diff[2])
    near_bg=dist.point(lambda v:255 if v<=28 else 0)
    clear=a.point(lambda v:255 if v==0 else 0)
    eligible=ImageChops.lighter(near_bg,clear)
    padded=ImageOps.expand(eligible,border=1,fill=255)
    ImageDraw.floodfill(padded,(0,0),128)
    opened=padded.crop((1,1,im.width+1,im.height+1)).point(lambda v:255 if v==128 else 0)
    newly=ImageChops.multiply(opened,a.point(lambda v:255 if v>0 else 0))
    nb=newly.getbbox()
    audit["opened_box"]=list(nb) if nb else None
    audit["opened_background_pixels"]=newly.histogram()[255]
    if nb:
        opened_rgb=np.asarray(im)[:,:,:3][np.asarray(newly)>0].astype(int)
        if (nb[1]<y+height*.50 or nb[0]<bounds[0]-width*.12 or nb[2]>bounds[2]+width*.12 or
            nb[2]-nb[0]>width*.56 or
            newly.histogram()[255]>round(before["foreground_fraction"]*im.width*im.height*.25) or
            np.percentile(np.max(abs(opened_rgb-np.array(background)),axis=1),90)>12):
            return fail("opened_background_ambiguous")
        tentative=ImageChops.lighter(tentative,newly)
        a.paste(0,mask=newly);out.putalpha(a)
    # A physically detached, tiny light mark at foot level can be another
    # residual shadow edge or stray signature. Do not erase attached items,
    # dark marks, large accessories, or fragments elsewhere in the figure.
    solid_full=a.point(lambda v:255 if v>=128 else 0)
    points=solid_full.copy()
    full=np.asarray(solid_full)
    main_seed=None
    for j in range(y+round(height*.31),y+round(height*.60)):
        xs=np.flatnonzero(full[j])
        if len(xs):
            main_seed=(int(xs[len(xs)//2]),j);break
    removed_specks=0
    central_x=(x+X)/2
    body_width=width
    source_pixels=np.asarray(im)[:,:,:3].astype(np.int16)
    foreground=solid_full.histogram()[255]
    if main_seed:
        ImageDraw.floodfill(points,main_seed,128)
        main=points.point(lambda v:255 if v==128 else 0)
        main_count=main.histogram()[255]
        if main_count>=foreground*.97:
            main_box=main.getbbox()
            central_x=(main_box[0]+main_box[2])/2
            body_width=main_box[2]-main_box[0]
            residual=np.asarray(points)==255
            specks=np.zeros(residual.shape,dtype=np.uint8)
            for coords in _components(residual):
                ey,ex=coords.T
                pixels=source_pixels[ey,ex]
                if (ey.min()>=Y-height*.12 and len(ex)<=main_count*.0025 and
                    ex.max()-ex.min()+1<=width*.13 and ey.max()-ey.min()+1<=height*.06 and
                    pixels.max(1).min()>=95 and (pixels.max(1)-pixels.min(1)).max()<=55):
                    specks[ey,ex]=255
            if np.count_nonzero(specks)<=main_count*.009:
                speckmask=Image.fromarray(specks)
                tentative=ImageChops.lighter(tentative,speckmask)
                a.paste(0,mask=speckmask);out.putalpha(a)
                removed_specks=int(np.count_nonzero(specks))
    # A near-white enclosed vertical side gap is common between a sleeve and
    # the torso. Require an almost exact background match plus narrow side
    # geometry and modest area. This is a conservative candidate heuristic,
    # not a semantic guarantee; the operator must check pale costumes.
    near=(np.asarray(a)>=128)&(np.max(abs(source_pixels-np.array(background)),axis=2)<=28)
    gapmask=np.zeros(near.shape,dtype=np.uint8)
    gaps=[]
    if np.count_nonzero(near)<=foreground*.22:
        for coords in _components(near):
            ey,ex=coords.T
            n=len(coords);gap_w=ex.max()-ex.min()+1;gap_h=ey.max()-ey.min()+1
            pix=source_pixels[ey,ex]
            if (.004*foreground<=n<=.055*foreground and (gap_h>=gap_w*1.5 or (gap_h>=gap_w*1.05 and abs(ex.mean()-central_x)>=body_width*.18)) and
                ey.min()>=y+height*.20 and ey.max()<=y+height*.76 and
                abs(ex.mean()-central_x)>=body_width*.10 and
                np.max(abs(np.median(pix,axis=0)-np.array(background)))<=3 and
                np.percentile(np.max(abs(pix-np.array(background)),axis=1),90)<=9):
                gapmask[ey,ex]=255
                gaps.append({"box":[int(ex.min()),int(ey.min()),int(ex.max()+1),int(ey.max()+1)],
                             "pixels":n})
    if gaps and np.count_nonzero(gapmask)<=foreground*.08:
        gm=Image.fromarray(gapmask)
        tentative=ImageChops.lighter(tentative,gm)
        a.paste(0,mask=gm);out.putalpha(a)
    else:gaps=[]
    audit["enclosed_side_gaps"]=gaps
    after=apply_draft_detail_gate(out,inspect_sprite(out))
    if not after["passed"]:return fail("post_cleanup_qc_failed")
    changed=np.asarray(out.getchannel("A"))!=np.asarray(im.getchannel("A"))
    if not np.array_equal(changed,np.asarray(tentative)>0) or out.convert("RGB").tobytes()!=im.convert("RGB").tobytes():
        return fail("alpha_only_invariant_failed")
    audit.update(applied=True,removed_pixels=int(changed.sum()),removed_detached_pixels=removed_specks,
                 after_pixel_sha256=_hash(out),mask_pixel_sha256=_hash(tentative),reason="technical_candidate_only")
    return out,after,tentative,audit
