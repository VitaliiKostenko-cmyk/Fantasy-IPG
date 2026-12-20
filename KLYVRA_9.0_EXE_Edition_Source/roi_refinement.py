"""High-resolution local sprite refinement with strictly bounded pixel edits."""
from PIL import Image, ImageChops, ImageDraw, ImageFilter
from local_engine import open_image


def checked_box(value, size):
    if (not isinstance(value, (list,tuple)) or len(value)!=4 or
            any(type(v) is not int for v in value)):
        raise ValueError("Region must have four integer coordinates")
    x0,y0,x1,y1=value
    if not (0<=x0<x1<=size[0] and 0<=y0<y1<=size[1]):
        raise ValueError("Region outside image")
    return tuple(value)


def make_mask(source, crop_box, regions, feather=2):
    """Elliptical selections in source coordinates; preserve every transparent pixel."""
    if type(feather) is not int or not 0<=feather<=12:
        raise ValueError("Invalid feather radius")
    src=open_image(source)
    crop_box=checked_box(crop_box,src.size)
    x0,y0,x1,y1=crop_box
    if not regions or len(regions)>8:
        raise ValueError("Provide one to eight explicit local regions")
    mask=Image.new("L",(x1-x0,y1-y0))
    draw=ImageDraw.Draw(mask)
    for rect in regions:
        l,t,r,b=checked_box(rect,src.size)
        if not (x0+feather<=l<r<=x1-feather and y0+feather<=t<b<=y1-feather):
            raise ValueError("Selection must fit safely inside context crop")
        draw.ellipse((l-x0,t-y0,r-x0-1,b-y0-1),fill=255)
    if feather:
        mask=mask.filter(ImageFilter.GaussianBlur(feather))
    # Keep only fully opaque pixels: no matte or silhouette changes.
    crop=src.crop(crop_box)
    opaque=crop.getchannel("A").point(lambda v:255 if v==255 else 0)
    mask=ImageChops.multiply(mask,opaque)
    if not mask.getbbox():
        raise ValueError("Selection contains no editable opaque pixels")
    return mask


def refine_region(engine, source, identity, *, crop_box, identity_box, regions,
                  prompt, negative_detail="", size=(512,576), steps=28,
                  strength=.65, seed=42, guidance_scale=7.0, feather=2, protected_mask=None, status=print):
    src=open_image(source)
    ref=open_image(identity)
    crop_box=checked_box(crop_box,src.size)
    identity_box=checked_box(identity_box,ref.size)
    mask=make_mask(src,crop_box,regions,feather)
    protected=None
    if protected_mask is not None:
        protected=open_image(protected_mask,"L")
        if protected.size!=src.size:
            raise ValueError("Protected mask must match source dimensions")
        protected=protected.point(lambda v:255 if v else 0)
        protection=protected.crop(crop_box)
        mask=ImageChops.multiply(mask,ImageChops.invert(protection))
        if not mask.getbbox():
            raise ValueError("Selection fully excluded by protected region")
    crop=src.crop(crop_box)
    guide=ref.crop(identity_box)
    result=engine.render(prompt,status,reference=crop,mask=mask,identity=guide,
                         size=size,steps=steps,strength=strength,seed=seed,
                         sprite=False,preserve_alpha=True,guidance_scale=guidance_scale,
                         negative_detail=negative_detail).convert("RGBA")
    if result.size!=crop.size:
        raise ValueError("Refinement changed crop resolution")
    # Restrict the result even when an alternative engine does not honor the mask.
    support=mask.point(lambda v:255 if v else 0)
    result.putalpha(crop.getchannel("A"))
    result=Image.composite(result,crop,support)
    out=src.copy()
    out.paste(result,crop_box[:2])
    full_mask=Image.new("L",src.size)
    full_mask.paste(mask,crop_box[:2])
    outside_changed=0
    changed=0
    protected_changed=0
    aa,bb=src.tobytes(),out.tobytes()
    protected_bytes=protected.tobytes() if protected is not None else None
    for i,selected in enumerate(full_mask.tobytes()):
        if aa[4*i:4*i+4]!=bb[4*i:4*i+4]:
            changed+=1
            if not selected: outside_changed+=1
            if protected_bytes and protected_bytes[i]: protected_changed+=1
    alpha_same=src.getchannel("A").tobytes()==out.getchannel("A").tobytes()
    if not alpha_same or outside_changed or protected_changed:
        raise RuntimeError("Refinement changed pixels outside selection or silhouette")
    return out,full_mask,{"crop_box":list(crop_box),"identity_box":list(identity_box),
                         "regions":[list(r) for r in regions],"changed_pixels":changed,
                         "outside_mask_changed_pixels":outside_changed,"alpha_unchanged":alpha_same,
                         "protected_mask_changed_pixels":protected_changed,
                         "nonzero_mask_pixels":sum(v>0 for v in full_mask.tobytes()),
                         "generation":engine.last_run,"approved_for_game":False,
                         "approved_for_training":False,"rights_confirmed":False}


def region_color_evidence(before,after,mask,kind):
    """Simple saturated color evidence inside a fixed ROI, not anatomy/identity approval."""
    a,b=open_image(before),open_image(after)
    mask=open_image(mask,"L")
    if a.size!=b.size or a.size!=mask.size:
        raise ValueError("Region evidence needs matching dimensions")
    if kind not in ("red","gold"):
        raise ValueError("Unknown color evidence")
    selection=mask.tobytes()
    total=sum(v>0 for v in selection)
    if not total:
        raise ValueError("Empty color evidence mask")
    def count(im):
        values=im.convert("HSV").tobytes()
        hits=0
        for i,v in enumerate(selection):
            if not v: continue
            h,s,val=values[3*i:3*i+3]
            hue=(h<=12 or h>=236) if kind=="red" else (15<=h<=45)
            if hue and s>=128 and val>=70: hits+=1
        return hits
    x,y=count(a),count(b)
    return {"kind":kind,"mask_pixels":total,"before_pixels":x,"after_pixels":y,
            "before_fraction":round(x/total,5),"after_fraction":round(y/total,5),
            "note":"Saturated color pixel count only; assess artwork visually."}
