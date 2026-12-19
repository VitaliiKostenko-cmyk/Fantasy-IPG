"""High-resolution local sprite refinement with strictly bounded pixel edits."""
from pathlib import Path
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
                  strength=.65, seed=42, guidance_scale=7.0, feather=2, status=print):
    src=open_image(source)
    ref=open_image(identity)
    crop_box=checked_box(crop_box,src.size)
    identity_box=checked_box(identity_box,ref.size)
    mask=make_mask(src,crop_box,regions,feather)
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
    for before,after,selected in zip(src.getdata(),out.getdata(),full_mask.getdata()):
        if before!=after:
            changed+=1
            if not selected: outside_changed+=1
    alpha_same=src.getchannel("A").tobytes()==out.getchannel("A").tobytes()
    if not alpha_same or outside_changed:
        raise RuntimeError("Refinement changed pixels outside selection or silhouette")
    return out,full_mask,{"crop_box":list(crop_box),"identity_box":list(identity_box),
                         "regions":[list(r) for r in regions],"changed_pixels":changed,
                         "outside_mask_changed_pixels":outside_changed,"alpha_unchanged":alpha_same,
                         "nonzero_mask_pixels":sum(v>0 for v in full_mask.getdata()),
                         "generation":engine.last_run,"approved_for_game":False,
                         "approved_for_training":False,"rights_confirmed":False}
