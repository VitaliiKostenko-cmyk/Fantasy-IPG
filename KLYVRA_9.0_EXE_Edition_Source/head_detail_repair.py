"""Bounded, optional SDXL img2img correction of a flat upper silhouette patch.

The flat-colour detector is not a face detector. Nothing here certifies visual
quality, identity or anatomy. Only an otherwise technically clean, unreferenced
draft is eligible. The raw image and original matte remain the audit sources.
"""
from collections import Counter
from copy import deepcopy
import hashlib
from PIL import Image, ImageChops, ImageFilter
from studio_sprite_qc import inspect_sprite, apply_draft_detail_gate

ISSUE="draft_low_head_detail"

def repairable(report):
    return (set(report.get("issues") or [])=={ISSUE}
            and not report.get("raw_edge_evidence") and bool(report.get("bbox")))

def pixel_hash(im):
    rgba=im.convert("RGBA")
    return hashlib.sha256(str(rgba.size).encode()+rgba.tobytes()).hexdigest()

def patch_selection(image,report):
    """Select dominant colour in the upper 24%, not a guessed skeletal joint."""
    if not repairable(report):raise ValueError("Draft has additional defects or no detail defect")
    src=image.convert("RGBA")
    x,y,X,Y=report["bbox"]
    end=y+max(1,round((Y-y)*.24))
    upper=src.crop((x,y,X,end))
    opaque=upper.getchannel("A").point(lambda a:255 if a==255 else 0)
    if min(opaque.size)>=5:opaque=opaque.filter(ImageFilter.MinFilter(5))
    pixels=tuple(upper.getdata());valid=tuple(opaque.getdata())
    bins=Counter(tuple(c//16 for c in p[:3]) for p,m in zip(pixels,valid) if m)
    if not bins:raise ValueError("No opaque upper-region pixels")
    dominant=bins.most_common(1)[0][0]
    core=Image.new("L",upper.size)
    core.putdata([255 if m and tuple(c//16 for c in p[:3])==dominant else 0 for p,m in zip(pixels,valid)])
    if sum(core.histogram()[1:])<256:raise ValueError("Detail patch too small")
    # Small feathered expansion inside opaque upper silhouette only.
    support=ImageChops.multiply(core.filter(ImageFilter.MaxFilter(5)),opaque)
    soft=ImageChops.multiply(support,support.filter(ImageFilter.GaussianBlur(1.5)))
    if not soft.getbbox():raise ValueError("Detail patch empty after edge protection")
    full=Image.new("L",src.size);full.paste(soft,(x,y))
    # Include whole upper silhouette with context so model sees head/hair/neck.
    pad=max(12,round((end-y)*.18))
    box=(max(0,x-pad),max(0,y-pad),min(src.width,X+pad),min(src.height,end+pad))
    return full,box

def repair_head(engine,image,report,prompt,*,seed,status=lambda _:None,stop=lambda:False):
    """Attempt one repair. Reject if no measurable detail improvement, preserve alpha.
    No extra ControlNet/IP-Adapter/inpaint weights; use the resident SDXL edit model.
    """
    from local_engine import GenerationCancelled
    if stop():raise GenerationCancelled("Редагування зупинено.")
    src=image.convert("RGBA")
    mask,box=patch_selection(src,report)
    crop=src.crop(box);local=mask.crop(box)
    before=deepcopy(report["draft_head_detail"])
    # The beginning of the original description should preserve skin, hair, eye
    # colours and fantasy traits. No full-body or distant framing prompt here.
    description=", ".join(x.strip() for x in prompt.split(",")[:5] if x.strip())[:360]
    focus="detailed adult fantasy character face close-up, visible expressive eyes, eyebrows, nose and mouth, clean ink contours, two-tone cel shading, "+description
    status("Уточнюю деталі верхньої частини спрайта без зміни силуету…")
    result=engine.render(focus,status,reference=crop,size=(512,512),steps=24,
                         strength=.75,seed=seed, guidance_scale=6.5,sprite=False,
                         preserve_alpha=True,stop=stop,
                         negative_detail="blank mask, featureless face, cropped face, duplicate eyes, rough unfinished sketch")
    if stop():raise GenerationCancelled("Редагування зупинено.")
    result=result.convert("RGBA")
    if result.size!=crop.size:raise ValueError("Wrong repair dimensions")
    result.putalpha(crop.getchannel("A"))
    merged=Image.composite(result,crop,local)
    out=src.copy();out.paste(merged,box[:2])
    # Strict pixel and alpha contract, including the original fully transparent RGB.
    diff=ImageChops.difference(src,out)
    channels=diff.split();changed=channels[0]
    for c in channels[1:]:changed=ImageChops.lighter(changed,c)
    changed=changed.point(lambda v:255 if v else 0)
    outside=ImageChops.multiply(changed,mask.point(lambda v:0 if v else 255))
    if outside.getbbox() or src.getchannel("A").tobytes()!=out.getchannel("A").tobytes():
        raise RuntimeError("Unsafe repair changed protected pixels")
    new=apply_draft_detail_gate(out,inspect_sprite(out))
    new["raw_edge_evidence"]=report.get("raw_edge_evidence",{})
    after=new["draft_head_detail"];count=changed.histogram()[255]
    accepted=(new["passed"] and count>=128 and
              before["dominant_color_fraction"]-after["dominant_color_fraction"]>=.08)
    audit={"attempted":True,"applied":bool(accepted),"method":"upper_patch_img2img_v1",
           "crop_box":list(box),"before":before,"after":after,"changed_pixels":count,
           "outside_mask_changed_pixels":0,"alpha_unchanged":True,
           "source_pixel_sha256":pixel_hash(src),"result_pixel_sha256":pixel_hash(out),
           "mask_sha256":hashlib.sha256(mask.tobytes()).hexdigest(),
           "generation":deepcopy(engine.last_run),"approved_for_game":False,"approved_for_training":False,
           "note":"Technical detail heuristic only; visual approval remains required."}
    return (out,new,mask,audit) if accepted else (src,report,mask,audit)
