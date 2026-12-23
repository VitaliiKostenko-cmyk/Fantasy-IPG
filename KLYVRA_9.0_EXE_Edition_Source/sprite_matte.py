"""Conservative background matting for original sprites on plain near-uniform backgrounds."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from PIL import Image, ImageChops, ImageDraw, ImageOps
from local_engine import open_image
from sprite_quality import inspect_sprite


def significant_components(alpha):
    """Estimate substantial disconnected regions at <=256 px; not person detection."""
    mask=ImageOps.contain(alpha,(256,256),Image.Resampling.NEAREST).point(lambda v:255 if v>=128 else 0)
    total=mask.histogram()[255]
    if not total:
        return 0
    width,height=mask.size
    pixels=bytearray(mask.tobytes())
    count=0
    threshold=max(12,total*.08)
    for index in range(len(pixels)):
        if not pixels[index]:continue
        pixels[index]=0
        stack=[index];size=0
        while stack:
            i=stack.pop();size+=1
            x,y=i%width,i//width
            for n in (i-1 if x else -1,i+1 if x+1<width else -1,
                      i-width if y else -1,i+width if y+1<height else -1):
                if n>=0 and pixels[n]:
                    pixels[n]=0;stack.append(n)
        if size>=threshold:count+=1
    return count



def looks_like_filled_panel(alpha):
    """Conservative rectangular silhouette warning, not semantic segmentation."""
    mask=alpha.point(lambda v:255 if v>=128 else 0)
    box=mask.getbbox()
    if box is None:
        return False
    w,h=box[2]-box[0],box[3]-box[1]
    fill=mask.histogram()[255]/(w*h)
    return w>=.75*alpha.width and h>=.80*alpha.height and fill>=.90


def matte_plain_background(source, tolerance=28):
    """Remove only border-connected pixels near the dominant edge color.

    No color-key removal from enclosed details. Reject complex backgrounds and
    nearly empty results; hard alpha edges remain a candidate for visual review.
    """
    if type(tolerance) is not int or not 1<=tolerance<=64:
        raise ValueError("Tolerance must be an integer from 1 to 64")
    im=open_image(source)
    if im.getchannel("A").getextrema()!=(255,255):
        raise ValueError("Use the original opaque sprite; existing alpha is not overwritten")
    w,h=im.size
    if min(w,h)<16: raise ValueError("Image too small")
    rgb=im.convert("RGB")
    px=rgb.load()
    edge=[px[x,y] for y in (0,h-1) for x in range(w)]
    edge += [px[x,y] for x in (0,w-1) for y in range(1,h-1)]
    bg=tuple(round(median([px[i] for px in edge])) for i in range(3))
    def close(p): return max(abs(a-b) for a,b in zip(p,bg))<=tolerance
    edge_fraction=sum(close(p) for p in edge)/len(edge)
    if edge_fraction<.8: raise ValueError("Background edge is not sufficiently uniform; use a mask or segmentation")
    channels=ImageChops.difference(rgb,Image.new("RGB",rgb.size,bg)).split()
    dist=ImageChops.lighter(ImageChops.lighter(channels[0],channels[1]),channels[2])
    possible=dist.point(lambda v:255 if v<=tolerance else 0)
    padded=ImageOps.expand(possible,border=1,fill=255)
    ImageDraw.floodfill(padded,(0,0),128)
    removed=padded.crop((1,1,w+1,h+1)).point(lambda v:255 if v==128 else 0)
    fraction=removed.histogram()[255]/(w*h)
    if not .02<=fraction<=.95:
        raise ValueError("Background removal is ambiguous or leaves too little foreground")
    alpha=ImageChops.invert(removed)
    im.putalpha(alpha)
    report=inspect_sprite(im)
    if looks_like_filled_panel(alpha):
        report["warnings"].append("possible_framed_scene")
    report.update(method="border_connected_color",background_rgb=list(bg),tolerance=tolerance,
                  uniform_edge_fraction=round(edge_fraction,5),
                  substantial_regions=significant_components(alpha),
                  note="Hard-edge candidate; connected regions are not a person count. Verify fine details and matte visually.")
    return im,report


def profile_edge_fringe(candidate, background_rgb, tolerance=28):
    """Measure a near-background opaque rim; never erase fine silhouette detail."""
    import numpy as np
    from PIL import ImageFilter
    im=candidate.convert("RGBA")
    a=im.getchannel("A").point(lambda v:255 if v>=128 else 0)
    # Compare only the inner two-pixel opaque strip, not the transparent RGB.
    band=np.asarray(a)>np.asarray(a.filter(ImageFilter.MinFilter(5)))
    rgb=np.asarray(im)[:,:,:3].astype(np.int16)
    dist=np.max(np.abs(rgb-np.asarray(background_rgb,dtype=np.int16)),axis=2)
    near=band & (dist<=min(64,tolerance+14))
    pixels=int(band.sum())
    ratio=float(near.sum())/max(1,pixels)
    return {"method":"opaque_inner_rim_v1","edge_pixels":pixels,
            "near_background_edge_pixels":int(near.sum()),"near_background_fraction":round(ratio,4),
            "possible_color_fringe":bool(pixels>=80 and ratio>.22),
            "advisory_only":True,"pixels_removed":0}


def profile_matte_stability(source, baseline, tolerance=28):
    """Detect a large unstable upper-silhouette region without restoring pixels.

    Pale cloth, hair and other near-background objects can vanish during flood
    fill. Compare a stricter color threshold to the normal matte. Differences
    are evidence of ambiguity, not a semantic foreground mask.
    """
    im=baseline.convert("RGBA")
    alpha=im.getchannel("A").point(lambda a:255 if a>=128 else 0)
    box=alpha.getbbox()
    audit={"method":"upper_matte_tolerance_comparison_v1","advisory_only":True,
           "normal_tolerance":tolerance,"strict_tolerance":min(8,tolerance),
           "possible_upper_matte_loss":False,"pixels_restored":0}
    if not box or max(im.size)>1536 or tolerance<=8:return audit
    try:
        strict,_=matte_plain_background(source,min(8,tolerance))
    except ValueError as exc:
        audit.update(possible_upper_matte_loss=True,reason="stricter_matte_ambiguous",error=str(exc))
        return audit
    x,y,X,Y=box;end=y+max(1,round((Y-y)*.38))
    extra=ImageChops.subtract(strict.getchannel("A"),alpha).crop((x,y,X,end))
    import numpy as np
    from ground_shadow_repair import _components
    arr=np.asarray(extra)>=128
    area=alpha.crop((x,y,X,end)).histogram()[255]
    largest=max((len(points) for points in _components(arr)),default=0)
    count=int(arr.sum())
    threshold=max(24,round(area*.035))
    audit.update(upper_retained_pixels=area,upper_unstable_pixels=count,
                 largest_unstable_region=largest,threshold_pixels=threshold,
                 possible_upper_matte_loss=bool(largest>=threshold),
                 reason="upper_foreground_sensitive_to_tolerance" if largest>=threshold else "no_large_upper_instability")
    return audit


def apply_subject_mask(source, mask):
    """Apply an explicitly supplied same-size subject mask; preserve source RGB.
    White is foreground, black background. This performs no person detection.
    """
    im=open_image(source)
    alpha=open_image(mask,"L")
    if im.size!=alpha.size or im.getchannel("A").getextrema()!=(255,255):
        raise ValueError("Mask must match the opaque source dimensions")
    if alpha.getextrema()!=(0,255):
        raise ValueError("Mask requires both fully transparent and opaque pixels")
    im.putalpha(alpha)
    report=inspect_sprite(im)
    if looks_like_filled_panel(alpha):
        report["warnings"].append("possible_framed_scene")
    report.update(method="explicit_subject_mask", substantial_regions=significant_components(alpha),
                  note="Operator-supplied mask; verify edges and subject before approval.")
    if report["substantial_regions"]!=1:
        report["warnings"].append("ambiguous_foreground_regions")
    return im,report


def save_candidate(source, output, tolerance=28, *, mask=None, draft_pose=None, profile_check=False, profile_id=None):
    source=Path(source).resolve();output=Path(output).resolve()
    if source==output or output.suffix.lower()!=".png":
        raise ValueError("Use a separate PNG path")
    info=output.with_suffix(".matte.json")
    if output.exists() or info.exists(): raise FileExistsError("Candidate output already exists")
    if mask is None:
        im,report=matte_plain_background(source,tolerance)
        if profile_check:
            report["profile_matte_stability"]=profile_matte_stability(source,im,tolerance)
        if draft_pose is not None:
            from sprite_composition import raw_edge_evidence
            from ground_shadow_repair import repair_ground_shadow
            original=im
            cleaned,_,removal,audit=repair_ground_shadow(im,report["background_rgb"],
                pose=draft_pose,raw_edges=raw_edge_evidence(open_image(source)))
            report["ground_shadow_repair"]=audit
            if audit["applied"]:
                before_path=output.with_suffix(".before_shadow.png")
                mask_path=output.with_suffix(".shadow_mask.png")
                if before_path.exists() or mask_path.exists():raise FileExistsError("Shadow audit output already exists")
                original.save(before_path);removal.save(mask_path)
                audit.update(before_file=before_path.name,mask_file=mask_path.name,
                             before_sha256=hashlib.sha256(before_path.read_bytes()).hexdigest(),
                             mask_sha256=hashlib.sha256(mask_path.read_bytes()).hexdigest())
                im=cleaned
                report.update(inspect_sprite(im))
                report.update(method="border_connected_color+flat_ground_shadow",
                              substantial_regions=significant_components(im.getchannel("A")))
            from enclosed_gap_repair import repair_enclosed_gaps
            cleaned,gap_qc,removal,gap_audit=repair_enclosed_gaps(im,report["background_rgb"],
                pose=draft_pose,raw_edges=raw_edge_evidence(open_image(source)),profile_id=profile_id)
            report["enclosed_gap_repair"]=gap_audit
            if gap_audit["applied"]:
                before_path=output.with_suffix(".before_gaps.png")
                mask_path=output.with_suffix(".gap_mask.png")
                if before_path.exists() or mask_path.exists():raise FileExistsError("Gap audit output already exists")
                im.save(before_path);removal.save(mask_path)
                gap_audit.update(before_file=before_path.name,mask_file=mask_path.name,
                      before_sha256=hashlib.sha256(before_path.read_bytes()).hexdigest(),
                      mask_sha256=hashlib.sha256(mask_path.read_bytes()).hexdigest())
                im=cleaned
                report.update(inspect_sprite(im))
                report.update(method=report["method"]+"+enclosed_pockets",
                              substantial_regions=significant_components(im.getchannel("A")))
            if "possible_enclosed_background" in gap_qc["issues"]:
                report["enclosed_gap_qc_issue"]=True
    else:
        if draft_pose is not None:raise ValueError("Draft repairs require an automatic original draft matte")
        mask=Path(mask).resolve()
        if mask==output:
            raise ValueError("Mask and output must be different files")
        im,report=apply_subject_mask(source,mask)
        report["mask_sha256"]=hashlib.sha256(mask.read_bytes()).hexdigest()
    if profile_check and mask is None:
        report["profile_edge_fringe"]=profile_edge_fringe(im,report["background_rgb"],tolerance)
    report["source_sha256"]=hashlib.sha256(source.read_bytes()).hexdigest()
    with output.open("xb") as f: im.save(f,format="PNG")
    report["candidate_sha256"]=hashlib.sha256(output.read_bytes()).hexdigest()
    with info.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source");p.add_argument("output");p.add_argument("--tolerance",type=int,default=28)
    p.add_argument("--mask",help="Explicit grayscale subject mask (white preserves the subject)")
    a=p.parse_args();print(json.dumps(save_candidate(a.source,a.output,a.tolerance,mask=a.mask),indent=2))
