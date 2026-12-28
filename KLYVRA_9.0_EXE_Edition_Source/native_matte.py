"""Compare a conservative connected matte to an independent CPU ISNet mask.
Keep original RGB and original frame; do not invent missing anatomy. 
Disagreement is a review signal, not permission to erase a garment.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from sprite_matte import matte_plain_background, looks_like_filled_panel
from sprite_composition import raw_edge_evidence
from studio_sprite_qc import inspect_sprite


def segment_mask(source):
    import onnxruntime as ort
    from rembg import new_session, remove
    if "CPUExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("CPU ONNX execution provider unavailable")
    session = new_session("isnet-general-use", providers=["CPUExecutionProvider"])
    mask = remove(source.convert("RGB"), session=session, only_mask=True)
    return mask.convert("L")


def inspect(candidate, raw_edges):
    qc=inspect_sprite(candidate)
    if looks_like_filled_panel(candidate.getchannel("A")):
        qc["issues"].append("possible_framed_scene")
    if raw_edges:
        qc["issues"].append("raw_frame_contact")
    qc["raw_edge_evidence"]=raw_edges
    qc["passed"]=not qc["issues"]
    return qc


def recover_flat_foreground(raw, segment):
    """Diagnostic reconstruction of opaque flat-art regions missed by ISNet.

    Keep only non-background connected components supported by ISNet. Require
    uniform inset background samples and stability across two color thresholds.
    This is never automatic art approval, and does not synthesize pixels.
    """
    from scipy.ndimage import label
    rgb=np.asarray(raw.convert("RGB"),dtype=np.int16)
    h,w=rgb.shape[:2]
    if min(w,h)<128 or raw.size!=segment.size:
        raise ValueError("Recovery requires matching original and mask")
    a,b=max(2,w//25),max(3,w//12)
    margin=max(3,h//100)
    strips=np.concatenate([rgb[margin:-margin,a:b].reshape(-1,3),
                           rgb[margin:-margin,-b:-a].reshape(-1,3)])
    bg=np.median(strips,axis=0)
    dist=np.max(np.abs(rgb-bg),axis=2)
    if np.quantile(np.max(np.abs(strips-bg),axis=1),.99)>12:
        raise ValueError("Inset backdrop not uniform")
    support=np.asarray(segment.getchannel("A"))>=128
    if not support.any():
        raise ValueError("ISNet support is empty")
    def reconstruct(t):
        labels,n=label(dist>t,structure=np.ones((3,3)))
        sizes=np.bincount(labels.ravel(),minlength=n+1)
        overlap=np.bincount(labels[support],minlength=n+1)
        keep=np.where(overlap>=np.maximum(20,sizes*.12))[0]
        return np.isin(labels,keep[keep>0])
    strict,loose=reconstruct(18),reconstruct(28)
    if not strict.any() or np.count_nonzero(strict^loose)/np.count_nonzero(strict|loose)>.035:
        raise ValueError("Reconstruction threshold unstable")
    if np.count_nonzero(strict&support)/np.count_nonzero(support)<.97:
        raise ValueError("Recovery loses significant ISNet foreground")
    recovered=int(np.count_nonzero(strict&~support))
    if recovered<.03*np.count_nonzero(support):
        raise ValueError("No substantial missing foreground")
    result=raw.copy();result.putalpha(Image.fromarray(np.uint8(strict)*255))
    return result,{"restored_pixels":recovered,"background_rgb":bg.tolist(),
                   "manual_review_required":True,"thresholds":[18,28],
                   "rgb_preserved":True}

def restore_enclosed_color_gaps(raw, color, segment):
    """Recover opaque interior gaps only if both raw color and topology support them.

    Never extend the color outline or change original RGB. Background-like holes,
    contacts with the color silhouette and mixed/nonuniform backdrops stay blocked.
    The result is a technical review candidate, not semantic anatomy approval.
    """
    from scipy.ndimage import label, distance_transform_edt, binary_dilation
    rgb=np.asarray(raw.convert("RGB"),dtype=np.int16)
    h,w=rgb.shape[:2]
    if min(w,h)<128 or color.size!=raw.size or segment.size!=raw.size:
        raise ValueError("Matching masks and sufficient frame required")
    a,b=max(2,w//25),max(3,w//12);m=max(3,h//100)
    sides=np.concatenate([rgb[m:-m,a:b].reshape(-1,3),rgb[m:-m,-b:-a].reshape(-1,3)])
    bg=np.median(sides,axis=0)
    if np.quantile(np.max(np.abs(sides-bg),axis=1),.99)>12:
        raise ValueError("Backdrop lacks uniform inset samples")
    contrast=np.max(np.abs(rgb-bg),axis=2)
    ca=np.asarray(color.getchannel("A"));sa=np.asarray(segment.getchannel("A"))
    c=ca>=128;s=sa>=128
    labels,n=label(c&~s,structure=np.ones((3,3)))
    distance=distance_transform_edt(c)
    sizes=np.bincount(labels.ravel(),minlength=n+1)
    restored=np.zeros(c.shape,bool);records=[]
    for idx in np.where(sizes>=max(24,round(w*h*.00004)))[0]:
        if not idx:continue
        region=labels==idx
        if np.min(distance[region])<3 or np.mean(contrast[region]>14)<.99:continue
        restored|=region
        records.append(int(sizes[idx]))
    if not records:raise ValueError("No enclosed color-supported loss")
    # Restore neighboring soft numerical tails, but never outside the core.
    restore_area=binary_dilation(restored,iterations=2)&(distance>=3)&(contrast>14)
    alpha=sa.copy();alpha[restore_area]=np.maximum(alpha[restore_area],ca[restore_area])
    # ISNet can also leave ghosted opacity across intact opaque cloth/skin.
    # Correct only where BOTH masks classify foreground, the flat background
    # color evidence is strong, and the pixel is safely interior to the silhouette.
    # Feather from 3 to 8 pixels so the outer antialiased edge is untouched.
    before_core=alpha.copy()
    valid=(ca==255)&(alpha>=128)&(contrast>14)&(distance>=3)
    weight=np.clip((distance-3)/5,0,1)
    target=np.rint(alpha.astype(float)+(255-alpha.astype(float))*weight).astype(np.uint8)
    alpha[valid]=target[valid]
    candidate=raw.copy();candidate.putalpha(Image.fromarray(alpha))
    bmask=alpha>=128
    before_iou=np.count_nonzero(c&s)/max(1,np.count_nonzero(c|s))
    after_iou=np.count_nonzero(c&bmask)/max(1,np.count_nonzero(c|bmask))
    if after_iou<.92 or after_iou<=before_iou:
        raise ValueError("Enclosed recovery does not reconcile masks")
    return candidate,{"method":"enclosed_color_gap_v2","components":records,
        "pixels_restored":int(np.count_nonzero((alpha>sa)&(sa<128))),
        "fully_transparent_to_opaque":int(np.count_nonzero((sa==0)&(alpha==255))),
        "interior_soft_alpha_corrected":int(np.count_nonzero(alpha!=before_core)),"alpha_changed_pixels":int(np.count_nonzero(alpha!=sa)),
        "iou_before":round(before_iou,5),"iou_after":round(after_iou,5),
        "rgb_preserved":True,"manual_review_required":True}

def evaluate_mattes(raw, out, *, segmenter=None):
    raw=raw.convert("RGBA")
    if raw.getchannel("A").getextrema()!=(255,255):
        raise ValueError("Expected opaque raw diffusion image")
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    edges=raw_edge_evidence(raw)
    audit={"raw_edges":edges,"rgb_preserved":True,"manual_review_required":True,
           "color_error":None,"segment_error":None,"segmentation_executed":False}
    color=None; cq=None
    try:
        color,_=matte_plain_background(raw)
        cq=inspect(color,edges)
    except ValueError as exc:
        audit["color_error"]=str(exc)
        try:
            from cel_matte import row_gradient_matte
            color,cq=row_gradient_matte(raw)
            cq=inspect(color,edges)
        except ValueError as exc:
            audit["gradient_error"]=str(exc)
    if color is not None:
        color.save(out/"color.png")
        audit["color_qc"]=cq
    seg=None;sq=None
    try:
        alpha=(segmenter or segment_mask)(raw)
        if alpha.mode!="L" or alpha.size!=raw.size:
            raise ValueError("Segmentation must return a matching grayscale mask")
        # Remove only numerical tails, retain all intermediate boundary coverage.
        alpha=alpha.point(lambda v:0 if v<=4 else 255 if v>=251 else v)
        seg=raw.copy();seg.putalpha(alpha)
        sq=inspect(seg,edges)
        seg.save(out/"isnet.png")
        audit["segmentation_executed"]=True
        audit["segment_qc"]=sq
    except Exception as exc:
        audit["segment_error"]=str(exc)
    if seg is not None and color is not None:
        c=np.asarray(color.getchannel("A"))>=128
        s=np.asarray(seg.getchannel("A"))>=128
        union=np.count_nonzero(c|s)
        audit["mask_iou"]=round(np.count_nonzero(c&s)/max(1,union),5)
        audit["color_only_fraction"]=round(np.count_nonzero(c&~s)/max(1,np.count_nonzero(c)),5)
        audit["segment_only_fraction"]=round(np.count_nonzero(s&~c)/max(1,np.count_nonzero(s)),5)
    # Offer a conservative diagnostic reconstruction if opaque clothing has
    # vanished from ISNet. Do not promote a conflicting mask to game approval.
    if seg is not None and (color is None or audit.get("mask_iou",1)<.92):
        try:
            repaired,repair_audit=recover_flat_foreground(raw,seg)
            repaired.save(out/"foreground_recovery.png")
            repair_audit["qc"]=inspect(repaired,edges)
            audit["foreground_recovery"]=repair_audit
        except (ValueError,ImportError) as exc:
            audit["foreground_recovery_error"]=str(exc)
    enclosed=None;eq=None
    if cq and sq and cq["passed"] and sq["passed"] and audit.get("mask_iou",1)<.92:
        try:
            enclosed,enclosed_audit=restore_enclosed_color_gaps(raw,color,seg)
            eq=inspect(enclosed,edges)
            enclosed_audit["qc"]=eq
            enclosed.save(out/"enclosed_recovery.png")
            audit["enclosed_recovery"]=enclosed_audit
        except (ValueError,ImportError) as exc:
            audit["enclosed_recovery_error"]=str(exc)
    # A clipped output remains rejected even if interior opacity improves.
    # Preserve a diagnostic alpha-only candidate separately for visual review.
    if seg is not None and color is not None and audit.get("mask_iou",1)<.96:
        try:
            from matte_consensus import restore_supported_opacity
            opacity,opacity_audit=restore_supported_opacity(raw,color,seg)
            opacity_audit["qc"]=inspect(opacity,edges)
            opacity.save(out/"supported_opacity.png")
            audit["supported_opacity"]=opacity_audit
        except (ValueError,ImportError) as exc:
            audit["supported_opacity_error"]=str(exc)
    # Prefer valid segmented candidate only where color was invalid or both agree.
    # Otherwise keep the known color candidate and explicitly block approval.
    if eq and eq["passed"]:
        candidate,method,qc=enclosed,"isnet_enclosed_color_recovery",dict(eq)
    elif sq and sq["passed"] and (not cq or not cq["passed"] or audit.get("mask_iou",0)>=.92):
        candidate,method,qc=seg,"isnet-general-use",dict(sq)
    elif color is not None:
        candidate,method,qc=color,"connected_color",dict(cq)
    elif seg is not None:
        candidate,method,qc=seg,"isnet-general-use",dict(sq)
    else:
        candidate,method,qc=raw,"unprocessed_opaque",inspect(raw,edges)
    # A minor exterior color fringe is not a reason to change the subject.
    # Apply only to a technically valid independent segmentation and require
    # the new technical QC to pass before adopting the diagnostic candidate.
    if qc["passed"] and sq and sq["passed"] and method=="isnet-general-use":
        try:
            from matte_fringe import trim_low_alpha_backdrop
            cleaned,fringe_audit=trim_low_alpha_backdrop(raw,candidate)
            new_qc=inspect(cleaned,edges)
            fringe_audit["qc"]=new_qc
            audit["fringe_trim"]=fringe_audit
            if new_qc["passed"] and fringe_audit["pixels_removed"]>0:
                candidate,method,qc=cleaned,"isnet_general_use+exterior_fringe_trim",dict(new_qc)
                cleaned.save(out/"fringe_trim.png")
        except (ValueError,ImportError) as exc:
            audit["fringe_trim_error"]=str(exc)
    qc["issues"]=list(qc["issues"])
    if not audit["segmentation_executed"]:
        qc["issues"].append("independent_matte_unavailable")
    if cq and sq and cq["passed"] and sq["passed"] and audit["mask_iou"]<.92 and method!="isnet_enclosed_color_recovery":
        qc["issues"].append("matte_disagreement")
    if audit.get("foreground_recovery") and color is None:
        qc["issues"].append("possible_segment_foreground_loss")
    qc["passed"]=not qc["issues"]
    if candidate.convert("RGB").tobytes()!=raw.convert("RGB").tobytes():
        raise RuntimeError("RGB invariant violated")
    (out/"matte_audit.json").write_text(json.dumps(audit,indent=2))
    return candidate,method,qc,audit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source");p.add_argument("out");p.add_argument("--sha256",required=True)
    a=p.parse_args();src=Path(a.source);out=Path(a.out)
    if hashlib.sha256(src.read_bytes()).hexdigest()!=a.sha256:
        raise ValueError("Prior artifact SHA256 mismatch")
    raw=Image.open(src);raw.load()
    cand,method,qc,audit=evaluate_mattes(raw,out)
    cand.save(out/"candidate.png")
    (out/"review.json").write_text(json.dumps(dict(source_sha256=a.sha256,method=method,qc=qc,
                       candidate_sha256=hashlib.sha256((out/"candidate.png").read_bytes()).hexdigest(),
                       approved_for_game=False,approved_for_training=False),indent=2))
    if not audit["segmentation_executed"]:
        raise RuntimeError("Actual CPU ISNet segmentation did not execute: "+str(audit["segment_error"]))

if __name__=="__main__":
    main()
