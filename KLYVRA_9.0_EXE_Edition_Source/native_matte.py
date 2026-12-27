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
    # Prefer valid segmented candidate only where color was invalid or both agree.
    # Otherwise keep the known color candidate and explicitly block approval.
    if sq and sq["passed"] and (not cq or not cq["passed"] or audit.get("mask_iou",0)>=.92):
        candidate,method,qc=seg,"isnet-general-use",dict(sq)
    elif color is not None:
        candidate,method,qc=color,"connected_color",dict(cq)
    elif seg is not None:
        candidate,method,qc=seg,"isnet-general-use",dict(sq)
    else:
        candidate,method,qc=raw,"unprocessed_opaque",inspect(raw,edges)
    qc["issues"]=list(qc["issues"])
    if not audit["segmentation_executed"]:
        qc["issues"].append("independent_matte_unavailable")
    if cq and sq and cq["passed"] and sq["passed"] and audit["mask_iou"]<.92:
        qc["issues"].append("matte_disagreement")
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
