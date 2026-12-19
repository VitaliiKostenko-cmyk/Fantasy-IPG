"""Validate downloaded benchmark artifacts and stage a non-approved LoRA review queue."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image
from graphics_benchmark import candidate_gate
from reference_metrics import compare_reference

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def inspect_layout(manifest, row, matte):
    """Verify a standardized game canvas without mistaking resizing for native inference."""
    meta = row["layout"]
    layout = (manifest.parent / meta["image"]).resolve()
    if not layout.is_relative_to(manifest.parent):
        raise ValueError("Invalid layout artifact path")
    if digest(layout) != meta["candidate_sha256"] or digest(matte) != meta["source_sha256"]:
        raise ValueError("Layout hash or matte lineage mismatch")
    with Image.open(layout) as im, Image.open(matte) as src:
        if list(im.size) != meta["size"] or im.mode != "RGBA":
            raise ValueError("Layout size or image mode mismatch")
        gate = candidate_gate(im)
        return {"image": meta["image"], "sha256": digest(layout),
                "canvas_size": list(im.size), "source_matte_size": list(src.size),
                "native_generation_size": (row.get("actual") or {}).get("size"),
                "resampled_layout": True, "foreground_gate": gate,
                "approved_for_training": False, "approved_for_game": False}


def inspect_results(reference, manifests):
    reference = Path(reference).resolve()
    rows = []
    for manifest in manifests:
        manifest = Path(manifest).resolve()
        for row in json.loads(manifest.read_text(encoding="utf-8")):
            item = {"profile": row["profile"], "case": row["case"], "seed": row["seed"],
                    "reference_sha256": digest(reference), "generation": row.get("actual"),
                    "status": "rejected", "approved_for_training": False,
                    "approved_for_game": False, "rights_confirmed": False, "review": row.get("review"),
                    "source_family": "reference:" + digest(reference)}
            try:
                if row.get("purpose") != "art_candidate" or not row.get("matte") or row.get("error"):
                    raise ValueError("No usable art candidate")
                if row.get("asset_sha256", {}).get("identity") not in (None, item["reference_sha256"]):
                    raise ValueError("Identity asset hash does not match the reviewed reference")
                meta = row["matte"]
                candidate = (manifest.parent / meta["image"]).resolve()
                raw = (manifest.parent / row["image"]).resolve()
                if any(not p.is_relative_to(manifest.parent) for p in (candidate, raw)):
                    raise ValueError("Invalid artifact path")
                if digest(candidate) != meta["candidate_sha256"] or digest(raw) != row["image_sha256"] or digest(raw) != meta["source_sha256"]:
                    raise ValueError("Artifact hash mismatch")
                with Image.open(candidate) as im:
                    gate = candidate_gate(im)
                    item.update(candidate=meta["image"], source_sha256=digest(candidate),
                                quality_gate=gate, reference_metrics=compare_reference(reference, im))
                item["status"] = gate["status"]
                if row.get("layout"):
                    try:
                        item["verified_layout"] = inspect_layout(manifest, row, candidate)
                    except (KeyError, ValueError, OSError) as exc:
                        item["layout_error"] = str(exc)
            except (KeyError, ValueError, OSError) as exc:
                item["reason"] = str(exc)
            rows.append(item)
    eligible = [r for r in rows if r["status"] == "needs_review"]
    eligible.sort(key=lambda r: r["reference_metrics"]["technical_reference_fit"], reverse=True)
    return {"reference_sha256": digest(reference), "candidates": rows,
            "technical_leader": eligible[0]["profile"] if eligible else None,
            "technical_leader_seed": eligible[0]["seed"] if eligible else None,
            "ready_for_training": False, "training_count": 0,
            "note": "Technical leader only. All candidates require explicit art review and rights confirmation; no training."}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference"); p.add_argument("output"); p.add_argument("manifests", nargs="+")
    a = p.parse_args()
    report = inspect_results(a.reference, a.manifests)
    Path(a.output).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"technical_leader": report["technical_leader"], "candidate_count": len(report["candidates"])}))
