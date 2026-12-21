"""Create a training manifest from explicitly approved original benchmark images."""
import argparse
import hashlib
import json
from pathlib import Path
from lora_dataset import RIGHTS, within
from local_engine import STYLE_ID, open_image
from sprite_quality import review, RUBRIC, inspect_sprite
from sprite_matte import significant_components, looks_like_filled_panel
from studio_sprite_qc import inspect_sprite as studio_inspect_sprite
from sprite_composition import raw_edge_evidence

ART_DIMENSIONS = ("line_clarity", "cel_shading", "face", "hair", "proportions",
                  "pose", "outfit", "originality", "layer_readiness")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_smoke(row):
    return row.get("purpose")=="smoke" or row.get("profile") in ("sdxl_cpu_smoke","sd15_cpu")


def training_candidate(root, row):
    """Resolve the exact candidate eligible for manual review, checking derivation.
    For an isolated sprite trial, a failed requested matte/layout blocks training.
    Legacy benchmark records without requested postprocessing remain reviewable
    unless they record a failure or an explicit matte warning.
    """
    raw=within(root,row["image"])
    raw_sha=digest(raw)
    if row.get("image_sha256") and row["image_sha256"]!=raw_sha:
        raise ValueError("Image changed since generation")
    if row.get("matte_error") or row.get("layout_error"):
        raise ValueError("Requested sprite postprocessing failed")
    # A human art approval cannot silently override a failed technical gate.
    gate=row.get("quality_gate")
    strict=row.get("requested_options",{}).get("single_character") is True
    if gate is not None and gate.get("status")!="needs_review":
        raise ValueError("Technical quality gate rejected candidate")
    if strict:
        if not gate or row.get("studio_qc",{}).get("passed") is not True:
            raise ValueError("Missing passing technical single-character quality gate")
        if raw_edge_evidence(open_image(raw)):
            raise ValueError("Raw frame evidence blocks training")
    requested=row.get("requested_postprocess",{})
    source,name,sha=raw,row["image"],raw_sha
    for stage in ("matte","layout"):
        report=row.get(stage)
        if report is None:
            if requested.get(stage):
                raise ValueError("Requested sprite postprocessing missing: "+stage)
            continue
        if report.get("warnings") or report.get("substantial_regions",1)!=1:
            raise ValueError("Unresolved sprite postprocessing warnings: "+stage)
        if report.get("source_sha256")!=sha:
            raise ValueError("Broken sprite derivation: "+stage)
        name=report["image"]
        source=within(root,name)
        sha=digest(source)
        if report.get("candidate_sha256")!=sha:
            raise ValueError("Sprite derivative changed: "+stage)
        im=open_image(source)
        if (inspect_sprite(im)["warnings"] or significant_components(im.getchannel("A"))!=1
                or looks_like_filled_panel(im.getchannel("A")) or (strict and not studio_inspect_sprite(im)["passed"])):
            raise ValueError("Sprite derivative failed silhouette check: "+stage)
    return name,sha,raw_sha


def review_template(results_path, output):
    """Prepare blank decisions. Do not infer quality, rights or approval."""
    results_path=Path(results_path).resolve()
    rows=json.loads(results_path.read_text(encoding="utf-8"))
    decisions=[]
    for row in rows:
        if not row.get("image") or row.get("error") or is_smoke(row) or row.get("actual",{}).get("style_profile")!=STYLE_ID:
            continue
        try:
            name,sha,raw_sha=training_candidate(results_path.parent,row)
        except ValueError as exc:
            # Integrity failures should not be silently discarded.
            if any(x in str(exc) for x in ("changed","Broken")):
                raise
            continue
        decisions.append({"file":name,"sha256":sha,"decision":"pending",
                          "raw_file":row["image"],"raw_sha256":raw_sha,
                          "rights":None,"permission_note":"","reviewer":"","group":"",
                          "caption":"","scores":dict.fromkeys(RUBRIC,None),
                          "art_scores":dict.fromkeys(ART_DIMENSIONS,None),
                          "notes":""})
    with Path(output).open("x",encoding="utf-8") as f:
        json.dump(decisions,f,ensure_ascii=False,indent=2)
    return decisions


def make_manifest(results_path, approvals_path, output):
    """Keep benchmark images in place; approval hashes bind decisions to exact bytes.

    No score is assigned by software. Rights and visual approval are operator attestations.
    """
    results_path = Path(results_path).resolve()
    root = results_path.parent
    output = Path(output).resolve()
    if output.parent != root or output.exists():
        raise ValueError("Use a new manifest file next to benchmark results")
    results = json.loads(results_path.read_text(encoding="utf-8"))
    approvals = json.loads(Path(approvals_path).read_text(encoding="utf-8"))
    index = {}
    for row in results:
        name = row.get("image")
        if name:
            if name in index:
                raise ValueError("Duplicate benchmark image")
            index[name] = row
            for stage in ("matte","layout"):
                derived=row.get(stage,{}).get("image")
                if derived:
                    if derived in index:
                        raise ValueError("Duplicate benchmark image")
                    index[derived]=row
    manifest, seen = [], set()
    for entry in approvals:
        name = entry["file"]
        if name in seen:
            raise ValueError("Duplicate review decision")
        seen.add(name)
        if entry.get("decision") == "rejected":
            continue
        if entry.get("decision") != "approved":
            raise ValueError("Explicit approved or rejected decision required")
        row = index.get(name)
        if not row or row.get("error") or row.get("actual", {}).get("style_profile") != STYLE_ID:
            raise ValueError("Not a successful benchmark for the approved style profile")
        if is_smoke(row):
            raise ValueError("Technical smoke outputs cannot enter the artistic training set")
        candidate,sha,raw_sha=training_candidate(root,row)
        if candidate!=name:
            raise ValueError("Approve the final derivative instead of the raw image")
        image=within(root,name)
        if entry.get("sha256") != sha:
            raise ValueError("Image changed since visual approval")
        actual_size = tuple(row["actual"]["size"])
        if open_image(within(root,row["image"])).size != actual_size:
            raise ValueError("Image dimensions differ from generation record")
        if not review(entry["scores"])["accepted"]:
            raise ValueError("General visual rubric not passed")
        art = entry["art_scores"]
        if set(art) != set(ART_DIMENSIONS) or any(type(v) is not int or not 3 <= v <= 5 for v in art.values()):
            raise ValueError("Every art-direction criterion needs a passing manual score")
        if min(art["proportions"], art["face"], art["originality"]) < 4:
            raise ValueError("Proportions, face and originality need at least 4/5")
        if entry.get("rights") not in RIGHTS or any(not isinstance(entry.get(k), str) or not entry[k].strip()
                    for k in ("permission_note", "reviewer", "group", "caption")):
            raise ValueError("Rights, reviewer, character group and caption are required")
        manifest.append({k: entry[k] for k in ("file","rights","permission_note","group","caption")}
                        | {"source_sha256":sha, "style_profile":STYLE_ID, "reviewer":entry["reviewer"],
                           "scores":entry["scores"], "art_scores":art,
                           "generation":{"profile":row["profile"],"case":row["case"],"seed":row["seed"],
                                         "raw_sha256":raw_sha,"raw_file":row["image"]}})
    if len(manifest) < 2 or len({r["group"] for r in manifest}) < 2:
        raise ValueError("Need approved samples from at least two character groups")
    with output.open("x",encoding="utf-8") as f:
        json.dump(manifest,f,ensure_ascii=False,indent=2)
    return manifest


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results");p.add_argument("approvals");p.add_argument("output",nargs="?")
    p.add_argument("--template",action="store_true")
    a=p.parse_args()
    if a.template:
        if a.output is not None: p.error("Template takes results and output only")
        print(f"Pending reviews: {len(review_template(a.results,a.approvals))}")
    else:
        if a.output is None: p.error("Approved manifest output required")
        print(f"Approved samples: {len(make_manifest(a.results,a.approvals,a.output))}")
