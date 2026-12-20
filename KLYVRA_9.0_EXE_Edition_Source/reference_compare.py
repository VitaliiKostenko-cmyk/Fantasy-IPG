"""Compare matched SDXL Base/Plus runs without conflating hardware and cache speed."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image
from reference_review import inspect_results
from reference_metrics import compare_reference
from reference_stability import ACTUAL_KEYS, METRIC_KEYS, report as stability_report


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _legacy_asset_evidence(reference, control, proof):
    if not isinstance(proof, dict) or not all(proof.get(k) for k in
        ("base_commit", "plus_commit", "base_run_id", "plus_run_id")):
        raise ValueError("Incomplete legacy checkout provenance")
    expected = {}
    for name, path in (("identity",Path(reference)), ("control",Path(control))):
        item = proof.get("assets", {}).get(name, {})
        data = path.read_bytes()
        git_sha = hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
        if (item.get("sha256") != _digest(path) or item.get("git_blob_sha") != git_sha
                or Path(item.get("path", "")).name != path.name):
            raise ValueError(f"Legacy checkout provenance does not match {name}")
        expected[name] = item["sha256"]
    return expected


def _load(reference, control, manifest, variant, legacy_proof=None, *, allow_failed_rows=False):
    manifest = Path(manifest).resolve()
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    audit = inspect_results(reference, [manifest])["candidates"]
    expected_assets = {"identity": _digest(reference), "control": _digest(control)}
    matches = {}
    seen=set()
    for row, candidate in zip(rows, audit):
        key = (row["case"], row["seed"])
        if key in seen:
            raise ValueError(f"Duplicate case/seed: {key}")
        seen.add(key)
        # Explicitly failed rows may be omitted in a partial report; a candidate
        # with a tampered hash or a failed matte is never silently dropped.
        if allow_failed_rows and row.get("error") and not row.get("image"):
            continue
        if candidate["status"] != "needs_review":
            raise ValueError(f"Unusable {variant} candidate: {key}")
        recorded = row.get("asset_sha256")
        if recorded == expected_assets:
            asset_evidence = "runtime_hashes"
        elif recorded is None and variant == "base" and legacy_proof is not None:
            if _legacy_asset_evidence(reference, control, legacy_proof) != expected_assets:
                raise ValueError("Invalid legacy checkout provenance")
            opts = row.get("requested_options", {})
            if any(opts.get(k) != Path(legacy_proof["assets"][k]["path"]).name for k in expected_assets):
                raise ValueError("Legacy artifact requests different conditioning asset names")
            asset_evidence = "operator_verified_checkout_assets_no_runtime_hashes"
        else:
            raise ValueError(f"Missing or mismatched conditioning asset hashes: {key}")
        actual = row["actual"]
        config = dict(row["config"])
        # Pre-Plus Base artifacts do not have these two fields.
        observed = actual.get("ip_variant", "base")
        configured = config.pop("ip_variant", "base")
        cache = config.pop("cache_identity_embeddings", False)
        text_cache = config.pop("cache_text_embeddings", False)
        if observed != variant or configured != variant or type(cache) is not bool or type(text_cache) is not bool:
            raise ValueError(f"Wrong adapter variant/cache config: {key}")
        if variant == "plus" and not cache:
            raise ValueError("Expected Plus embedding cache")
        if any(k not in actual for k in ACTUAL_KEYS if k != "ip_variant"):
            raise ValueError(f"Missing actual settings: {key}")
        if actual.get("seed") != row["seed"]:
            raise ValueError(f"Wrong actual seed: {key}")
        if actual.get("recovery") or actual.get("attempts") != 1:
            raise ValueError(f"Generation was recovered/retried: {key}")
        if actual["family"] != "sdxl" or actual["size"] != [640, 960]:
            raise ValueError(f"Not native 640x960 SDXL: {key}")
        path = manifest.parent / candidate["candidate"]
        with Image.open(path) as im:
            if im.size != tuple(actual["size"]):
                raise ValueError(f"Matte resolution mismatch: {key}")
        with Image.open(manifest.parent / row["image"]) as im:
            if im.size != tuple(actual["size"]):
                raise ValueError(f"Raw resolution mismatch: {key}")
        settings = {"actual": {k: actual[k] for k in ACTUAL_KEYS if k != "ip_variant"},
                    "config": config, "prompt": row["prompt"],
                    "options": row["requested_options"], "postprocess": row["requested_postprocess"],
                    "assets": expected_assets, "purpose": row["purpose"]}
        timing = {k: actual.get("timing", {}).get(k) for k in
                  ("pipeline_reused", "load_seconds", "inference_seconds",
                   "identity_embeddings_reused", "identity_embedding_seconds",
                   "text_embeddings_reused", "text_embedding_seconds")}
        matches[key] = (settings, candidate, path, timing, asset_evidence)
    if not matches:
        raise ValueError(f"No {variant} candidates")
    return matches


def compare(reference, control, base_manifest, plus_manifest, *, legacy_base_provenance=None, allow_partial=False):
    if type(allow_partial) is not bool:
        raise ValueError("allow_partial must be boolean")
    base = _load(reference, control, base_manifest, "base", legacy_base_provenance,allow_failed_rows=allow_partial)
    plus = _load(reference, control, plus_manifest, "plus",allow_failed_rows=allow_partial)
    if set(base) != set(plus) and not allow_partial:
        raise ValueError("Base and Plus must cover the same cases and seeds")
    matched=set(base)&set(plus)
    if not matched:
        raise ValueError("No matched Base/Plus seeds")
    pairs = []
    for key in sorted(matched):
        a, b = base[key], plus[key]
        if a[0] != b[0]:
            differing = [k for k in a[0] if a[0][k] != b[0][k]]
            raise ValueError(f"Uncontrolled settings differ for {key}: {differing}")
        ma, mb = a[1]["reference_metrics"], b[1]["reference_metrics"]
        pairs.append({"case": key[0], "seed": key[1],
                      "base_sha256": a[1]["source_sha256"], "plus_sha256": b[1]["source_sha256"],
                      "base_reference_metrics": ma, "plus_reference_metrics": mb,
                      "plus_minus_base": {k: round(mb[k]-ma[k], 4) for k in METRIC_KEYS},
                      "pairwise_fit": compare_reference(a[2], b[2]),
                      "base_timing": a[3], "plus_timing": b[3],
                      "base_asset_evidence": a[4], "plus_asset_evidence": b[4],
                      "approved_for_training": False, "approved_for_game": False})
    return {"reference_sha256": _digest(reference), "control_sha256": _digest(control),
            "pairs": pairs, "matched_seed_count": len(pairs),
            "coverage":{"complete":set(base)==set(plus),"base_only":[list(k) for k in sorted(set(base)-set(plus))],
                        "plus_only":[list(k) for k in sorted(set(plus)-set(base))],
                        "partial_allowed":allow_partial},
            "legacy_base_checkout_provenance": legacy_base_provenance,
            "base_stability": stability_report(reference, base_manifest),
            "plus_stability": stability_report(reference, plus_manifest),
            "note": ("Only adapter variant and cache configuration may differ. Separate runner timings "
                     "are descriptive; cache load savings are measured within a run. "
                     "Metrics are not artistic, semantic identity or anatomy approval.")}


def compare_detail(reference, control, plus_manifest, detail_manifest):
    """Controlled Plus description-only trial: identical assets, seed and all other settings."""
    old=_load(reference,control,plus_manifest,"plus")
    new=_load(reference,control,detail_manifest,"plus")
    if not set(new) <= set(old):
        raise ValueError("Detail seed/case absent in original Plus")
    pairs=[]
    for key in sorted(new):
        a,b=old[key],new[key]
        def non_prompt(settings):
            v=dict(settings)
            v.pop("prompt")
            v["options"]={k:x for k,x in v["options"].items() if k!="negative_detail"}
            v["actual"]=dict(v["actual"])
            cond=v["actual"].pop("conditioning")
            v["guidance_scale"]=cond.get("guidance_scale")
            return v
        if non_prompt(a[0])!=non_prompt(b[0]):
            raise ValueError(f"Uncontrolled non-prompt settings differ for {key}")
        if a[0]["actual"]["conditioning"]==b[0]["actual"]["conditioning"]:
            raise ValueError(f"Actual conditioning unchanged for {key}")
        ma,mb=a[1]["reference_metrics"],b[1]["reference_metrics"]
        pairs.append({"case":key[0],"seed":key[1],
                      "plus_sha256":a[1]["source_sha256"],"detail_sha256":b[1]["source_sha256"],
                      "plus_reference_metrics":ma,"detail_reference_metrics":mb,
                      "detail_minus_plus":{k:round(mb[k]-ma[k],4) for k in METRIC_KEYS},
                      "pairwise_fit":compare_reference(a[2],b[2]),
                      "plus_conditioning":a[0]["actual"]["conditioning"],
                      "detail_conditioning":b[0]["actual"]["conditioning"],
                      "plus_timing":a[3],"detail_timing":b[3],
                      "approved_for_training":False,"approved_for_game":False})
    return {"reference_sha256":_digest(reference),"control_sha256":_digest(control),
            "matched_seed_count":len(pairs),"pairs":pairs,
            "note":"Matched prompt trial; technical metrics only, separate runner timings are descriptive."}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "control", "base_manifest", "plus_manifest", "output"):
        p.add_argument(name)
    p.add_argument("--legacy-base-provenance", help="Explicit checkout asset proof for a legacy Base artifact")
    p.add_argument("--prompt-detail", action="store_true", help="Compare original Plus and revised Plus manifests instead of Base/Plus")
    p.add_argument("--allow-partial", action="store_true", help="Report only matched seeds and explicitly disclose missing coverage")
    a = p.parse_args()
    proof = json.loads(Path(a.legacy_base_provenance).read_text()) if a.legacy_base_provenance else None
    if a.prompt_detail:
        if proof is not None or a.allow_partial:
            p.error("--prompt-detail does not accept legacy Base provenance or partial mode")
        result=compare_detail(a.reference,a.control,a.base_manifest,a.plus_manifest)
    else:
        result=compare(a.reference,a.control,a.base_manifest,a.plus_manifest,legacy_base_provenance=proof,allow_partial=a.allow_partial)
    Path(a.output).write_text(json.dumps(result,indent=2),encoding="utf-8")
