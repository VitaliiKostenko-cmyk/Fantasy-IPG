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


def _load(reference, control, manifest, variant):
    manifest = Path(manifest).resolve()
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    audit = inspect_results(reference, [manifest])["candidates"]
    expected_assets = {"identity": _digest(reference), "control": _digest(control)}
    matches = {}
    for row, candidate in zip(rows, audit):
        key = (row["case"], row["seed"])
        if key in matches:
            raise ValueError(f"Duplicate case/seed: {key}")
        if candidate["status"] != "needs_review":
            raise ValueError(f"Unusable {variant} candidate: {key}")
        if row.get("asset_sha256") != expected_assets:
            raise ValueError(f"Missing or mismatched conditioning asset hashes: {key}")
        actual = row["actual"]
        config = dict(row["config"])
        # Pre-Plus Base artifacts do not have these two fields.
        observed = actual.get("ip_variant", "base")
        configured = config.pop("ip_variant", "base")
        cache = config.pop("cache_identity_embeddings", False)
        if observed != variant or configured != variant or type(cache) is not bool:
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
                    "assets": row["asset_sha256"], "purpose": row["purpose"]}
        timing = {k: actual.get("timing", {}).get(k) for k in
                  ("pipeline_reused", "load_seconds", "inference_seconds",
                   "identity_embeddings_reused", "identity_embedding_seconds")}
        matches[key] = (settings, candidate, path, timing)
    if not matches:
        raise ValueError(f"No {variant} candidates")
    return matches


def compare(reference, control, base_manifest, plus_manifest):
    base = _load(reference, control, base_manifest, "base")
    plus = _load(reference, control, plus_manifest, "plus")
    if set(base) != set(plus):
        raise ValueError("Base and Plus must cover the same cases and seeds")
    pairs = []
    for key in sorted(base):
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
                      "approved_for_training": False, "approved_for_game": False})
    return {"reference_sha256": _digest(reference), "control_sha256": _digest(control),
            "pairs": pairs, "matched_seed_count": len(pairs),
            "base_stability": stability_report(reference, base_manifest),
            "plus_stability": stability_report(reference, plus_manifest),
            "note": ("Only adapter variant and cache configuration may differ. Separate runner timings "
                     "are descriptive; cache load savings are measured within a run. "
                     "Metrics are not artistic, semantic identity or anatomy approval.")}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "control", "base_manifest", "plus_manifest", "output"):
        p.add_argument(name)
    a = p.parse_args()
    Path(a.output).write_text(json.dumps(compare(a.reference, a.control, a.base_manifest,
                                               a.plus_manifest), indent=2), encoding="utf-8")
