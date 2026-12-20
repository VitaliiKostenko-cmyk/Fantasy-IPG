"""Compare seeds only when actual conditioning/settings and asset lineage agree."""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
from statistics import mean
from math import isfinite

from reference_review import inspect_results
from reference_metrics import compare_reference

# Actual values are compared, not merely requested profile names.
ACTUAL_KEYS = ("family", "model", "size", "steps", "device", "dtype", "mode",
               "scheduler", "scheduler_class", "adapter_scales", "conditioning",
               "style_profile", "single_character", "ip_variant")
METRIC_KEYS = ("silhouette_iou", "foreground_palette_intersection", "technical_reference_fit")

def signature(row):
    actual = row.get("actual")
    if not isinstance(actual, dict) or any(k not in actual for k in ACTUAL_KEYS[:-1]):
        return None
    return json.dumps({"actual": {k: actual.get(k) for k in ACTUAL_KEYS},
                       "config": row.get("config"), "options": row.get("requested_options"),
                       "assets": row.get("asset_sha256"), "purpose": row.get("purpose"),
                       "postprocess": row.get("requested_postprocess")}, sort_keys=True)

def _path(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Invalid candidate path")
    return path

def _timing(row):
    t = row["actual"].get("timing", {})
    return {k: t.get(k) for k in ("pipeline_reused","load_seconds","inference_seconds",
                                  "identity_embeddings_reused","identity_embedding_seconds",
                                  "text_embeddings_reused","text_embedding_seconds")}

def _finite_seconds(x):
    return type(x) in (int, float) and isfinite(x) and x >= 0

def report(reference, manifest):
    manifest = Path(manifest).resolve()
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    reviewed = inspect_results(reference, [manifest])["candidates"]
    if len(rows) != len(reviewed):
        raise ValueError("Review length mismatch")
    good = [(r,c) for r,c in zip(rows, reviewed) if c["status"] == "needs_review" and signature(r)]
    pair_reports=[]
    for (r,c),(s,d) in combinations(good, 2):
        same_settings = signature(r) == signature(s)
        if not same_settings and r["seed"] != s["seed"]:
            continue
        if same_settings and r["seed"] == s["seed"]:
            continue
        same_seed = r["seed"] == s["seed"]
        fit = compare_reference(_path(manifest.parent,c["candidate"]), _path(manifest.parent,d["candidate"]))
        evidence = "identity_hash_verified_other_asset_hashes_recorded" if r.get("asset_sha256") and s.get("asset_sha256") else "legacy_same_artifact_no_asset_hashes"
        # Only same-settings distinct-seed pairs can establish same-config stability.
        pair_reports.append({"kind": "same_settings_distinct_seeds" if same_settings else "different_settings_same_seed",
                             "profiles": [r["profile"],s["profile"]], "seeds":[r["seed"],s["seed"]],
                             "evidence": evidence, "pairwise_reference_fit":fit,
                             "reference_metric_delta": {k: round(abs(c["reference_metrics"][k]-d["reference_metrics"][k]),4) for k in METRIC_KEYS},
                             "identical_candidate_bytes": c["source_sha256"] == d["source_sha256"],
                             "timing": [_timing(r),_timing(s)],
                             "same_seed": same_seed, "art_approval": False})
    stable=[p for p in pair_reports if p["kind"]=="same_settings_distinct_seeds"]
    timing=[]
    # Within the same actual settings and process, compare cold load + warm load.
    # Different seed sampling time may vary, so do not attribute total difference solely to caching.
    for p in stable:
        a,b=p["timing"]
        if (a["pipeline_reused"] is False and b["pipeline_reused"] is True
            and all(_finite_seconds(x) for x in (a["load_seconds"],b["load_seconds"],a["inference_seconds"],b["inference_seconds"]))):
            timing.append({"seeds":p["seeds"],"load_seconds_saved":round(a["load_seconds"]-b["load_seconds"],3),
                           "first_inference_seconds":a["inference_seconds"],"second_inference_seconds":b["inference_seconds"],
                           "identity_embeddings_reused":b["identity_embeddings_reused"],
                           "first_embedding_seconds":a["identity_embedding_seconds"],"second_embedding_seconds":b["identity_embedding_seconds"],
                           "text_embeddings_reused":b["text_embeddings_reused"],
                           "first_text_embedding_seconds":a["text_embedding_seconds"],"second_text_embedding_seconds":b["text_embedding_seconds"]})
    return {"reference_sha256":hashlib.sha256(Path(reference).read_bytes()).hexdigest(),
            "candidate_count":len(rows),"usable_count":len(good),"same_settings_distinct_seed_pairs":len(stable),
            "pairwise_reports":pair_reports,"same_settings_timing":timing,
            "mean_pairwise_technical_fit":round(mean(p["pairwise_reference_fit"]["technical_reference_fit"] for p in stable),4) if stable else None,
            "note":"Color and silhouette metrics are technical proxies, not semantic style or anatomy scores. Timing does not prove seed-independent speedup."}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference");p.add_argument("manifest");p.add_argument("output")
    a=p.parse_args()
    Path(a.output).write_text(json.dumps(report(a.reference,a.manifest),indent=2),encoding="utf-8")
