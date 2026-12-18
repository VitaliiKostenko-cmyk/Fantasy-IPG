"""Create a training manifest from explicitly approved original benchmark images."""
import argparse
import hashlib
import json
from pathlib import Path
from lora_dataset import RIGHTS, within
from local_engine import STYLE_ID, open_image
from sprite_quality import review

ART_DIMENSIONS = ("line_clarity", "cel_shading", "face", "hair", "proportions",
                  "pose", "outfit", "originality", "layer_readiness")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
        image = within(root, name)
        sha = digest(image)
        if row.get("image_sha256") and row["image_sha256"] != sha:
            raise ValueError("Image changed since generation")
        if entry.get("sha256") != sha:
            raise ValueError("Image changed since visual approval")
        actual_size = tuple(row["actual"]["size"])
        if open_image(image).size != actual_size:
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
                           "generation":{"profile":row["profile"],"case":row["case"],"seed":row["seed"]}})
    if len(manifest) < 2 or len({r["group"] for r in manifest}) < 2:
        raise ValueError("Need approved samples from at least two character groups")
    with output.open("x",encoding="utf-8") as f:
        json.dump(manifest,f,ensure_ascii=False,indent=2)
    return manifest


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results");p.add_argument("approvals");p.add_argument("output")
    a=p.parse_args()
    print(f"Approved samples: {len(make_manifest(a.results,a.approvals,a.output))}")
