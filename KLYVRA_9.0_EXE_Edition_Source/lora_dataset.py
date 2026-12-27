"""Prepare an authorized SDXL ImageFolder dataset without uploading or training."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageOps
from local_engine import open_image, flatten

RIGHTS = {"owned", "licensed_for_ml", "public_domain"}


def within(root, value):
    root = Path(root).resolve()
    path = (root / value).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Source path must be a regular file inside the source folder")
    return path


def reject_known_bad_sample(sha,pixels):
    ledger=json.loads(Path(__file__).with_name("lora_rejected_samples.json").read_text(encoding="utf-8"))
    if ledger.get("schema")!=1:raise ValueError("Некоректний журнал відхилених спрайтів.")
    if any(r.get("sha256")==sha or r.get("pixel_sha256")==pixels for r in ledger["samples"]):
        raise ValueError("Спрайт відхилено під час художньої перевірки; не використовуйте для LoRA.")


def plan_dataset(manifest, root, validation_fraction=.2, seed=42):
    root = Path(root).resolve()
    if not 0 < validation_fraction < 1:
        raise ValueError("Validation fraction must be between 0 and 1")
    if not isinstance(manifest, list) or len(manifest) < 2:
        raise ValueError("At least two authorized samples required")
    rows, hashes, lineage_groups, original_groups = [], set(), {}, {}
    for entry in manifest:
        if "approved_for_training" in entry and entry["approved_for_training"] is not True:
            raise ValueError("Pending or rejected candidate is not authorized for training")
        if entry.get("independent_source") is False or entry.get("source_family_inherited") is True:
            raise ValueError("Derivative is not an independent approved training source")
        if entry.get("style_review_status") not in (None,"approved"):
            raise ValueError("Style revision is still pending review")
        if entry.get("rights") not in RIGHTS or not str(entry.get("permission_note", "")).strip():
            raise ValueError("Explicit rights and permission note required for each sample")
        group, caption = entry.get("group"), entry.get("caption")
        if not isinstance(group, str) or not group.strip() or not isinstance(caption, str) or not caption.strip():
            raise ValueError("Caption and group required")
        lineage = entry.get("source_family")
        if lineage is not None:
            if not isinstance(lineage, str) or not lineage.strip():
                raise ValueError("source_family must be a nonempty string")
            # Alternate poses/crops and variants of one source must never leak across splits.
            if lineage in lineage_groups and lineage_groups[lineage] != group:
                raise ValueError("Related source_family must use one dataset group")
            lineage_groups[lineage] = group
        provenance=entry.get("provenance") or {}
        original=provenance.get("original_source_sha256") if isinstance(provenance,dict) else None
        if original:
            reject_known_bad_sample(original,"")
            if original in original_groups and original_groups[original]!=group:
                raise ValueError("Related original_source_sha256 must use one dataset group")
            original_groups[original]=group
        p = within(root, entry["file"])
        if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            raise ValueError("Only static image files allowed")
        if entry.get("source_sha256") and hashlib.sha256(p.read_bytes()).hexdigest() != entry["source_sha256"]:
            raise ValueError("Source image changed since approval")
        im = open_image(p)
        if min(im.size) < 128 or not im.getchannel("A").getbbox():
            raise ValueError("Empty or too small training image")
        reject_known_bad_sample(hashlib.sha256(p.read_bytes()).hexdigest(),hashlib.sha256(str(im.size).encode()+im.convert("RGBA").tobytes()).hexdigest())
        # Pixel hash detects duplicates even with different filename/compression.
        canonical = flatten(im)
        h = hashlib.sha256(str(canonical.size).encode() + canonical.tobytes()).hexdigest()
        if h in hashes:
            raise ValueError("Duplicate training image, including across groups")
        hashes.add(h)
        rows.append((entry, p, h))
    groups = sorted({r[0]["group"] for r in rows}, key=lambda g: hashlib.sha256(f"{seed}:{g}".encode()).hexdigest())
    if len(groups) < 2:
        raise ValueError("At least two groups needed for leakage-resistant validation")
    n = min(len(groups)-1, max(1, round(len(groups)*validation_fraction)))
    valid = set(groups[:n])
    return [(entry, p, h, "validation" if entry["group"] in valid else "train") for entry,p,h in rows]


def dataset_canvas(resolution,mode="square"):
    if type(resolution) is not int or resolution not in (512,768,1024):
        raise ValueError("Resolution must be 512, 768 or 1024")
    if mode=="square":return (resolution,resolution)
    if mode=="portrait":return {512:(384,640),768:(640,896),1024:(832,1216)}[resolution]
    raise ValueError("Unknown dataset canvas mode")

def prepare_image(source,canvas,mode):
    im=open_image(source)
    if mode=="square":
        return ImageOps.pad(flatten(im),canvas,method=Image.Resampling.LANCZOS,color="white")
    # Trim only transparent outer pixels, never cut visible artwork. Allocate
    # stable breathing room around the complete subject on a portrait canvas.
    box=im.getchannel("A").getbbox()
    if not box:raise ValueError("Empty training sprite")
    im=im.crop(box)
    inner=(round(canvas[0]*.84),round(canvas[1]*.84))
    contained=ImageOps.contain(flatten(im),inner,Image.Resampling.LANCZOS)
    result=Image.new("RGB",canvas,"white")
    result.paste(contained,((canvas[0]-contained.width)//2,(canvas[1]-contained.height)//2))
    return result


def prepare(manifest_path, output, validation_fraction=.2, seed=42, resolution=1024,canvas_mode="square"):
    manifest_path = Path(manifest_path).resolve()
    canvas=dataset_canvas(resolution,canvas_mode)
    rows = plan_dataset(json.loads(manifest_path.read_text(encoding="utf-8")), manifest_path.parent,
                        validation_fraction, seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    audit, counts = [], {}
    for split in ("train","validation"):
        folder = output/split
        folder.mkdir()
        metadata = []
        for entry, src, digest, item_split in rows:
            if item_split != split:
                continue
            name = digest[:24]+".png"
            # Pad rather than crop; keep full-body proportions.
            image = prepare_image(src,canvas,canvas_mode)
            image.save(folder/name)
            metadata.append({"file_name": name, "text": entry["caption"]})
            audit.append({"file": name, "split": split, "group": entry["group"],
                          "rights": entry["rights"], "permission_note": entry["permission_note"],
                          "source_family": entry.get("source_family"),
                          "pixel_sha256": digest,
                          "caption_sha256": hashlib.sha256(entry["caption"].encode("utf-8")).hexdigest(),
                          "review": {k: entry[k] for k in ("source_sha256","style_profile","reviewer","scores","art_scores","generation","provenance","style_review_status") if k in entry},
                          "prepared_sha256": hashlib.sha256((folder/name).read_bytes()).hexdigest()})
        (folder/"metadata.jsonl").write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in metadata), encoding="utf-8")
        counts[split] = len(metadata)
    report = {"counts": counts, "resolution":resolution, "canvas":list(canvas),"canvas_mode":canvas_mode,"seed":seed, "entries":audit,
              "note":"Permissions are supplied by the operator, not independently verified. No training performed."}
    (output/"dataset_audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest");p.add_argument("output")
    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--canvas-mode",choices=("square","portrait"),default="square")
    p.add_argument("--validation-fraction",type=float,default=.2)
    a=p.parse_args()
    print(json.dumps(prepare(a.manifest,a.output,a.validation_fraction,a.seed,a.resolution,a.canvas_mode)["counts"]))

