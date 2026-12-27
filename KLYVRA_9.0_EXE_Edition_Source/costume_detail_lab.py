"""Controlled SDXL upper-costume detail trial on the existing public original.
The alpha and all unmasked pixels are held fixed. A candidate is never approval.
"""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageChops, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent
CONTROL_HASH = "ab46b9d5c61167f06c86896fc2d4b05f27066a6377d97786350b3cdd7b00d489"
BOX = (336, 112, 720, 624)
SIZE = (576, 768)
PROMPT = ("upper-body illustration of an adult dark elf woman, warm brown skin, crimson eyes, "
          "silver-lilac swept ponytail, gold braided headband, closed plum embroidered medieval jacket, "
          "precise tapered ink contours, clear facial planes, clean cel-shaded color blocks, "
          "crisp gold thread and fabric folds, retain original features and colors")
NEG = "altered costume, different hair, different eye color, extra jewelry, distorted face, blurry detail, photographic texture"

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def source():
    path = ROOT / "reference_assets/approved.png"
    meta = json.loads((path.parent / "approved_training.json").read_text(encoding="utf-8"))
    if sha(path) != CONTROL_HASH or meta.get("sha256") != CONTROL_HASH:
        raise ValueError("Public original differs from approved control")
    with Image.open(path) as im:
        if im.size != (1024, 1536) or im.mode != "RGBA":
            raise ValueError("Unexpected original image format")
        return im.copy()

def detail_mask(crop):
    # Erode near-opaque support: no generated color can cross the original edges.
    opaque = crop.getchannel("A").point(lambda v: 255 if v >= 245 else 0)
    safe = opaque.filter(ImageFilter.MinFilter(13))
    interior = Image.new("L", crop.size)
    ImageDraw.Draw(interior).rectangle((16, 16, crop.width-17, crop.height-17), fill=255)
    feather = interior.filter(ImageFilter.GaussianBlur(8))
    # Explicit zero border even after Gaussian blur, without losing alpha.
    return ImageChops.multiply(safe, ImageChops.multiply(interior, feather))

def compose(original, edit):
    crop = original.crop(BOX)
    if edit.size != crop.size:
        raise ValueError("Detail result has unexpected dimensions")
    mask = detail_mask(crop)
    if not mask.getbbox():
        raise ValueError("No opaque detail region")
    changed_crop = Image.composite(edit.convert("RGB"), crop.convert("RGB"), mask).convert("RGBA")
    changed_crop.putalpha(crop.getchannel("A"))
    result = original.copy()
    result.paste(changed_crop, BOX[:2])
    full_mask = Image.new("L", original.size)
    full_mask.paste(mask, BOX[:2])
    delta = ImageChops.difference(result.convert("RGB"), original.convert("RGB"))
    for channel in delta.split():
        if ImageChops.multiply(channel, full_mask.point(lambda v: 0 if v else 255)).getbbox():
            raise RuntimeError("Unmasked pixels changed")
    if result.getchannel("A").tobytes() != original.getchannel("A").tobytes():
        raise RuntimeError("Original alpha changed")
    changed = ImageChops.lighter(ImageChops.lighter(*delta.split()[:2]), delta.split()[2])
    count = sum(changed.histogram()[1:])
    if count == 0:
        raise RuntimeError("No visible detail change")
    return result, full_mask, {"changed_rgb_pixels": count, "unchanged_outside_mask": True,
                               "alpha_exact": True, "source_dimensions": list(original.size)}

def run(output):
    from cpu_preflight import probe
    from local_engine import EngineConfig, LocalEngine
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    original = source()
    crop = original.crop(BOX)
    report = probe()
    (output/"preflight.json").write_text(json.dumps(report, indent=2))
    if report.get("error") and not report.get("cuda_available"):
        raise RuntimeError(report["error"])
    eng = LocalEngine(EngineConfig(family="sdxl", cpu_dtype=report.get("selected_dtype", "bfloat16"),
                                   model_variant="fp16", scheduler="dpmpp_2m_karras"))
    try:
        edit = eng.render(PROMPT, print, reference=crop, size=SIZE, sprite=False, preserve_alpha=False,
                          seed=137, strength=.30, steps=36, guidance_scale=5., negative_detail=NEG)
        actual = eng.last_run
        if not actual or actual.get("mode")!="edit" or not actual.get("denoising_trace") or actual.get("family")!="sdxl":
            raise RuntimeError("Missing pretrained SDXL evidence")
    finally:
        eng.release()
    result, mask, metrics = compose(original, edit)
    edit.save(output/"raw_detail.png")
    mask.save(output/"edit_mask.png")
    result.save(output/"candidate.png")
    (output/"review.json").write_text(json.dumps({"source_sha256": CONTROL_HASH, "crop": BOX, "render_size": SIZE,
          "metrics": metrics, "actual": actual, "candidate_sha256": sha(output/"candidate.png"),
          "training_approved": False, "game_approved": False, "manual_art_review_required": True}, indent=2))
    print(json.dumps(metrics), flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output")
    run(p.parse_args().output)
