"""Prepare an approved original reference for controlled benchmarks and LoRA staging."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageOps

def prepare(source, root):
    import cv2
    import numpy as np
    source, root = Path(source), Path(root)
    with Image.open(source) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGBA")
    if im.width * im.height > 16000000:
        raise ValueError("Reference too large")
    bounds = im.getchannel("A").point(lambda x: 255 if x >= 128 else 0).getbbox()
    if not bounds:
        raise ValueError("Empty reference")
    if bounds == (0, 0, im.width, im.height):
        raise ValueError("Reference must have a transparent margin; inspect alpha first")
    canvas = Image.new("RGBA", (1024, 1536))
    sprite = ImageOps.contain(im.crop(bounds), (860, 1290), Image.Resampling.LANCZOS)
    canvas.alpha_composite(sprite, ((1024-sprite.width)//2, (1536-sprite.height)//2))
    assets = root / "reference_assets"
    assets.mkdir(parents=True, exist_ok=True)
    canvas.save(assets / "approved.png")
    white = Image.new("RGBA", canvas.size, "white")
    white.alpha_composite(canvas)
    edges = cv2.Canny(np.asarray(white.convert("L")), 100, 200)
    Image.fromarray(edges).convert("RGB").save(assets / "approved_edges.png")
    dataset = root / "lora_staging"
    dataset.mkdir(exist_ok=True)
    white.convert("RGB").save(dataset / "reference_001.png")
    (dataset / "reference_001.txt").write_text("klyvraelf, adult dark elf, silver hair, purple and gold fantasy outfit, full body, plain background", encoding="utf-8")
    report = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "source_size": list(im.size), "source_bounds": list(bounds),
              "unique_images": 1, "ready_for_training": False,
              "reason": "One reference only; require rights confirmation and diverse reviewed originals"}
    (dataset / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("--root", default=str(Path(__file__).resolve().parent))
    args = p.parse_args()
    print(json.dumps(prepare(args.source, args.root), indent=2))
