"""Mask-based aligned layer extraction; no hidden anatomy reconstruction."""
from pathlib import Path
import json
import re
from PIL import Image, ImageChops
from local_engine import open_image


def export_layers(source, masks, output):
    im = open_image(source)
    if not masks:
        raise ValueError("At least one mask is required")
    prepared = {}
    covered = Image.new("L", im.size)
    for name, value in masks.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", name) or name.casefold() in {n.casefold() for n in prepared}:
            raise ValueError("Invalid or duplicate layer name")
        m = open_image(value, "L")
        if m.size != im.size or not m.getbbox():
            raise ValueError("Masks must be nonempty and aligned")
        if any(m.histogram()[1:255]):
            raise ValueError("Exclusive layer masks must be binary (0 or 255)")
        if ImageChops.multiply(m, covered).getbbox():
            raise ValueError("Exclusive masks overlap")
        covered = ImageChops.lighter(covered, m)
        layer = im.copy()
        layer.putalpha(ImageChops.multiply(im.getchannel("A"), m))
        if not layer.getchannel("A").getbbox():
            raise ValueError("Mask does not cover visible pixels")
        prepared[name] = layer
    residual = im.copy()
    residual.putalpha(ImageChops.multiply(im.getchannel("A"), ImageChops.invert(covered)))
    if "residual" in {n.casefold() for n in prepared}:
        raise ValueError("residual is reserved")
    prepared["residual"] = residual
    # All validation before output; exclusive masks preserve visible pixels exactly.
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    entries = []
    for name, layer in prepared.items():
        path = root / (name + ".png")
        layer.save(path)
        entries.append(path.name)
    manifest = {"canvas": list(im.size), "layers": entries,
                "note": "Original visible pixels only. Occluded areas not synthesized."}
    (root/"layers.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def recomposite(folder):
    folder = Path(folder)
    manifest = json.loads((folder/"layers.json").read_text(encoding="utf-8"))
    out = Image.new("RGBA", tuple(manifest["canvas"]))
    for entry in manifest["layers"]:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}\.png", entry):
            raise ValueError("Invalid layer path")
        im = open_image(folder / entry)
        if im.size != out.size:
            raise ValueError("Misaligned layer")
        if ImageChops.multiply(out.getchannel("A"), im.getchannel("A")).getbbox():
            raise ValueError("Layers overlap")
        out.alpha_composite(im)
    return out
