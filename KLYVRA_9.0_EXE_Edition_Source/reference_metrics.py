"""Reference-fit measurements for review triage, never anatomy or identity recognition."""
from collections import Counter
from PIL import Image, ImageChops
from local_engine import open_image

def _mask(im, size):
    return im.getchannel("A").resize(size, Image.Resampling.NEAREST).point(lambda v: 255 if v >= 128 else 0)

def _palette(im, size):
    # Quantized RGB histogram over foreground only; keep the background out.
    rgb = im.convert("RGB").resize(size, Image.Resampling.NEAREST)
    alpha = _mask(im, size)
    pixels = iter(rgb.tobytes())
    counts = Counter(tuple(v // 32 for v in p) for p, a in zip(zip(pixels, pixels, pixels), alpha.tobytes()) if a)
    total = sum(counts.values())
    if not total:
        raise ValueError("Empty reference or candidate")
    return {p: n / total for p, n in counts.items()}

def compare_reference(reference, candidate):
    a, b = open_image(reference), open_image(candidate)
    if abs(a.width / a.height - b.width / b.height) > 0.01:
        raise ValueError("Reference metrics require matching canvas aspect ratios")
    size = (256, round(256 * a.height / a.width))
    am, bm = _mask(a, size), _mask(b, size)
    if not am.getbbox() or not bm.getbbox():
        raise ValueError("Empty foreground")
    intersection = ImageChops.multiply(am, bm).histogram()[255]
    union = ImageChops.lighter(am, bm).histogram()[255]
    iou = intersection / union
    ac, bc = _palette(a, size), _palette(b, size)
    palette = sum(min(n, bc.get(p, 0)) for p, n in ac.items())
    return {"silhouette_iou": round(iou, 4), "foreground_palette_intersection": round(palette, 4),
            "technical_reference_fit": round(0.75 * iou + 0.25 * palette, 4),
            "note": "Heuristic: 75% registered silhouette, 25% foreground palette. Not art, identity, or anatomy approval."}
