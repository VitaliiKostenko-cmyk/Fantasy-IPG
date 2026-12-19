"""Reference-fit measurements for review triage, never anatomy or identity recognition."""
from collections import Counter
from PIL import Image, ImageChops
from local_engine import open_image

def _mask(im, size):
    return im.getchannel("A").resize(size, Image.Resampling.NEAREST).point(lambda v: 255 if v >= 128 else 0)

def _palette(im, size, band=None):
    # Quantized RGB histogram over foreground only; keep the background out.
    rgb = im.convert("RGB").resize(size, Image.Resampling.NEAREST)
    alpha = _mask(im, size)
    if band is not None:
        rgb, alpha = rgb.crop(band), alpha.crop(band)
    pixels = iter(rgb.tobytes())
    counts = Counter(tuple(v // 32 for v in p) for p, a in zip(zip(pixels, pixels, pixels), alpha.tobytes()) if a)
    total = sum(counts.values())
    if not total:
        if band is not None:
            return {}
        raise ValueError("Empty reference or candidate")
    return {p: n / total for p, n in counts.items()}

def _intersection(a, b):
    return sum(min(n, b.get(p, 0)) for p, n in a.items())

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
    palette = _intersection(ac, bc)
    # Relative to the reference foreground box, registered in the same canvas.
    # They are spatial bands, not semantic segmentation of face/clothes/boots.
    _, top, _, bottom = am.getbbox()
    boundaries = [top, top + (bottom-top)//3, top + 2*(bottom-top)//3, bottom]
    bands = {}
    for name, y0, y1 in zip(("upper", "middle", "lower"), boundaries, boundaries[1:]):
        if y1 > y0:
            box = (0, y0, size[0], y1)
            bands[name] = round(_intersection(_palette(a, size, box), _palette(b, size, box)), 4)
    return {"silhouette_iou": round(iou, 4), "foreground_palette_intersection": round(palette, 4),
            "registered_vertical_palette_bands": bands,
            "technical_reference_fit": round(0.75 * iou + 0.25 * palette, 4),
            "note": "Heuristic: 75% registered silhouette, 25% foreground palette. Not art, identity, or anatomy approval."}
