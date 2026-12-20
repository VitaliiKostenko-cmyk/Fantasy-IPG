"""Technical quality gates and documented human review, not anatomy recognition."""
from pathlib import Path
from PIL import Image, ImageChops, ImageOps, ImageStat
from local_engine import open_image

RUBRIC = ("anatomy", "identity", "style", "clothing", "pose", "layer_alignment")


def inspect_sprite(image):
    im = open_image(image)
    alpha = im.getchannel("A")
    box = alpha.point(lambda x: 255 if x >= 128 else 0).getbbox()
    total = im.width * im.height
    hist = alpha.histogram()
    transparent = hist[0] / total
    opaque = hist[255] / total
    alpha_bbox = list(box) if box and transparent > 0 else None
    touches = bool(box and (box[0] == 0 or box[1] == 0 or box[2] == im.width or box[3] == im.height))
    warnings = []
    if not box:
        warnings.append("no_visible_foreground")
    if transparent == 0:
        warnings.append("no_transparent_background")
    if alpha_bbox and touches:
        warnings.append("foreground_touches_edge")
    if 0 < transparent < 0.02:
        warnings.append("very_little_transparency")
    return {"size": list(im.size), "transparent_fraction": round(transparent, 5),
            "opaque_fraction": round(opaque, 5), "foreground_box": alpha_bbox,
            "warnings": warnings}


def compare_pixels(reference, candidate, mask=None):
    """Exact registered-pixel statistics. Do not interpret as facial identity."""
    a, b = open_image(reference), open_image(candidate)
    if a.size != b.size:
        raise ValueError("Pixel comparisons require aligned canvases")
    diff = ImageChops.difference(a, b)
    channels = diff.split()
    changed = ImageChops.lighter(ImageChops.lighter(channels[0], channels[1]),
                                 ImageChops.lighter(channels[2], channels[3])).point(lambda p: 255 if p else 0)
    report = {"mean_absolute_rgba_difference": round(sum(ImageStat.Stat(diff).mean)/4, 5),
              "changed_fraction": round(changed.histogram()[255] / (a.width*a.height), 5),
              "alpha_identical": channels[3].getbbox() is None}
    if mask is not None:
        m = open_image(mask, "L")
        if m.size != a.size:
            raise ValueError("Mask not aligned")
        outside = m.point(lambda p: 255 if p == 0 else 0)
        report["changed_outside_mask_pixels"] = ImageChops.multiply(changed, outside).histogram()[255]
    return report


def review(scores):
    """Require manual 0–5 ratings for each dimension. No automatic anatomy claim."""
    if set(scores) != set(RUBRIC) or any(type(v) is not int or v not in range(6) for v in scores.values()):
        raise ValueError("All rubric ratings must be integers from 0 to 5")
    return {"scores": dict(scores), "average": round(sum(scores.values()) / len(RUBRIC), 2),
            "accepted": min(scores.values()) >= 3 and scores["anatomy"] >= 4 and scores["identity"] >= 4}


def validate_landmarks(points, size):
    """Optional manually annotated normalized coordinates and head/body ratio."""
    required = ("crown", "chin", "left_shoulder", "right_shoulder", "left_ankle", "right_ankle")
    if set(points) != set(required):
        raise ValueError("Missing or unexpected landmark")
    for p in points.values():
        if len(p) != 2 or any(not isinstance(v, (int, float)) or not 0 <= v <= 1 for v in p):
            raise ValueError("Landmarks must be normalized x,y")
    head = points["chin"][1] - points["crown"][1]
    body = (points["left_ankle"][1]+points["right_ankle"][1])/2 - points["crown"][1]
    if head <= 0 or body <= head:
        raise ValueError("Invalid standing landmark ordering")
    return {"crown_to_ankle_head_lengths": round(body/head, 3),
            "shoulder_width_head_heights": round(abs(points["left_shoulder"][0]-points["right_shoulder"][0])
                                                  * size[0] / (head * size[1]), 3)}
