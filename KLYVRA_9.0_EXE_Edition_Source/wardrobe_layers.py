"""Export a reversible, aligned clothing edit from two reviewed dressed sprites.

The patch replaces changed opaque pixels only; it never reconstructs obscured pixels.
"""
import json
from pathlib import Path
import shutil
from PIL import Image, ImageChops
from local_engine import open_image
from studio_assets import digest, atomic_json
from studio_refine import difference_mask, retry_mask

def export_wardrobe(library, selector, output):
    child, target, report = library.get(selector)
    if child["status"] != "approved" or not child.get("parent"):
        raise ValueError("Спочатку затвердіть локально змінений спрайт одягу.")
    if child.get("conditioning",{}).get("mode") != "masked_refine":
        raise ValueError("Потрібна локальна правка одягу маскою або областю.")
    parent, base_path, _ = library.get(child["parent"])
    if parent["status"] != "approved":
        raise ValueError("Затвердіть також базовий спрайт.")
    if report.get("source_sha256") != parent["sha256"]:
        raise ValueError("Звіт не відповідає базовому спрайту.")
    mask_path = retry_mask(library,child)
    if report.get("mask_sha256") != digest(mask_path):
        raise ValueError("Звіт не відповідає масці.")
    base, edited, mask = open_image(base_path), open_image(target), open_image(mask_path,"L")
    if base.size != edited.size or base.size != mask.size:
        raise ValueError("Шари не вирівняні.")
    if base.getchannel("A").tobytes() != edited.getchannel("A").tobytes():
        raise ValueError("Альфа-канал змінено.")
    changed = difference_mask(base,edited)
    permitted = ImageChops.multiply(mask.point(lambda v:255 if v else 0),
                                    base.getchannel("A").point(lambda v:255 if v==255 else 0))
    if not changed.getbbox() or ImageChops.multiply(changed,ImageChops.invert(permitted)).getbbox():
        raise ValueError("Немає допустимої локальної правки або змінено пікселі за межами маски.")
    # Because every modified pixel has original alpha=255, alpha-compositing
    # the opaque patch is mathematically exact, even at unchanged soft edges.
    patch = Image.new("RGBA",base.size)
    patch.paste(edited,mask=changed)
    if Image.alpha_composite(base,patch).tobytes() != edited.tobytes():
        raise ValueError("Композиція не відтворює затверджений спрайт.")
    root = Path(output)
    root.mkdir(parents=True,exist_ok=False)
    try:
        base.save(root/"base.png")
        patch.save(root/"wardrobe.png")
        shutil.copyfile(mask_path,root/"selection.png")
        edited.save(root/"preview.png")
        manifest = {
            "schema":1,"operation":"alpha_composite","canvas":list(base.size),
            "base_id":parent["id"],"candidate_id":child["id"],
            "source_sha256":parent["sha256"],"candidate_sha256":child["sha256"],
            "files":{name:digest(root/name) for name in ("base.png","wardrobe.png","selection.png","preview.png")},
            "changed_pixels":changed.histogram()[255],
            "note":"Original visible opaque costume edit only. No reconstruction of hidden body or geometry."
        }
        atomic_json(root/"wardrobe.json",manifest)
        if recomposite_wardrobe(root).tobytes()!=edited.tobytes():
            raise RuntimeError("Export round trip failed")
        # Check source bytes again before considering an export complete.
        if digest(base_path)!=parent["sha256"] or digest(target)!=child["sha256"] or digest(mask_path)!=report["mask_sha256"]:
            raise RuntimeError("Source changed during export")
        return root
    except Exception:
        shutil.rmtree(root)
        raise

def recomposite_wardrobe(folder):
    root=Path(folder)
    data=json.loads((root/"wardrobe.json").read_text(encoding="utf-8"))
    names={"base.png","wardrobe.png","selection.png","preview.png"}
    if data.get("schema")!=1 or data.get("operation")!="alpha_composite" or set(data.get("files",{}))!=names:
        raise ValueError("Invalid wardrobe manifest")
    for name in names:
        if digest(root/name)!=data["files"][name]:
            raise ValueError("Wardrobe file changed")
    base, patch, preview=(open_image(root/name) for name in ("base.png","wardrobe.png","preview.png"))
    if any(list(im.size)!=data["canvas"] for im in (base,patch,preview)):
        raise ValueError("Misaligned wardrobe file")
    result=Image.alpha_composite(base,patch)
    if result.tobytes()!=preview.tobytes():
        raise ValueError("Wardrobe composite differs from reviewed sprite")
    return result
