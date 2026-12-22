"""Immutable, explicit character/wardrobe profiles. No image is bundled for
this design; import a user's own approved clothed reference into private local
storage. Prompt constraints are not a geometric or pixel identity guarantee.
"""
import hashlib
import json
from pathlib import Path
from PIL import Image
from character_art import validate_direction
from studio_assets import atomic_json, digest
from studio_sprite_qc import inspect_sprite
from sprite_matte import looks_like_filled_panel

PROFILE_ID = "klyvra_dark_elf"
PROFILE = {
    "id": PROFILE_ID,
    "revision": "approved_elf_2026_12_v1",
    "source_family": "klyvra_dark_elf_design",
    "identity": ["adult dark elf woman", "lavender skin", "magenta eyes", "silver lilac updo", "pointed ears", "gold hoop earrings"],
    "body": ["compact adult body", "natural joint alignment", "balanced limbs", "about six head heights excluding hair bun"],
    "wardrobe": ["plum gold-trimmed asymmetric long cape", "fitted plum medieval bodice", "dark leggings", "thigh straps", "tall laced purple boots", "brown belt and pouch", "sheathed dagger"],
    "style": ["clean dark ink", "flat two-tone cel shading", "graphic hair highlights", "original 2D fantasy RPG sprite"],
}
def profile_record(profile_id):
    if profile_id != PROFILE_ID:raise ValueError("Невідомий профіль персонажа.")
    return json.loads(json.dumps(PROFILE))
def profile_sha256(profile_id):
    return hashlib.sha256(json.dumps(profile_record(profile_id),sort_keys=True,separators=(",",":")).encode()).hexdigest()
def profile_prompt(profile_id,view,pose):
    validate_direction(view,pose)
    if view is None or pose is None:raise ValueError("Потрібні ракурс і поза.")
    p=profile_record(profile_id)
    identity=[v for v in p["identity"] if view!="back" or v!="magenta eyes"]
    # Both encoders receive the core identity and opposite ends of the outfit.
    # Preserve the exact approved costume as a text constraint; no generic
    # user-provided replacement or translated clause is introduced.
    return ", ".join(identity+p["wardrobe"]+p["body"]+p["style"])

class ProfileReferences:
    """Local only, content addressed; replacement requires explicit import."""
    def __init__(self,root):
        self.root=Path(root).resolve()
        self.root.mkdir(parents=True,exist_ok=True)
    def _manifest(self,profile_id):
        profile_record(profile_id)
        return self.root/(profile_id+".json")
    def attach(self,profile_id,source):
        profile_record(profile_id)
        source=Path(source).resolve()
        sha=digest(source)
        with Image.open(source) as im:
            if im.width*im.height>16000000 or im.format not in ("PNG","WEBP","JPEG"):raise ValueError("Invalid reference")
            rgba=im.convert("RGBA")
            qc=inspect_sprite(rgba)
            if not qc["passed"] or looks_like_filled_panel(rgba.getchannel("A")):
                raise ValueError("Потрібен перевірений ізольований спрайт з прозорим фоном.")
            # Keep byte provenance and exact original pixels, no retouching.
            dest=self.root/(profile_id+"-"+sha+".png")
            if not dest.exists():
                with dest.open("xb") as f:rgba.save(f,format="PNG")
            else:
                with Image.open(dest) as existing:
                    if existing.convert("RGBA").tobytes()!=rgba.tobytes() or existing.size!=rgba.size:
                        raise ValueError("Saved reference changed.")
        if digest(source)!=sha:raise ValueError("Source changed during import.")
        record={"schema":1,"profile_id":profile_id,"profile_sha256":profile_sha256(profile_id),
                "source_sha256":sha,"file":dest.name,"sha256":digest(dest),
                "permission":"local_visual_reference_only","approved_for_training":False}
        atomic_json(self._manifest(profile_id),record)
        return record
    def get(self,profile_id):
        p=self._manifest(profile_id)
        if not p.exists():return None
        r=json.loads(p.read_text(encoding="utf-8"))
        expected=profile_id+"-"+r.get("source_sha256","")+".png"
        if (r.get("schema")!=1 or r.get("profile_id")!=profile_id or
            r.get("profile_sha256")!=profile_sha256(profile_id) or r.get("file")!=expected or
            Path(expected).name!=expected):
            raise ValueError("Профіль або референс змінилися. Явно імпортуйте файл повторно.")
        dest=(self.root/expected).resolve()
        if dest.parent!=self.root or not dest.is_file() or digest(dest)!=r.get("sha256"):
            raise ValueError("Референс профілю відсутній або змінений.")
        return dest,r["sha256"]
