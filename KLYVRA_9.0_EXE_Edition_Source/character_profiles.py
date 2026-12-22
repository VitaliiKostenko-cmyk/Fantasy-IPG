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
# TENKO is the user's art-direction label, not a copied game asset or a
# pretrained style model. The original dark-elf record remains byte-compatible
# with 10.15 local imports; all other entries are proposed original designs.
STYLE_LOCK = "tenko_original_cel_rpg_v1"
PROFILE_CONDITIONING_REVISION = "tenko_costume_conditioning_v2"
PROFILE_STYLE = (
    "hand-drawn 2D fantasy RPG", "warm fine ink outlines",
    "two-tone cel shading", "soft secondary shadows", "graphic hair highlights",
)
BODY = ["compact adult proportions", "balanced limbs", "natural joints"]

def _design(key, identity, wardrobe):
    return {"id":key, "revision":"original_roster_2026_12_v1",
            "source_family":"klyvra_"+key+"_design",
            "identity":identity, "wardrobe":wardrobe,
            "body":BODY.copy(), "style":list(PROFILE_STYLE)}

ROSTER = {
    "elf_blonde": _design("elf_blonde",
        ["adult elf woman", "honey blond braided crown", "hazel eyes", "pointed ears", "freckles"],
        ["ivory linen tunic", "rust red embroidered waistcoat", "olive trousers", "brown riding boots", "copper book clasp"]),
    "guard": _design("guard",
        ["adult human woman", "short indigo wavy hair", "gray eyes", "strong brows"],
        ["navy quilted gambeson", "silver shoulder plates", "dark trousers", "black tall boots", "city crest belt"]),
    PROFILE_ID: PROFILE,
    "witch": _design("witch",
        ["adult human witch", "wavy lilac shoulder-length hair", "violet eyes", "angular cheeks"],
        ["deep purple layered robe", "high collar", "charcoal leggings", "black boots", "copper star brooch"]),
    "forest_elf": _design("forest_elf",
        ["adult forest elf woman", "dark moss green braids", "amber eyes", "pointed ears"],
        ["sage green fitted tunic", "ochre embroidered cuffs", "brown trousers", "dark leather boots", "leaf clasp"]),
    "noblewoman": _design("noblewoman",
        ["adult human noblewoman", "golden brown rolled hair", "green eyes", "oval face"],
        ["ivory high-collar blouse", "wine red velvet jacket", "long split plum skirt", "dark riding boots", "pearl brooch"]),
    "bartender": _design("bartender",
        ["adult human innkeeper woman", "auburn curly hair", "brown eyes", "freckles"],
        ["cream linen blouse", "burgundy waistcoat", "brown work skirt", "dark ankle boots", "ochre waist apron"]),
    "rabbitfolk": _design("rabbitfolk",
        ["adult rabbitfolk woman", "cream rabbit ears", "short peach brown hair", "green eyes", "small rabbit tail"],
        ["teal courier coat", "cream fitted shirt", "brown trousers", "dark travel boots", "orange neck scarf"]),
    "catfolk": _design("catfolk",
        ["adult catfolk woman", "dark auburn long hair", "cat ears", "amber eyes", "cat tail"],
        ["charcoal explorer jacket", "burgundy tunic", "dark trousers", "black lace-up boots", "bronze shoulder clasp"]),
}
PROFILE_LABELS = dict(zip(ROSTER, ("Блонді — ельфійка", "Стражниця", "Темна ельфійка", "Відьма", "Лісова ельфійка", "Дворянка", "Барменка", "Кролиця", "Дівчина-кішка")))

def profile_record(profile_id):
    if profile_id not in ROSTER:raise ValueError("Невідомий профіль персонажа.")
    return json.loads(json.dumps(ROSTER[profile_id]))

def profile_ids():
    return tuple(ROSTER)

def visible_identity(profile_id,view):
    return [v for v in profile_record(profile_id)["identity"] if view!="back" or not v.endswith(" eyes")]

def profile_sha256(profile_id):
    return hashlib.sha256(json.dumps(profile_record(profile_id),sort_keys=True,separators=(",",":")).encode()).hexdigest()

def profile_prompt(profile_id,view,pose):
    validate_direction(view,pose)
    if view is None or pose is None:raise ValueError("Потрібні ракурс і поза.")
    p=profile_record(profile_id)
    return ", ".join(visible_identity(profile_id,view)+p["wardrobe"]+p["body"]+p["style"])

def preferred_draft(profile_id,view,has_reference):
    """Original v8 costume-specific guide for all unreferenced supported views.
    The guard text-only 10.18 result included architecture; retry with a
    jacket/armor guide rather than the previous generic mannequin.
    """
    profile_record(profile_id)
    return not has_reference and view in ("front","threequarter")

def roster_status(store):
    """Local reference presence never implies image quality or ML permission."""
    rows=[]
    for key in profile_ids():
        try:
            attached=store.get(key)
            state="локальний референс" if attached else "текстовий проєкт, потрібен референс"
        except (ValueError, OSError):
            state="референс змінений/пошкоджений; повторний імпорт"
        rows.append(f"{PROFILE_LABELS[key]} • {key} — {state}")
    return STYLE_LOCK+"\n"+"\n".join(rows)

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
    def get_record(self,profile_id):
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
        return dest,r
    def get(self,profile_id):
        found=self.get_record(profile_id)
        return (found[0],found[1]["sha256"]) if found else None
