"""Lazy, single-pipeline local sprite generation (Diffusers 0.32.2)."""
from dataclasses import dataclass, replace
import gc
import hashlib
from math import isfinite
from time import perf_counter
import os
from pathlib import Path
from secrets import randbits
from threading import RLock
from uuid import uuid4

from PIL import Image, ImageOps
from character_art import ART_REVISION, STYLE_CORE, STYLE_DETAIL, FACE_DETAIL, CLOTHING, PROPORTION_CORE, direction_text, art_checklist, validate_direction

MODELS = {
    "sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
    "sd15": "stable-diffusion-v1-5/stable-diffusion-v1-5",
}
IP_PLUS_WEIGHT = "ip-adapter-plus_sdxl_vit-h.safetensors"
IP_PLUS_ENCODER = "models/image_encoder"
CONTROL_MODELS = {
    "sdxl": "diffusers/controlnet-canny-sdxl-1.0",
    "sd15": "lllyasviel/control_v11p_sd15_canny",
}
IP_WEIGHTS = {
    "sdxl": ("sdxl_models", "ip-adapter_sdxl.safetensors"),
    "sd15": ("models", "ip-adapter_sd15.safetensors"),
}
# Generic original game-art direction, not a reproduction of a named game asset.
STYLE_ID = "original_cel_rpg_v1"
STYLE = ("hand-drawn 2D RPG sprite, medieval fantasy, dark ink contours, flat colors, two-tone cel shading, "
         "graphic highlights, expressive eyes, defined hair strands, compact stylized adult proportions")
NEGATIVE = "blurry, low quality, extra limbs, malformed hands, cropped head, cropped feet"
SPRITE_NEGATIVE = ("photorealism, 3d render, painterly brush texture, heavy airbrushing, "
                   "cluttered costume, incoherent ornaments, extreme proportions, "
                   "long distorted limbs, extra fingers, noisy outlines, videogame HUD, text, watermark")


STYLE_ANCHOR = "clean dark ink, flat colors, two-tone cel shading, hand-drawn 2D RPG"

SINGLE_CHARACTER = "one character only, zoomed out full body, blank margins, plain solid background"
FRAMING_RETRY = "one character only, distant full-body view, blank margins, plain solid background"
SINGLE_NEGATIVE = "cropped head, cropped feet, inset portrait, background panels, character sheet, multiple views, picture frame, decorative border, multiple characters, scenery"
ANATOMY_NEGATIVE = "extra limbs, malformed hands, extra fingers, twisted joints, overlapping feet"
ART_NEGATIVE_CORE = "3d render, photorealism, painterly texture, noisy outlines, text, watermark"


def art_prompt(prompt, sprite=True):
    if sprite:
        return f"{prompt}, {STYLE}", f"{NEGATIVE}, {SPRITE_NEGATIVE}"
    return prompt, NEGATIVE


def fit_prompt(tokenizer, primary, secondary=""):
    """Bound the actual tokenizer's sequence, not an approximate word count."""
    if tokenizer is None:
        return ", ".join(x for x in (primary,secondary) if x)
    limit = tokenizer.model_max_length - tokenizer.num_special_tokens_to_add(pair=False)
    if limit <= 0:
        raise ValueError("Invalid tokenizer token limit")
    text = ", ".join(x for x in (primary,secondary) if x)
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= limit:
        return text
    # Decode the bounded prefix, then recheck in case BPE boundary changes.
    while ids:
        ids = ids[:limit]
        bounded = tokenizer.decode(ids, skip_special_tokens=True)
        if len(tokenizer.encode(bounded, add_special_tokens=False)) <= limit:
            return bounded
        ids.pop()
    return ""


def fit_subject_prompt(tokenizer, prefix, subject, suffix="", *, tail_priority=False):
    """Pack whole comma-separated subject clauses into the actual CLIP budget.

    Encoder 1 prioritizes the beginning. Encoder 2 can retain the identity
    clause and prioritize later costume/footwear details. Never split a selected
    clause merely to use the last few tokens; single long free-text clauses fall
    back to the normal bounded prefix. The two encoder texts retain source order.
    """
    if tokenizer is None:
        return fit_prompt(None, ", ".join(x for x in (prefix,subject) if x), suffix)
    clauses=[x.strip() for x in subject.split(",") if x.strip()]
    if len(clauses)<2:
        return fit_prompt(tokenizer, ", ".join(x for x in (prefix,subject) if x), suffix)
    limit=tokenizer.model_max_length-tokenizer.num_special_tokens_to_add(pair=False)
    def assemble(selected):
        return ", ".join([prefix]+[clauses[i] for i in sorted(selected)])
    def fits(value):
        return len(tokenizer.encode(value,add_special_tokens=False))<=limit
    if not fits(assemble({0})):
        return fit_prompt(tokenizer, prefix+", "+subject, suffix)
    selected={0}
    order=range(len(clauses)-1,0,-1) if tail_priority else range(1,len(clauses))
    for i in order:
        if fits(assemble(selected|{i})):selected.add(i)
    # Do not leave dangling suffix words ("coherent", "warm") when all
    # available tokens are consumed by the actual subject. Prefer complete
    # descriptors independent of how many tokens a phrase uses.
    result=assemble(selected)
    for clause in (v.strip() for v in suffix.split(",") if v.strip()):
        candidate=", ".join((result,clause))
        if fits(candidate):result=candidate
    return result


def fit_negative_clauses(tokenizer,*groups):
    """Keep complete, unique negative constraints within each encoder budget."""
    selected=[]
    limit=None if tokenizer is None else tokenizer.model_max_length-tokenizer.num_special_tokens_to_add(pair=False)
    for group in groups:
        for clause in (x.strip() for x in group.split(",") if x.strip()):
            if clause.casefold() in {x.casefold() for x in selected}:continue
            candidate=", ".join(selected+[clause])
            if limit is None or len(tokenizer.encode(candidate,add_special_tokens=False))<=limit:
                selected.append(clause)
    return ", ".join(selected)


def natural_figure_conditioning(tok,tok2,prompt,negative_detail=""):
    """Shared, whole-clause SDXL tag budget for original anime figures.

    Require identity, visible face/hair/eyes, stance and footwear in both
    encoders before optional embellishments. Never prioritize the tail over
    character identity. Expand remaining detail in source order, independently
    of the tokenizers' differing BPE boundaries.
    """
    import re
    clauses=[c.strip() for c in prompt.split(",") if c.strip()]
    boilerplate={"solo","one adult character","full body","feet visible","centered","clean lineart","cel shading",
        "1girl","1boy","adult woman","adult man","simple background","flat uniform backdrop","blank margins","best quality"}
    source=[c for c in clauses if c.casefold() not in boilerplate]
    female=bool(re.search(r"\b(?:woman|female|1girl)\b",prompt,re.I))
    male=not female and bool(re.search(r"\b(?:man|male|1boy)\b",prompt,re.I))
    gender="1girl, adult woman" if female else "1boy, adult man" if male else "adult character"
    def compact(c):
        c=re.sub(r"^(?:an? |the )(?=original|adult|fantasy)","",c,flags=re.I)
        c=re.sub(r"\b(?:expressive|detailed|anatomically coherent|natural adult|thin expressive|crisp two-tone)\s+(?=brown eyes|blue eyes|green eyes|iris highlights|hands|proportions|ink lines|cel shading)","",c,flags=re.I)
        # Collapse redundant adjectives while keeping requested material/colors.
        c=re.sub(r"\s+with (?:leather )?seam lines$","",c,flags=re.I)
        return c.strip()
    source=[compact(c) for c in source]
    bg=[c for c in source if re.search(r"\bbackground\b",c,re.I)]
    # The first content clause is the original subject except when the direct
    # request started with background/framing.
    subject=next((c for c in source if re.search(r"\b(?:woman|man|elf|guard|knight|mage|warrior|traveler|character|person|merchant|ranger|witch)\b",c,re.I)),None)
    if subject:
        subject=re.sub(r"\b(?:original|adult|woman|man)\b","",subject,flags=re.I)
        subject=" ".join(subject.split())
    def matches(pat):
        return [c for c in source if re.search(pat,c,re.I) and not re.search(r"\bbackground\b",c,re.I)]
    identity=matches(r"\b(?:hair|braids?|hairstyle|ponytail|updo|eyes|skin|ears|complexion)\b")
    # Distinguish explicit eye/hair identity from generic quality modifiers.
    identity=[c for c in identity if c.casefold() not in ('expressive eyes','detailed eyes','eyes')]
    pose=matches(r"\b(?:standing|seated|sitting|kneeling|walking|profile|three-quarter|front view|rear view|back view|arms relaxed|arms at (?:her |his |the )?sides)\b")
    wardrobe=matches(r"\b(?:cape|cloak|tunic|armor|armour|dress|skirt|trousers|pants|boots?|shoes?|belt|gloves?|shirt|coat|jacket|vest|robe|uniform|pauldrons?|greaves?)\b")
    # Keep a single canonical shared order. Prioritize face and the request's
    # garments before decorative/quality text. Model-facing tag "1girl" is
    # accompanied by the explicit adult descriptor.
    parts=["solo",gender,subject or "", "full body", *pose[:2], *identity[:4],
        *wardrobe[:7], "clean lineart", "cel shading", bg[0] if bg else "", "blank margins", "best quality"]
    tokenizers=[t for t in (tok,tok2) if t is not None]
    def packed(groups):
        accepted=[];seen=set()
        for group in groups:
            for c in (v.strip() for v in group.split(",") if v.strip()):
                key=c.casefold()
                if key in seen:continue
                candidate=", ".join(accepted+[c])
                if all(len(t.encode(candidate,add_special_tokens=False))<=t.model_max_length-t.num_special_tokens_to_add(pair=False) for t in tokenizers):
                    accepted.append(c);seen.add(key)
        return ", ".join(accepted)
    core=packed(parts+["visible feet","natural hands","expressive face","two-tone shadows"])
    # No asymmetric tail selection. Both CLIP encoders see the exact same
    # character description; use optional clauses only if both can carry them.
    full=packed([core]+[c for c in source if c not in identity+wardrobe+pose+bg and c!=subject
                         and not re.search(r"\b(?:original adult|adult fantasy)\b",c,re.I)])
    forbidden="helmet, face mask, glowing eyes, monster face" if (female or male) and not re.search(r"\b(?:helmet|mask|glowing eyes|monster|undead|faceless|hooded|masked|visor)\b",prompt,re.I) else ""
    pose_neg="outstretched arms, raised arms" if re.search(r"\barms (?:relaxed at|at) (?:her |his |the )?sides\b",prompt,re.I) else ""
    wardrobe_neg="baggy pants, balloon trousers" if re.search(r"\b(?:slim|fitted) (?:\w+ )?(?:pants|trousers)\b",prompt,re.I) else ""
    background_neg="floor shadow, floor line, decorative border" if any(re.search(r"\b(?:plain|flat|uniform)\b",c,re.I) for c in bg) else ""
    neg=packed(["multiple characters, cropped head, cropped feet, extra limbs, extra fingers, malformed hands, twisted joints, overlapping feet",
        forbidden,pose_neg,wardrobe_neg,background_neg,"chibi, doll, photorealistic, 3d render, sketch, blurry, low quality",negative_detail,NEGATIVE])
    out={"prompt":full,"negative_prompt":neg}
    if tok2 is not None:out.update(prompt_2=full,negative_prompt_2=neg)
    return out


def bounded_prompts(pipe, prompt, sprite, single_character=False, negative_detail="", framing_retry=False, *, view=None, pose=None, draft=False, profile_id=None):
    tok = getattr(pipe,"tokenizer",None)
    tok2 = getattr(pipe,"tokenizer_2",None)
    neg = NEGATIVE + (", " + SPRITE_NEGATIVE if sprite else "")
    framing = (FRAMING_RETRY if framing_retry else SINGLE_CHARACTER) + ", " if single_character else ""
    if negative_detail:
        neg = negative_detail + ", " + neg
    if single_character:
        # Distinct dual-encoder priorities: don't let a long negative retry
        # suppress anatomy or art constraints from both 75-token budgets.
        neg = ", ".join(x for x in (SINGLE_NEGATIVE, ANATOMY_NEGATIVE, negative_detail, ART_NEGATIVE_CORE, "blurry, low quality") if x)
    if draft:
        framing="one full-body sprite, white background, clear margins, "
    structured = direction_text(view, pose)
    if draft:
        # Shorter direction leaves real CLIP tokens for identity and outfit.
        # The original posed geometry separately expresses the stance.
        structured=", ".join(x for x in ({"front":"front view","threequarter":"three-quarter view"}.get(view),
             {"neutral":"relaxed stance","alert":"relaxed ready stance, bent elbows","seated":"seated, feet visible"}.get(pose)) if x)
    # Keep view/pose and opaque adult costume ahead of long descriptions. Leave
    # portrait/edit/legacy non-single generation semantics unchanged.
    direction = (structured + ", ") if structured else ""
    style = STYLE
    if single_character and sprite:
        style = ", ".join(x for x in (STYLE_CORE, STYLE_DETAIL, FACE_DETAIL if view != "back" else "") if x)
        primary = framing + direction + CLOTHING
        if draft: primary = framing+direction+"adult, medieval fantasy, finished cel shading, shorter legs, larger head"
    else:
        primary = framing + prompt
    args = {"prompt":fit_subject_prompt(tok,primary,prompt,style) if single_character and sprite else fit_prompt(tok,primary,style if sprite else ""),
            "negative_prompt":fit_prompt(tok,neg)}
    if tok2 is not None:
        # Subject priority in encoder 1, style priority in encoder 2.
        # Single-sprite encoder 2 gets a compact style anchor before details.
        # Encoder 1 still prioritizes framing and the requested appearance.
        # Put framing on both CLIP encoders, before long subject descriptions.
        # Keep this alternate anchor compact so distinctive costume details still fit.
        style_frame = ("clean ink, two-tone cel shading, distant full-body view, blank margins"
                       if framing_retry else "clean ink, two-tone cel shading, zoomed out full body")
        if draft: style_frame="cel-shaded fantasy RPG, full body, white background, clean ink"
        if single_character and sprite:
            # Token budgets prioritize the pose, art and face cues on encoder 2.
            # For rear view no contradictory "expressive eyes" instruction.
            anchor = ", ".join(x for x in (style_frame, direction.rstrip(", "), CLOTHING) if x)
            details = ", ".join(x for x in ("warm outlines", FACE_DETAIL if view != "back" else "", STYLE_DETAIL) if x)
            if draft:
                # Reserve token budget for identity and outfit in both encoders.
                anchor = ", ".join(x for x in (style_frame, direction.rstrip(", "), "clothed adult, compact proportions") if x)
                details = "expressive eyes, flat colors, graphic highlights"
            elif structured:
                # For an explicit directed shot, reserve artist cues even for long
                # descriptions. Encoder 1 still gives subject details priority.
                anchor += ", plain solid background, flat colors, adult proportions, " + ("clear face" if view != "back" else "coherent hair")
            args["prompt_2"] = fit_subject_prompt(tok2,anchor,prompt,details,tail_priority=True)
        else:
            args["prompt_2"] = fit_prompt(tok2,STYLE,prompt) if sprite else fit_prompt(tok2,framing+prompt)
        negative_style = (SINGLE_NEGATIVE+", " if single_character else "") + (negative_detail+", " if negative_detail else "") + SPRITE_NEGATIVE
        if single_character and sprite:
            negative_style = ", ".join(x for x in (SINGLE_NEGATIVE, ART_NEGATIVE_CORE, negative_detail, ANATOMY_NEGATIVE) if x)
        args["negative_prompt_2"] = fit_prompt(tok2,negative_style,NEGATIVE) if sprite else fit_prompt(tok2,neg)
    # v7 demonstrated that different SDXL encoders can lose the same character's
    # identity: the second prompt contained no woman, hair, or eye color.
    # Pack a shared identity/wardrobe/pose core against BOTH actual tokenizers.
    if not sprite and not single_character and prompt.startswith("solo, one adult character, full body,"):
        args.update(natural_figure_conditioning(tok,tok2,prompt,negative_detail))
    if draft:
        # Keep framing/anatomy on encoder 1 and the caller's actual costume
        # constraints on encoder 2, without overflowing both CLIP budgets.
        defects="blank face, mannequin, rough sketch, cast shadow, ground shadow, elongated legs, modern streetwear"
        framing_defects="cropped head, cropped feet, multiple views, background panels, extra limbs, malformed hands"
        args["negative_prompt"]=fit_negative_clauses(tok,framing_defects,defects,negative_detail,ART_NEGATIVE_CORE)
        if tok2 is not None:
            args["negative_prompt_2"]=fit_negative_clauses(tok2,negative_detail,defects,framing_defects,ART_NEGATIVE_CORE)
    if profile_id is not None:
        from character_profiles import profile_prompt,profile_record,visible_identity,PROFILE_ID
        if prompt!=profile_prompt(profile_id,view,pose):raise ValueError("Profile prompt must preserve canonical identity and wardrobe")
        p=profile_record(profile_id)
        identity=visible_identity(profile_id,view)
        # Compact, explicit identity + style anchors in BOTH encoders. Reserve
        # a wardrobe slot for footwear, then add other complete descriptors.
        pose_text= {"neutral":"standing", "alert":"ready stance", "seated":"seated"}[pose]
        view_text= {"front":"front view", "threequarter":"three-quarter view", "side":"side profile", "back":"rear view"}[view]
        background="plain pale blue-gray background" if profile_id in (PROFILE_ID,"elf_blonde","guard","rabbitfolk","catfolk") else "plain light background"
        # Do not repeat animal-species tokens in either encoder. Distinct
        # human facial features and visible hair receive priority over ears.
        ears=""
        if profile_id in ("rabbitfolk","catfolk"):
            ears="rabbit ears above hair" if profile_id=="rabbitfolk" else "cat ears above hair"
            identity=[v for v in identity[1:] if " ears" not in v]
            identity.insert(0,"adult human-faced woman" if view!="back" else "adult human woman")
        # Allocate identity before optional style clauses. CLIP counts punctuation
        # and subwords, not whitespace; don't spend both encoders on repetitions.
        hair=next((v for v in identity if any(k in v for k in ("hair","updo","braid"))),"")
        eyes=next((v for v in identity if v.endswith(" eyes")),"")
        species=next((v for v in identity if v=="pointed ears"),"")
        complexion="lavender skin" if profile_id==PROFILE_ID else ""
        key_identity=", ".join(v for v in (identity[0],complexion,hair,eyes,species,ears) if v)
        face="defined eyelids, natural hands" if view!="back" else "natural hands"
        if profile_id in ("rabbitfolk","catfolk"):
            face="human nose, human mouth, visible hair" if view!="back" else "natural hands"
        if pose=="neutral":pose_text="relaxed standing"
        core=f"full-body, {view_text}, {pose_text}, {background}, cel shading, fully clothed"
        shoes=next((v for v in p["wardrobe"] if "boots" in v),"")
        art="compact adult proportions, fine ink, layered cel shadows"
        detail="soft secondary shadows, medieval fantasy"
        costume_focus={"noblewoman":"long split plum skirt", "bartender":"ochre waist apron",
                       "elf_blonde":"rust embroidered waistcoat", "guard":"silver shoulder plates",
                       "klyvra_dark_elf":"gold cape edging", "forest_elf":"ochre cuffs",
                       "rabbitfolk":"orange neck scarf", "catfolk":"bronze shoulder clasp",
                       "witch":"copper star brooch"}.get(profile_id,"")
        # Pass individual identity clauses so the fitter cannot skip an entire
        # bundle if only its final descriptor exceeds the budget.
        anchors=[identity[0],complexion,hair,eyes,species,ears]
        args["prompt"]=fit_negative_clauses(tok,core,*anchors,p["wardrobe"][0],shoes,"both arms visible" if profile_id=="elf_blonde" else "",face,costume_focus,art,detail,*identity[1:],*p["wardrobe"][1:])
        if tok2 is not None:
            args["prompt_2"]=fit_negative_clauses(tok2,core,*anchors,p["wardrobe"][0],costume_focus,shoes,"both arms visible" if profile_id=="elf_blonde" else "",art,detail,face,*p["wardrobe"][1:],*identity[1:])
        negatives="wrong costume, cropped head, cropped feet, extra limbs, malformed hands, chibi, ground shadow, pedestal, floor ornament, decorative border, magic circle, modern streetwear"
        specific_by_profile={
          PROFILE_ID:"pale peach skin, brown armor, missing pointed ears, drawn blade, white fur collar, short cape, ankle boots, stiletto heels",
          "guard":"chalk white face, brown hair, red lipstick, wide shoulder pads, gray tunic, drawn sword, helmet, pillars, archway, architecture",
          "witch":"bare feet, exposed toes, chalk white face, bare ankles",
          "elf_blonde":"missing arms, detached hands, eyeglasses, orange hair, pointed curled shoes",
          "forest_elf":"orange hair, brown hair, oversized leaf pauldrons, jagged hem",
          "bartender":"burgundy sleeves, knee-high boots, bulky shoulders, modern jacket",
          "rabbitfolk":"hood, animal mask, rabbit head, fur collar",
          "catfolk":"cat face, cat mask, fur covered head, feline muzzle",
          "noblewoman":"walking stick, cane, staff, short bob, shoulder cape, short peplum, drawn sword, modern jacket, oversized shoulders"}
        specific=specific_by_profile.get(profile_id,"")
        if profile_id not in (PROFILE_ID,"guard"):
            specific=fit_negative_clauses(None,specific,"sword, weapon, oversized shoulder armor")
        identity_defects="male character, beard, mustache"
        if profile_id in ("rabbitfolk","catfolk"):
            identity_defects="animal head, muzzle, snout, furry face, paws, "+identity_defects
        detail_defects="rigid mannequin, flat paper cutout, featureless face, pointed footwear, oversized shoulders, malformed fingers, photorealism, 3D render"
        scene_defects="signature, watermark, cast shadow, architecture, archway, pillars, scenery, picture frame"
        args["negative_prompt"]=fit_negative_clauses(tok,identity_defects if profile_id in ("rabbitfolk","catfolk") else "",negatives,specific,"signature, watermark",scene_defects,identity_defects,negative_detail,detail_defects,ART_NEGATIVE_CORE)
        if tok2 is not None:args["negative_prompt_2"]=fit_negative_clauses(tok2,identity_defects,specific,"signature, watermark",detail_defects,scene_defects,negative_detail,negatives,ART_NEGATIVE_CORE)
    return args


MAX_PIXELS = 16_000_000


@dataclass(frozen=True)
class EngineConfig:
    family: str = "sdxl"
    model: str = ""
    lora: str = ""
    lora_scale: float = 0.8
    control_model: str = ""
    ip_scale: float = 0.55
    offline: bool = False
    cpu_fallback: bool = True
    cpu_dtype: str = "float32"
    model_variant: str = ""
    scheduler: str = "default"
    control_scale: float = 0.75
    ip_variant: str = "base"
    cache_identity_embeddings: bool = False
    cache_text_embeddings: bool = False

    def __post_init__(self):
        if self.ip_variant not in ("base", "plus") or (self.ip_variant == "plus" and self.family != "sdxl"):
            raise ValueError("IP-Adapter Plus is supported only for SDXL")
        if type(self.cache_identity_embeddings) is not bool:
            raise ValueError("cache_identity_embeddings must be boolean")
        if type(self.cache_text_embeddings) is not bool:
            raise ValueError("cache_text_embeddings must be boolean")
        if self.scheduler not in ("default","dpmpp_2m_karras","euler_ancestral"):
            raise ValueError("Unsupported diffusion scheduler")
        if self.model_variant not in ("","fp16"):
            raise ValueError("Unsupported model weight variant")
        if self.cpu_dtype not in ("float32","bfloat16"):
            raise ValueError("CPU dtype must be float32 or bfloat16")
        if self.family not in MODELS:
            raise ValueError("family must be sdxl or sd15")
        if not 0 <= self.lora_scale <= 2 or not 0 <= self.ip_scale <= 1:
            raise ValueError("Adapter scale out of range")
        if not 0 <= self.control_scale <= 2:
            raise ValueError("ControlNet scale out of range")
        if self.lora:
            p = Path(self.lora)
            if p.suffix.lower() != ".safetensors" or not p.is_file():
                raise ValueError("LoRA must be an existing local .safetensors file")

    @classmethod
    def from_env(cls):
        return cls(
            family=os.environ.get("KLYVRA_GRAPHICS_FAMILY", "sdxl"),
            model=os.environ.get("KLYVRA_GRAPHICS_MODEL", ""),
            lora=os.environ.get("KLYVRA_GRAPHICS_LORA", ""),
            control_model=os.environ.get("KLYVRA_GRAPHICS_CONTROL", ""),
            control_scale=float(os.environ.get("KLYVRA_GRAPHICS_CONTROL_SCALE", "0.75")),
            ip_scale=float(os.environ.get("KLYVRA_GRAPHICS_IP_SCALE", "0.55")),
            lora_scale=float(os.environ.get("KLYVRA_GRAPHICS_LORA_SCALE", "0.8")),
            offline=os.environ.get("HF_HUB_OFFLINE") == "1",
            cpu_fallback=os.environ.get("KLYVRA_GRAPHICS_CPU_FALLBACK", "1") == "1",
            cpu_dtype=os.environ.get("KLYVRA_GRAPHICS_CPU_DTYPE","float32"),
            model_variant=os.environ.get("KLYVRA_GRAPHICS_VARIANT",""),
            scheduler=os.environ.get("KLYVRA_GRAPHICS_SCHEDULER","default"),
            ip_variant=os.environ.get("KLYVRA_GRAPHICS_IP_VARIANT","base"),
            cache_identity_embeddings=os.environ.get("KLYVRA_GRAPHICS_CACHE_IDENTITY","0") == "1",
            cache_text_embeddings=os.environ.get("KLYVRA_GRAPHICS_CACHE_TEXT","0") == "1",
        )


def latent_health(latents):
    """Read one scalar per denoising step; report numeric health, never art quality."""
    if latents is None:
        return None
    peak=float(latents.detach().abs().amax().item())
    if not isfinite(peak):
        raise FloatingPointError("Non-finite diffusion latent; invalid image rejected")
    return peak


def configure_scheduler(pipe, name):
    """Switch from checkpoint defaults only when a caller explicitly requests it."""
    if name == "default":
        return
    if name == "euler_ancestral":
        from diffusers import EulerAncestralDiscreteScheduler
        pipe.scheduler=EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
        return
    if name != "dpmpp_2m_karras":
        raise ValueError("Unsupported diffusion scheduler")
    from diffusers import DPMSolverMultistepScheduler
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, algorithm_type="dpmsolver++",
        solver_order=2, use_karras_sigmas=True)


def generation_settings(vram_gib, prompt, family="sd15", constrained=False):
    """Heuristic, not a guarantee of fitting particular hardware."""
    if family not in MODELS:
        raise ValueError("Unknown model family")
    portrait = any(x in prompt.casefold() for x in
                   ("portrait", "портрет", "sprite", "спрайт", "персонаж", "character"))
    landscape = any(x in prompt.casefold() for x in ("landscape", "панорама", "пейзаж"))
    if family == "sdxl":
        short, long = (768, 1152) if vram_gib >= 10 else (640, 960) if vram_gib >= 6 else (512, 768)
    else:
        short, long = (512, 768) if vram_gib >= 6 else (512, 512)
    if constrained:
        short, long = (min(short,384), min(long,576)) if family == "sd15" else (min(short,512), min(long,768))
    size = (long, short) if landscape else (short, long) if portrait else (short, short)
    return dict(width=size[0], height=size[1], num_inference_steps=28 if family == "sdxl" else 25,
                guidance_scale=6.0 if family == "sdxl" else 7.0)


def cpu_memory_budget(config, controlled=False, ip=False):
    """Conservative available-RAM estimates; not a guarantee of successful loading."""
    if config.family == "sdxl":
        return (9 if config.cpu_dtype=="bfloat16" else 15) + (3 if controlled else 0) + (2 if ip else 0)
    return (4 if config.cpu_dtype=="bfloat16" else 6) + (2 if controlled else 0) + (1 if ip else 0)


def check_cpu_memory(config, controlled=False, ip=False, available=None):
    if available is None:
        try:
            from cpu_preflight import available_ram
            available=available_ram()
        except (ImportError,OSError):
            return None
    needed=cpu_memory_budget(config,controlled,ip)
    if available < needed:
        raise RuntimeError(f"Недостатньо доступної RAM для {config.family.upper()} на CPU: "
                           f"{available:.1f} ГБ, орієнтовно потрібно {needed} ГБ. "
                           "Закрийте інші програми або використайте CUDA GPU. "
                           "Модель не замінено автоматично.")
    return {"available_gib":round(available,2),"estimated_needed_gib":needed}


def check_offload_memory(config, controlled=False, ip=False, available=None):
    """CPU-offloaded FP16 weights still require system RAM; refuse unsafe loading."""
    if available is None:
        try:
            from cpu_preflight import available_ram
            available=available_ram()
        except (ImportError,OSError):
            return None
    needed=(8 if config.family=="sdxl" else 4)+(3 if controlled else 0)+(2 if ip else 0)
    if available < needed:
        raise RuntimeError(f"Недостатньо RAM для CPU offload: {available:.1f} ГіБ, орієнтовно потрібно {needed} ГіБ. Закрийте інші програми.")
    return {"available_gib":round(available,2),"estimated_needed_gib":needed}


def qc_retry_negative(issues):
    hints={
      "insufficient_transparency":"detailed background, busy scenery, patterned backdrop",
      "possible_upper_matte_loss":"pale collar blending with backdrop, white fur collar, low contrast silhouette",
      "foreground_coverage":"extreme zoom, tiny distant figure, oversized character",
      "empty_foreground":"empty scene, absence of character",
      "clipped_or_no_margin":"close-up, cropped head, cropped boots, cut-off limbs",
      "subject_too_small":"distant subject, tiny figure, wide shot",
      "draft_low_head_detail":"blank face, featureless mask, mannequin, unfinished sketch",
      "flat_foreground":"flat silhouette, monochrome shape, featureless face",
      "multiple_large_regions":"multiple people, detached objects, duplicated limbs",
      "possible_framed_scene":"rectangular illustration, poster frame, character card",
      "alpha_haze":"mist, fog, glowing aura, blurry outline",
      "visible_border":"cropped composition, foreground touching frame",
      "fragmented_foreground":"floating particles, scattered debris, detached costume details",
      "possible_background_panels":"background panels, striped backdrop, rectangular background",
      "possible_inset_or_extra_subject":"inset portrait, character sheet, detached head, second subject",
      "raw_frame_contact":"cropped head, cropped boots, figure touching frame, architecture, columns, archway",
      "possible_enclosed_background":"white spaces between body and arms, enclosed background pockets",
      "possible_pale_floor_residue":"cast shadow, pale floor shadow, floor, shadow under feet",
      "possible_profile_floor_ornament":"floor ornament, magic circle, ground ribbon, pedestal",
      "possible_profile_contact_oval":"wide ground shadow, oval floor shadow, contact ellipse",
      "possible_profile_floor_line":"ground line, floor stroke, cast shadow",
      "possible_profile_shadow_fragment":"cast shadow, floor shadow, detached gray fragment, floor ornament",
      "possible_profile_detached_mark":"signature, watermark, stray marks, ground shadow",
      "possible_ground_shadow":"ground shadow, floor, stray signature, isolated background",
    }
    return ", ".join(dict.fromkeys(hints[k] for k in issues if k in hints))[:500]


def cuda_failure(exc):
    msg = str(exc).lower()
    if "out of memory" in msg or type(exc).__name__ == "OutOfMemoryError":
        return "oom"
    if any(x in msg for x in ("cuda", "cublas", "cudnn", "device-side assert")):
        return "cuda"
    return None


def open_image(value, mode="RGBA"):
    if isinstance(value, Image.Image):
        if value.width * value.height > MAX_PIXELS:
            raise ValueError("Image too large")
        return ImageOps.exif_transpose(value).convert(mode)
    with Image.open(value) as im:
        if im.width * im.height > MAX_PIXELS:
            raise ValueError("Image too large")
        return ImageOps.exif_transpose(im).convert(mode)


def flatten(im):
    rgba = im.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, "white")
    bg.alpha_composite(rgba)
    return bg.convert("RGB")


def fit_box(size, canvas):
    scale = min(canvas[0] / size[0], canvas[1] / size[1])
    w, h = (max(1, round(n * scale)) for n in size)
    x, y = (canvas[0] - w) // 2, (canvas[1] - h) // 2
    return x, y, x + w, y + h


def fit(im, canvas, box, mask=False, background="white"):
    out = Image.new("L" if mask else "RGB", canvas, 0 if mask else background)
    out.paste(im.resize((box[2]-box[0], box[3]-box[1]),
                        Image.Resampling.NEAREST if mask else Image.Resampling.LANCZOS), box[:2])
    return out


def identity_canvas(im):
    """Square-pad a portrait so the vision encoder cannot center-crop its limbs."""
    rgb = flatten(im)
    side = max(rgb.size)
    return fit(rgb, (side, side), fit_box(rgb.size, (side, side)))


class GenerationCancelled(RuntimeError): pass
class QualityRejected(RuntimeError):
    def __init__(self,message,path=None):
        super().__init__(message); self.path=path

def process_memory():
    """Process resident/peak memory, independent of VRAM."""
    result={"rss_mib":None,"peak_rss_mib":None}
    try:
        import psutil
        try:
            info=psutil.Process().memory_info()
            result["rss_mib"]=round(info.rss/2**20,2)
            peak=getattr(info,"peak_wset",None)
            if peak is not None:result["peak_rss_mib"]=round(peak/2**20,2)
        except psutil.Error:pass
    except (ImportError,OSError):pass
    try:
        import resource,sys
        result["peak_rss_mib"]=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=="darwin" else 1024),2)
    except (ImportError,OSError):pass
    return result

def convert_plain_sdxl_mode(pipe, mode):
    """Share resident four-channel SDXL modules across text, img2img and inpainting.
    Offload hooks and adapters are deliberately excluded by the caller.
    """
    from diffusers import AutoPipelineForText2Image,AutoPipelineForImage2Image,AutoPipelineForInpainting
    if getattr(pipe.unet.config,"in_channels",None)!=4:
        raise ValueError("Only four-channel SDXL can safely share inpainting weights")
    cls={"text":AutoPipelineForText2Image,"edit":AutoPipelineForImage2Image,"mask":AutoPipelineForInpainting}[mode]
    converted=cls.from_pipe(pipe,add_watermarker=getattr(pipe,"watermark",None) is not None)
    for name in ("unet","vae","text_encoder","text_encoder_2"):
        if getattr(converted,name,None) is not getattr(pipe,name,None):
            raise RuntimeError("SDXL mode conversion did not reuse resident weights")
    # Isolate scheduler history/timesteps between invocations.
    converted.scheduler=type(pipe.scheduler).from_config(pipe.scheduler.config)
    # The VAE is shared: preserve its existing slicing/tiling settings.
    # The resident builder already enables both, but a custom pipeline may not.
    return converted


class LocalEngine:
    def __init__(self, config=None, torch_module=None, pipeline_factory=None, *, output=None, pipeline_converter=None):
        self.config = config or EngineConfig.from_env()
        self._torch = torch_module
        self._factory = pipeline_factory or self._build
        self._mode_converter = pipeline_converter or (convert_plain_sdxl_mode if pipeline_factory is None else None)
        self.pipe = None
        self._key = None
        self._identity_cache = None
        self._text_cache = None
        self._cuda_disabled = False
        self._resident_cuda_index = None
        self._cpu_fallback_failed_gpu = False
        self.vram = 0
        self.lock = RLock()
        self.last_run = None
        self.output = Path(output) if output else None
        self._matte_session = None
        self._auto_profile = None  # successful auto-size budget/recovery level for resident pipeline

    def torch(self):
        if self._torch is None:
            import torch
            self._torch = torch
        return self._torch

    def diagnostics(self):
        t = self.torch()
        result = dict(device="cpu", free_gib=0., total_gib=0., name="CPU", error=None, device_index=None)
        if self._cuda_disabled:
            result["error"] = "CUDA disabled after a previous driver error; restart to retry GPU"
            return result
        try:
            if t.cuda.is_available():
                index=int(t.cuda.current_device()) if hasattr(t.cuda,"current_device") else 0
                free, total = t.cuda.mem_get_info()
                result.update(device="cuda", device_index=index, name=t.cuda.get_device_name(index),
                              free_gib=free / 2**30, total_gib=total / 2**30)
                self.vram = result["total_gib"]
        except Exception as exc:
            self._cuda_disabled = True
            result["error"] = str(exc)
        return result

    def available_vram(self):
        return self.diagnostics()["free_gib"]

    def _clear(self):
        pipe = self.pipe
        old_device=self._resident_cuda_index
        self._resident_cuda_index=None
        self._cpu_fallback_failed_gpu=False
        self.pipe, self._key = None, None
        self._identity_cache = None
        self._text_cache = None
        self._auto_profile = None
        # The CPU ONNX segmenter is sizeable too. Drop it when releasing
        # the pipeline or replacing incompatible weights, before RAM preflight.
        # Warm same-mode draws still reuse it, and no CUDA policy is weakened.
        self._matte_session = None
        if pipe is not None:
            try:
                if hasattr(pipe, "remove_all_hooks"):
                    pipe.remove_all_hooks()
            except Exception:
                pass
        del pipe
        gc.collect()
        if not self._cuda_disabled and self._torch is not None:
            try:
                if self._torch.cuda.is_available():
                    cuda=self._torch.cuda
                    if old_device is not None and hasattr(cuda,"device"):
                        # Trim the allocator on the GPU that owned the pipeline,
                        # even if the user has selected another GPU since.
                        with cuda.device(old_device):cuda.empty_cache()
                    else:cuda.empty_cache()
            except Exception:
                pass

    def _warm_cuda_budget(self, diag, previous):
        """Cold-equivalent capacity with resident PyTorch allocations counted.
        Cap at the previous successful budget; external VRAM pressure may
        reduce automatic dimensions even though the weights remain reusable.
        Explicit sizes are still preserved by render().
        """
        try:
            reserved=self.torch().cuda.memory_reserved()/2**30
            if not isfinite(reserved) or reserved<0:
                return previous
            capacity=min(diag["total_gib"],diag["free_gib"]+reserved)
            return max(0.,min(previous,capacity))
        except (AttributeError,RuntimeError,TypeError,ValueError):
            return previous

    def _trim_idle_cuda_cache(self, diag):
        """Only trim unused allocator blocks under warm low-free pressure.

        Live weights/embeddings remain resident. Never change explicit sizes or
        drop a pipeline based solely on an allocator statistic.
        """
        if diag.get("device")!="cuda" or diag["free_gib"]>=1.5 or self._cuda_disabled:
            return diag,False
        try:
            cuda=self.torch().cuda
            idle=(cuda.memory_reserved()-cuda.memory_allocated())/2**30
            if not isfinite(idle) or idle<.5:
                return diag,False
            cuda.empty_cache()
            return self.diagnostics(),True
        except (AttributeError,RuntimeError,TypeError,ValueError):
            return diag,False

    def _vram_measure(self, policy, reset=False):
        """Best-effort CUDA allocator telemetry. No invented measurements on CPU."""
        if policy=="cpu" or self._cuda_disabled: return None
        try:
            cuda=self.torch().cuda
            if reset: cuda.reset_peak_memory_stats()
            free,total=cuda.mem_get_info()
            return {"free_mib":round(free/2**20,2),"total_mib":round(total/2**20,2),
                    "allocated_mib":round(cuda.memory_allocated()/2**20,2),
                    "reserved_mib":round(cuda.memory_reserved()/2**20,2),
                    "peak_allocated_mib":round(cuda.max_memory_allocated()/2**20,2),
                    "peak_reserved_mib":round(cuda.max_memory_reserved()/2**20,2)}
        except Exception: return None

    def _build(self, mode, controlled, ip, policy):
        import diffusers as d
        t = self.torch()
        cfg = self.config
        prefix = "StableDiffusionXL" if cfg.family == "sdxl" else "StableDiffusion"
        suffix = {"text": "Pipeline", "edit": "Img2ImgPipeline", "mask": "InpaintPipeline"}[mode]
        cls = getattr(d, prefix + ("ControlNet" if controlled else "") + suffix)
        if policy == "cpu":
            check_cpu_memory(cfg,controlled,ip)
        elif policy in ("offload","sequential"):
            check_offload_memory(cfg,controlled,ip)
        dtype = getattr(t, cfg.cpu_dtype) if policy == "cpu" else t.float16
        kw = dict(torch_dtype=dtype, use_safetensors=True, local_files_only=cfg.offline)
        if controlled:
            kw["controlnet"] = d.ControlNetModel.from_pretrained(
                cfg.control_model or CONTROL_MODELS[cfg.family], **kw)
        if ip and cfg.ip_variant == "plus":
            # Plus SDXL weights require ViT-H, not the base IP-Adapter's encoder.
            from transformers import CLIPVisionModelWithProjection
            kw["image_encoder"] = CLIPVisionModelWithProjection.from_pretrained(
                "h94/IP-Adapter", subfolder=IP_PLUS_ENCODER,
                torch_dtype=dtype, local_files_only=cfg.offline)
        if cfg.model_variant:
            kw["variant"] = cfg.model_variant
        elif cfg.family == "sdxl" and not cfg.model and (policy != "cpu" or cfg.cpu_dtype == "bfloat16"):
            kw["variant"] = "fp16"
        pipe = cls.from_pretrained(cfg.model or MODELS[cfg.family], **kw)
        configure_scheduler(pipe, cfg.scheduler)
        if cfg.lora:
            p = Path(cfg.lora)
            pipe.load_lora_weights(str(p.parent), weight_name=p.name, adapter_name="sprite",
                                   use_safetensors=True, local_files_only=True)
            pipe.set_adapters(["sprite"], adapter_weights=[cfg.lora_scale])
        if ip:
            subfolder, weight = IP_WEIGHTS[cfg.family]
            if cfg.ip_variant == "plus":
                weight = IP_PLUS_WEIGHT
            pipe.load_ip_adapter("h94/IP-Adapter", subfolder=subfolder, weight_name=weight,
                                 local_files_only=cfg.offline)
            pipe.set_ip_adapter_scale(cfg.ip_scale)
        pipe.enable_vae_slicing()
        pipe.enable_vae_tiling()
        # PyTorch 2.x SDPA: do not stack attention slicing on top of it.
        # Diffusers offload defaults to cuda:0 if gpu_id is omitted. Bind
        # hooks to the selected device, not just the allocator telemetry.
        cuda_index=int(t.cuda.current_device()) if policy!="cpu" else None
        if policy == "offload":
            pipe.enable_model_cpu_offload(gpu_id=cuda_index)
        elif policy == "sequential":
            pipe.enable_sequential_cpu_offload(gpu_id=cuda_index)
        else:
            pipe.to(device=f"cuda:{cuda_index}" if policy=="cuda" else policy, dtype=dtype)
        return pipe

    def _switch_resident_mode(self, mode, controlled, ip, status):
        """Return whether resident weights were shared; never bypass a cold-load RAM check."""
        if self._key is None or self.pipe is None or not self._mode_converter:
            return False
        source,old_control,old_ip,policy,cfg=self._key
        if (cfg!=self.config or cfg.family!="sdxl" or cfg.lora or
            old_control or old_ip or controlled or ip or policy not in ("cpu","cuda") or
            (policy=="cuda" and self._cuda_disabled) or source==mode or not {source,mode}<={"text","edit","mask"}):
            return False
        try:
            converted=self._mode_converter(self.pipe,mode)
            if converted is None:raise RuntimeError("No converted pipeline")
        except Exception as exc:
            status("Спільний режим SDXL недоступний; безпечне завантаження: "+str(exc)[:240])
            return False
        self.pipe=converted
        self._key=(mode,False,False,policy,cfg)
        self._text_cache=self._identity_cache=None
        status("SDXL: перевикористано ваги "+source+" → "+mode)
        return True

    def _pipeline(self, mode, controlled, ip, policy, status):
        key = (mode, controlled, ip, policy, self.config)
        if key != self._key:
            self._clear()
            status(f"Завантаження {self.config.family.upper()}: {policy}, {mode}")
            self.pipe = self._factory(mode, controlled, ip, policy)
            self._key = key
            if policy!="cpu":
                cuda=self.torch().cuda
                self._resident_cuda_index=int(cuda.current_device()) if hasattr(cuda,"current_device") else 0
        return self.pipe

    def reconfigure_scales(self, config):
        """Reuse only scale-compatible weights, offload policy and scheduler.
        Never silently reuse an adapter after an unsuccessful scale update.
        """
        with self.lock:
            old = self.config
            if replace(old, ip_scale=config.ip_scale, control_scale=config.control_scale) != config:
                return False
            if self._key is not None:
                mode, controlled, ip, policy, cached_cfg = self._key
                if cached_cfg != old:
                    self._clear()
                elif ip and old.ip_scale != config.ip_scale:
                    try:
                        self.pipe.set_ip_adapter_scale(config.ip_scale)
                    except Exception:
                        self._clear()
                if self._key is not None:
                    self._key = (mode, controlled, ip, policy, config)
            self.config = config
            return True

    def _cached_identity(self, pipe, kwargs, policy, mode):
        """One in-memory reference embedding; never persists tensors or caches offloaded pipelines."""
        if (not self.config.cache_identity_embeddings or self.config.family != "sdxl" or mode != "text"
                or policy not in ("cpu", "cuda") or "ip_adapter_image" not in kwargs
                or not callable(getattr(pipe, "prepare_ip_adapter_image_embeds", None))):
            return None, None
        im = kwargs["ip_adapter_image"]
        cfg = kwargs["guidance_scale"] > 1 and getattr(getattr(getattr(pipe, "unet", None), "config", None), "time_cond_proj_dim", None) is None
        key = (policy, cfg, im.size, hashlib.sha256(im.tobytes()).hexdigest())
        start = perf_counter()
        reused = self._identity_cache is not None and self._identity_cache[0] == key
        if reused:
            embeds = self._identity_cache[1]
        else:
            with self.torch().inference_mode():
                embeds = pipe.prepare_ip_adapter_image_embeds(
                    ip_adapter_image=im, ip_adapter_image_embeds=None, device=policy,
                    num_images_per_prompt=1, do_classifier_free_guidance=cfg)
            self._identity_cache = (key, embeds)
        del kwargs["ip_adapter_image"]
        kwargs["ip_adapter_image_embeds"] = embeds
        return reused, round(perf_counter()-start, 3)

    def _cached_text(self, pipe, kwargs, policy, mode):
        """Cache one complete SDXL conditioning tuple on a resident pipeline.

        The cache key includes the *actual* bounded dual prompts and CFG mode.
        No tensors are persisted or shared across pipelines/offloaded models.
        """
        if (not self.config.cache_text_embeddings or self.config.family != "sdxl" or mode != "text"
                or policy not in ("cpu", "cuda") or not callable(getattr(pipe, "encode_prompt", None))
                or getattr(pipe, "tokenizer_2", None) is None):
            return None, None
        names = ("prompt", "prompt_2", "negative_prompt", "negative_prompt_2")
        texts = {k: kwargs.get(k) for k in names}
        cfg = kwargs["guidance_scale"] > 1 and getattr(getattr(getattr(pipe, "unet", None), "config", None), "time_cond_proj_dim", None) is None
        key = (policy, cfg, tuple(texts.values()))
        start = perf_counter()
        reused = self._text_cache is not None and self._text_cache[0] == key
        if reused:
            embeds = self._text_cache[1]
        else:
            with self.torch().inference_mode():
                embeds = pipe.encode_prompt(**texts, device=policy, num_images_per_prompt=1,
                                            do_classifier_free_guidance=cfg)
            if not isinstance(embeds, (tuple, list)) or len(embeds) != 4:
                raise RuntimeError("Unexpected SDXL text encoder result")
            self._text_cache = (key, embeds)
        for name in names:
            kwargs.pop(name, None)
        kwargs.update(zip(("prompt_embeds", "negative_prompt_embeds", "pooled_prompt_embeds",
                           "negative_pooled_prompt_embeds"), embeds))
        return reused, round(perf_counter()-start, 3)

    def _initial_policy(self, diag, heavy=False, explicit_size=None):
        """Conservative cold-load headroom; preserve explicit pixel dimensions."""

        if diag["device"] == "cpu":
            return "cpu"
        threshold = (12 if self.config.family == "sdxl" else 6) + (4 if heavy else 0)
        if self.config.family=="sdxl" and explicit_size:
            pixels=explicit_size[0]*explicit_size[1]
            threshold+=4 if pixels>=1_500_000 else 2 if pixels>=900_000 else 0
        # Offload installs hooks only on a newly loaded CPU pipeline.
        return "cuda" if diag["free_gib"] >= threshold else "offload"

    def close(self):
        with self.lock:
            self._clear()

    def release(self):
        self.close()

    def get_pipeline(self, status, edit=False):
        """Compatibility for earlier callers; render() provides recovery."""
        with self.lock:
            diag = self.diagnostics()
            mode="edit" if edit else "text"
            if self._key is not None and self._key[3]!="cpu" and (
                    diag["device"]!="cuda" or self._resident_cuda_index!=diag.get("device_index")):
                self._clear()
                diag=self.diagnostics()
            if diag["device"]=="cpu" and not self.config.cpu_fallback:
                raise RuntimeError(diag["error"] or "CUDA GPU unavailable; CPU fallback disabled")
            if self._key is not None and self._key[:3]==(mode,False,False) and self._key[4]==self.config:
                # Compatibility callers must obey the same warm CPU policy
                # as render(): avoid reloading on insufficient CUDA capacity
                # or repeatedly trying an already failed GPU fallback.
                warm_cpu=self._key[3]=="cpu"
                promote=(warm_cpu and diag["device"]=="cuda" and not self._cpu_fallback_failed_gpu
                         and self._initial_policy(diag)=="cuda")
                if not promote and (warm_cpu or diag["device"]=="cuda"):
                    return self.pipe
            if self._key is not None:
                self._clear()
                diag=self.diagnostics()
            return self._pipeline(mode,False,False,self._initial_policy(diag),status)

    def render(self, prompt, status=lambda s: None, *, reference=None, mask=None,
               control=None, identity=None, strength=.35, seed=None, sprite=True,
               preserve_alpha=True, size=None, steps=None, guidance_scale=None, single_character=False,
               negative_detail="", framing_retry=False, view=None, pose=None, draft=False, stop=lambda:False, profile_id=None, design_profile=None, design_variant=None, guard_trial=None):
        if stop(): raise GenerationCancelled("Генерацію зупинено.")
        requested_size = tuple(size) if size is not None else None
        if requested_size is not None and (len(requested_size) != 2 or any(
                type(n) is not int or not 64 <= n <= 1536 or n % 64 for n in requested_size)):
            raise ValueError("Size must be two multiples of 64 between 64 and 1536")
        if steps is not None and (type(steps) is not int or not 1 <= steps <= 100):
            raise ValueError("Steps must be an integer between 1 and 100")
        if type(single_character) is not bool or type(framing_retry) is not bool:
            raise ValueError("single_character and framing_retry must be boolean")
        validate_direction(view, pose)
        if profile_id is not None:
            from character_profiles import profile_prompt
            if not sprite or not single_character or reference is not None or control is not None or mask is not None or self.config.lora or prompt!=profile_prompt(profile_id,view,pose):
                raise ValueError("Profile generation requires approved prompt and no unrelated edits, control or LoRA.")
        if design_profile is not None or design_variant is not None:
            from original_design_lab import design_prompt,TRIALS
            if (self.config.family!="sdxl" or sprite or single_character or draft or profile_id is not None
                or any(x is not None for x in (reference,mask,control,identity,view,pose))
                or self.config.lora or design_variant not in (*TRIALS.values(),"cel","native_anime") or prompt!=design_prompt(design_profile,design_variant)):
                raise ValueError("Experimental original design requires standalone SDXL text-only generation")
        if guard_trial is not None:
            from guard_view_lab import validate_request
            if sprite or single_character or draft or any(x is not None for x in (control,mask,view,pose,profile_id,design_profile,design_variant)):
                raise ValueError("Guard lab requires standalone controlled text/img2img")
            validate_request(self.config,guard_trial,prompt,reference,identity,requested_size,steps,seed,strength,guidance_scale)
        if type(draft) is not bool:
            raise ValueError("draft must be boolean")
        if draft:
            from composition_draft import DRAFT_VIEWS, DRAFT_POSES
            if (self.config.family!="sdxl" or not sprite or not single_character or view not in DRAFT_VIEWS
                    or pose not in DRAFT_POSES or reference is not None or mask is not None or control is not None
                    or (requested_size is not None and requested_size[0]>requested_size[1])):
                raise ValueError("Draft requires SDXL single-character front/threequarter portrait with an explicit pose and no edit/control input")
        if (view is not None or pose is not None) and (not sprite or not single_character):
            raise ValueError("Structured view and pose require a single-character sprite")
        if framing_retry and (not single_character or reference is not None or control is not None or mask is not None):
            raise ValueError("Framing retry is for unconstrained single-character generation only")
        if not isinstance(negative_detail, str) or len(negative_detail) > 500:
            raise ValueError("negative_detail must be a string of up to 500 characters")
        if guidance_scale is not None and (type(guidance_scale) not in (int,float) or not 1 <= guidance_scale <= 15):
            raise ValueError("Guidance scale must be between 1 and 15")
        if not prompt.strip():
            raise ValueError("Prompt is empty")
        if not .1 <= strength <= 1:
            raise ValueError("Strength must be between .1 and 1")
        if mask is not None and reference is None:
            raise ValueError("Mask requires a reference image")
        src = open_image(reference) if reference is not None else None
        masking = open_image(mask, "L") if mask is not None else None
        guide = open_image(control) if control is not None else None
        ident = open_image(identity) if identity is not None else None
        if masking is not None and (masking.size != src.size or not masking.getbbox()):
            raise ValueError("Mask must be non-empty and match the reference dimensions")
        if guide is not None and src is not None and guide.size != src.size:
            raise ValueError("Control map must align with the reference")
        mode = "mask" if masking is not None else "edit" if src is not None or draft else "text"
        orientation = ("portrait" if src.height > src.width else "landscape" if src.width > src.height else "") if src is not None else ""
        if draft:
            orientation="portrait"
        if src is None and guide is not None:
            orientation = "portrait" if guide.height > guide.width else "landscape" if guide.width > guide.height else ""
        seed = randbits(63) if seed is None else int(seed)
        if not 0 <= seed < 2**63:
            raise ValueError("Seed out of range")
        with self.lock:
            self.last_run = None
            process_before=process_memory()
            # Free incompatible resident weights BEFORE sizing or choosing an offload
            # policy. Measuring while an old pipeline owns most VRAM systematically
            # underestimates the capacity of the next mode/adapter combination.
            mode_key=(mode, guide is not None, ident is not None)
            mode_reused=False
            diag = self.diagnostics()
            if diag["error"]:
                status("GPU: " + diag["error"])
            resident_gpu=self._key is not None and self._key[3]!="cpu"
            device_lost = bool(resident_gpu and diag["device"]=="cpu")
            device_changed = bool(resident_gpu and diag["device"]=="cuda" and
                                  self._resident_cuda_index!=diag.get("device_index"))
            if device_lost or device_changed:
                self._clear()
                status("GPU змінився: звільнено попередній конвеєр." if device_changed else
                       "GPU недоступний: звільнено попередній GPU-конвеєр.")
                diag=self.diagnostics()
            # A CPU pipeline loaded while CUDA was absent must not pin later
            # renders to CPU after sufficient CUDA capacity becomes available.
            # Keep a warm CPU fallback under low free VRAM to avoid thrashing.
            cpu_promoted = bool(self._key is not None and self._key[3]=="cpu" and
                                diag["device"]=="cuda" and not self._cpu_fallback_failed_gpu and
                                self._initial_policy(diag,guide is not None or ident is not None,requested_size)=="cuda")
            if cpu_promoted:
                self._clear()
                diag=self.diagnostics()
                status("GPU: відновлено достатню VRAM; перехід із CPU на CUDA.")
            # Do not convert or reuse resident weights from another GPU.
            if self._key is not None and (self._key[:3]!=mode_key or self._key[4]!=self.config):
                mode_reused=self._switch_resident_mode(*mode_key,status)
                if not mode_reused:
                    self._clear()
                    diag=self.diagnostics()
            if diag["device"]=="cpu" and not self.config.cpu_fallback:
                raise RuntimeError(diag["error"] or "CUDA GPU unavailable; CPU fallback disabled")
            cache_trimmed=False
            conditioning_evicted=False
            if self._key is not None and self._key[3]=="cuda":
                if diag["device"]=="cuda" and diag["free_gib"]<1.5 and (self._text_cache is not None or self._identity_cache is not None):
                    # Optional GPU embeddings may hold allocator blocks. Evict
                    # before considering a costly full pipeline replacement.
                    self._text_cache=self._identity_cache=None
                    gc.collect()
                    conditioning_evicted=True
                    diag=self.diagnostics()
                diag,cache_trimmed=self._trim_idle_cuda_cache(diag)
            if diag["device"]=="cpu" and not self.config.cpu_fallback:
                raise RuntimeError(diag["error"] or "CUDA GPU unavailable; CPU fallback disabled")
            # A resident CUDA pipeline with less than 512 MiB free after
            # reclaiming idle blocks is at high risk of a warm OOM. Release it
            # before inference, then move to managed offload (not smaller
            # explicit images). Unknown telemetry retains the old behavior.
            proactive_offload=False
            large_explicit=self.config.family=="sdxl" and requested_size is not None and requested_size[0]*requested_size[1]>=900_000
            heavy_conditioning=self.config.family=="sdxl" and (guide is not None or ident is not None)
            pressure_floor=2.0 if large_explicit and heavy_conditioning else 1.5 if large_explicit or heavy_conditioning else .5
            if self._key is not None and self._key[3]=="cuda" and diag["device"]=="cuda" and diag["free_gib"]<pressure_floor:
                try:
                    cuda=self.torch().cuda
                    idle=(cuda.memory_reserved()-cuda.memory_allocated())/2**30
                    proactive_offload=isfinite(idle) and 0<=idle<.5
                except (AttributeError,RuntimeError,TypeError,ValueError):
                    pass
                if proactive_offload:
                    self._clear()
                    diag=self.diagnostics()
                    status("VRAM: критичний тиск; перехід на кероване вивантаження моделі.")
            first = self._initial_policy(diag, guide is not None or ident is not None, requested_size)
            if proactive_offload and first=="cuda":first="offload"
            if first=="cpu" and not self.config.cpu_fallback:
                raise RuntimeError(diag["error"] or "CUDA GPU unavailable; CPU fallback disabled")
            # Cold sizing uses available rather than total VRAM. Reusing a resident
            # pipeline keeps its last safe auto-size, including OOM recovery.
            budget=diag["free_gib"]
            recovery_level=0
            if self._key is not None:
                cached_mode, cached_control, cached_ip, cached_policy, cached_cfg = self._key
                if (cached_mode, cached_control, cached_ip, cached_cfg) == (mode, guide is not None, ident is not None, self.config) and not self._cuda_disabled:
                    first = cached_policy
                    if self._auto_profile is not None:
                        prev_budget,recovery_level=self._auto_profile
                        budget=self._warm_cuda_budget(diag,prev_budget) if first=="cuda" else min(budget,prev_budget)
            policies = {"cuda": ["cuda", "offload", "sequential"],
                        "offload": ["offload", "sequential"],
                        "sequential": ["sequential"], "cpu": ["cpu"]}[first]
            if first != "cpu" and self.config.cpu_fallback:
                policies.append("cpu")
            last_error = None
            for i, policy in enumerate(policies):
                if self._cuda_disabled and policy != "cpu":
                    continue
                level=max(recovery_level+i,1 if policy=="cpu" else 0)
                settings = generation_settings(budget, orientation or (prompt + (" sprite" if sprite else "")),
                                               self.config.family, constrained=(level>0))
                if level>=2 and policy!="cpu" and self.config.family=="sdxl":
                    w,h=settings["width"],settings["height"]
                    settings["width"],settings["height"] = (384,576) if h>w else (576,384) if w>h else (384,384)
                if requested_size is not None:
                    # An explicit benchmark size is never silently changed. Retry offloading
                    # or report failure; auto-size requests can still shrink on OOM.
                    settings["width"], settings["height"] = requested_size
                if steps is not None:
                    settings["num_inference_steps"] = steps
                if guidance_scale is not None:
                    settings["guidance_scale"] = guidance_scale
                if (src is not None or draft) and int(settings["num_inference_steps"] * strength) < 1:
                    raise ValueError("At least one denoising step required; increase steps or strength")
                size = (settings["width"], settings["height"])
                box = fit_box(src.size, size) if src is not None else None
                positive, negative = art_prompt(prompt, sprite)
                kwargs = dict(prompt=positive, negative_prompt=negative,
                              **settings, generator=self.torch().Generator(device="cpu").manual_seed(seed))
                if src is not None:
                    kwargs.update(image=fit(flatten(src), size, box), strength=strength)
                    if mode == "edit" and guide is None:
                        # Plain img2img infers dimensions from its input image.
                        kwargs.pop("width"); kwargs.pop("height")
                draft_hash=None;draft_revision=None
                if draft:
                    from composition_draft import make_draft,DRAFT_REVISION
                    draft_revision=DRAFT_REVISION
                    sketch=make_draft(size,view,pose,wide_margin=framing_retry,profile_id=profile_id)
                    draft_hash=hashlib.sha256(sketch.tobytes()).hexdigest()
                    kwargs.update(image=sketch,strength=strength)
                    kwargs.pop("width");kwargs.pop("height")
                if masking is not None:
                    kwargs["mask_image"] = fit(masking, size, box, True)
                if guide is not None:
                    control_box = box or fit_box(guide.size, size)
                    kwargs["control_image" if src is not None else "image"] = fit(flatten(guide), size, control_box, background="black")
                    kwargs["controlnet_conditioning_scale"] = self.config.control_scale
                if ident is not None:
                    kwargs["ip_adapter_image"] = identity_canvas(ident)
                trace=[]
                inference_start=None
                def progress(pipe, step, timestep, values):
                    if stop(): raise GenerationCancelled("Генерацію зупинено.")
                    peak=latent_health(values.get("latents"))
                    trace.append({"step":step+1,"elapsed_seconds":round(perf_counter()-inference_start,3),
                                  "latent_abs_max":peak})
                    status(f"Генерація: крок {step+1}/{settings['num_inference_steps']}")
                    return values
                kwargs["callback_on_step_end"] = progress
                pipe=None
                try:
                    memory_before=self._vram_measure(policy,reset=True)
                    load_start=perf_counter()
                    cache_hit = self._key == (mode, guide is not None, ident is not None, policy, self.config)
                    pipe = self._pipeline(mode, guide is not None, ident is not None, policy, status)
                    load_seconds=perf_counter()-load_start
                    memory_loaded=self._vram_measure(policy,reset=True)
                    kwargs.update(bounded_prompts(pipe,prompt,sprite,single_character,negative_detail,framing_retry,view=view,pose=pose,draft=draft,profile_id=profile_id))
                    if design_profile is not None:
                        from original_design_lab import design_conditioning
                        kwargs.update(design_conditioning(pipe,design_profile,design_variant))
                    if guard_trial is not None:
                        from guard_view_lab import conditioning
                        kwargs.update(conditioning(pipe,guard_trial))
                    # Keep the actual conditioning strings for reproducible audit, even when
                    # the pipeline is called with embeddings instead of text.
                    conditioning = {k: kwargs[k] for k in ("prompt","prompt_2","negative_prompt","negative_prompt_2","guidance_scale") if k in kwargs}
                    inference_start=perf_counter()
                    identity_reused, identity_seconds = self._cached_identity(pipe, kwargs, policy, mode)
                    text_reused, text_seconds = self._cached_text(pipe, kwargs, policy, mode)
                    out = pipe(**kwargs).images[0]
                    inference_seconds=perf_counter()-inference_start
                    memory_after=self._vram_measure(policy)
                except Exception as exc:
                    kind = cuda_failure(exc)
                    if policy == "cpu" or kind is None:
                        pipe=None
                        for key in ("prompt_embeds","negative_prompt_embeds","pooled_prompt_embeds","negative_pooled_prompt_embeds","ip_adapter_image_embeds"):
                            kwargs.pop(key,None)
                        self._clear()
                        raise
                    last_error = str(exc)
                    pipe = None
                    # The exception traceback and cached embeddings can keep failed CUDA
                    # allocations alive while trying the next policy.
                    exc.__traceback__=None
                    for key in ("prompt_embeds","negative_prompt_embeds","pooled_prompt_embeds","negative_pooled_prompt_embeds","ip_adapter_image_embeds"):
                        kwargs.pop(key,None)
                    if kind == "cuda":
                        self._cuda_disabled = True
                    status(f"GPU {kind}: {last_error}; спроба відновлення")
                    self._clear()
                    continue
                if stop():
                    pipe=None
                    for key in ("prompt_embeds","negative_prompt_embeds","pooled_prompt_embeds","negative_pooled_prompt_embeds","ip_adapter_image_embeds"):
                        kwargs.pop(key,None)
                    self._clear()
                    raise GenerationCancelled("Генерацію зупинено.")
                if policy=="cpu" and last_error:self._cpu_fallback_failed_gpu=True
                if requested_size is None:self._auto_profile=(budget,level)
                self.last_run = dict(seed=seed, family=self.config.family, device=policy, size=size,
                                     attempts=i+1, mode=mode, recovery=last_error, steps=settings["num_inference_steps"],
                                     process_ram={"before":process_before,"after":process_memory()},
                                     vram={"before":memory_before,"after_load":memory_loaded,"after":memory_after,"auto_budget_gib":round(budget,2),
                                           "auto_recovery_level":level,"explicit_size":requested_size is not None,
                                           "idle_cache_trimmed":cache_trimmed,"conditioning_cache_evicted":conditioning_evicted,"proactive_offload":proactive_offload,"explicit_large_frame":large_explicit,"warm_pressure_floor_gib":pressure_floor,"device_lost_released":device_lost,"device_changed_released":device_changed,
                                           "device_index":diag.get("device_index") if policy!="cpu" else None,"cpu_promoted":cpu_promoted},
                                     model=self.config.model or MODELS[self.config.family],
                                     style_profile=STYLE_ID if sprite else None,
                                     art_revision=ART_REVISION if single_character and sprite else None,
                                     requested_view=view, requested_pose=pose,
                                     character_profile=profile_id,
                                     character_style_lock=(__import__("character_profiles").STYLE_LOCK if profile_id else None),
                                     character_profile_sha256=(__import__("character_profiles").profile_sha256(profile_id) if profile_id else None),
                                     profile_conditioning_revision=(__import__("character_profiles").PROFILE_CONDITIONING_REVISION if profile_id else None),
                                     design_profile=design_profile, design_variant=design_variant,
                                     design_revision=(__import__("native_design_lab").REVISION if design_variant=="native_anime" else __import__("cel_design_lab").REVISION if design_variant=="cel" else __import__("original_design_lab").REVISION if design_profile else None),
                                     guard_trial=guard_trial,
                                     guard_revision=(__import__("guard_view_lab").REVISION if guard_trial else None),
                                     reference_pixel_sha256=hashlib.sha256(src.tobytes()).hexdigest() if src is not None else None,
                                     identity_pixel_sha256=hashlib.sha256(ident.tobytes()).hexdigest() if ident is not None else None,
                                     composition_draft=draft, draft_pixel_sha256=draft_hash, draft_revision=draft_revision,
                                     draft_wide_margin=bool(draft and framing_retry),
                                     img2img_strength=strength if mode in ("edit","mask") else None,
                                     control_model=(self.config.control_model or CONTROL_MODELS[self.config.family]) if guide is not None else None,
                                     control_image_sha256=hashlib.sha256(guide.tobytes()).hexdigest() if guide is not None else None,
                                     scheduler=self.config.scheduler,
                                     adapter_scales={"control": self.config.control_scale if guide is not None else None,
                                                     "identity": self.config.ip_scale if ident is not None else None,
                                                     "lora": self.config.lora_scale if self.config.lora else None},
                                     single_character=single_character, framing_retry=framing_retry,
                                     ip_variant=self.config.ip_variant if ident is not None else None,
                                     timing={"pipeline_reused":cache_hit, "mode_weights_reused":bool(mode_reused and cache_hit and i==0), "load_seconds":round(load_seconds,3),
                                             "identity_embeddings_reused":identity_reused, "identity_embedding_seconds":identity_seconds,
                                             "text_embeddings_reused":text_reused, "text_embedding_seconds":text_seconds,
                                             "inference_seconds":round(inference_seconds,3),
                                             "post_last_callback_seconds":round(max(0,inference_seconds-trace[-1]["elapsed_seconds"]),3) if trace else None},
                                     denoising_trace=trace,
                                     scheduler_class=type(getattr(pipe,"scheduler",None)).__name__,
                                     dtype=self.config.cpu_dtype if policy == "cpu" else "float16",
                                     conditioning=conditioning)
                if out.size != size:
                    self.last_run=None
                    pipe=None
                    self._clear()
                    raise RuntimeError(f"Unexpected pipeline output size: {out.size}, expected {size}")
                if src is None:
                    return out
                result = out.convert("RGBA").crop(box).resize(src.size, Image.Resampling.LANCZOS)
                if preserve_alpha:
                    result.putalpha(src.getchannel("A"))
                if masking is not None:
                    result = Image.composite(result, src, masking)
                return result
            raise RuntimeError(f"GPU generation failed: {last_error}. Restart KLYVRA or enable CPU fallback.")

    def generate(self, prompt, status=lambda s: None, **options):
        image = self.render(prompt, status, **options)
        root = self.output or Path(os.environ.get("KLYVRA_GRAPHICS_OUTPUT", str(Path.home()/"Documents"/"KLYVRA"/"LOCAL")))
        root.mkdir(parents=True, exist_ok=True)
        path = root / (uuid4().hex + ".png")
        with path.open("xb") as f:
            image.save(f, format="PNG")
        return path



    def matte_candidate(self, image):
        """Try a cheap connected matte first; retry opaque bad mattes with ISNet.
        Preserve existing alpha and keep diagnostic evidence when segmentation fails.
        """
        from sprite_matte import matte_plain_background, looks_like_filled_panel
        from studio_sprite_qc import inspect_sprite
        from sprite_composition import raw_edge_evidence
        raw_edges=raw_edge_evidence(image)
        def inspect(im):
            report=inspect_sprite(im)
            if (self.last_run or {}).get("composition_draft"):
                from studio_sprite_qc import apply_draft_detail_gate
                apply_draft_detail_gate(im,report)
            if looks_like_filled_panel(im.getchannel("A")):
                report["issues"].append("possible_framed_scene")
                report["passed"]=False
            report["raw_edge_evidence"]=raw_edges
            if raw_edges and "raw_frame_contact" not in report["issues"]:
                report["issues"].append("raw_frame_contact")
                report["passed"]=False
            return report
        source=image.convert("RGBA")
        if source.getchannel("A").getextrema()!=(255,255):
            return source,"existing_alpha",inspect(source),[]
        errors=[]
        best=source;method="unprocessed_opaque";report=inspect(source)
        try:
            best,matte_info=matte_plain_background(source)
            method="border_connected_color";report=inspect(best)
            generation=self.last_run or {}
            stability_audit=None
            if generation.get("character_profile"):
                from sprite_matte import profile_matte_stability
                audit=profile_matte_stability(source,best)
                report["profile_matte_stability"]=stability_audit=audit
                if audit["possible_upper_matte_loss"]:
                    report["issues"].append("possible_upper_matte_loss");report["passed"]=False
                    errors.append("Потенційна втрата світлих деталей маски. Потрібна повторна генерація або ручна маска.")
                    return best,method,report,errors
            # Only an original unreferenced draft, no identity-conditioned
            # art or existing alpha. Keep the pre-cleanup raw frame intact.
            if (generation.get("composition_draft") and
                all((generation.get("adapter_scales") or {}).get(k) is None for k in ("identity","control","lora")) and
                set(report["issues"])=={"possible_ground_shadow"}):
                from ground_shadow_repair import repair_ground_shadow
                cleaned,_,_,audit=repair_ground_shadow(best,matte_info["background_rgb"],
                    pose=generation.get("requested_pose"),raw_edges=raw_edges)
                if audit["applied"]:
                    best=cleaned;method="border_connected_color+flat_ground_shadow"
                    report=inspect(best)
                report["ground_shadow_repair"]=audit
            if (report["passed"] and generation.get("composition_draft") and
                all((generation.get("adapter_scales") or {}).get(k) is None for k in ("identity","control","lora"))):
                from enclosed_gap_repair import repair_enclosed_gaps
                cleaned,gap_qc,_,audit=repair_enclosed_gaps(best,matte_info["background_rgb"],
                    pose=generation.get("requested_pose"),raw_edges=raw_edges,profile_id=generation.get("character_profile"))
                if audit["applied"]:
                    shadow_audit=report.get("ground_shadow_repair")
                    best=cleaned;method+="+enclosed_pockets"
                    report=inspect(best)
                    if shadow_audit is not None:report["ground_shadow_repair"]=shadow_audit
                report["enclosed_gap_repair"]=audit
                if "possible_enclosed_background" in gap_qc["issues"]:
                    report["issues"].append("possible_enclosed_background")
                    report["passed"]=False
                    return best,method,report,errors
            if generation.get("character_profile"):
                from sprite_matte import profile_edge_fringe
                report["profile_edge_fringe"]=profile_edge_fringe(best,matte_info["background_rgb"])
                if stability_audit is not None:
                    report["profile_matte_stability"]=stability_audit
            if generation.get("composition_draft") and report["passed"]:
                from studio_sprite_qc import apply_floor_residue_gate
                apply_floor_residue_gate(best,report,pose=generation.get("requested_pose"))
                if "possible_pale_floor_residue" in report["issues"]:
                    errors.append("Pale floor residue requires regeneration; never erase potentially valid footwear.")
                    return best,method,report,errors
            if report["passed"]:return best,method,report,errors
            if "draft_low_head_detail" in report["issues"]:
                return best,method,report,errors
            if report.get("frame_contact") or raw_edges:
                errors.append("Foreground reaches original canvas boundary; regenerate, not rescale or erase the edge.")
                return best,method,report,errors
        except ValueError as exc:
            errors.append("border_connected_color: "+str(exc))
        if raw_edges:
            errors.append("Raw frame has edge-contrast evidence; segmentation cannot establish a complete figure. Regenerate.")
            return best,method,report,errors
        try:
            from rembg import remove,new_session
            if self._matte_session is None:
                self._matte_session=new_session("isnet-general-use",providers=["CPUExecutionProvider"])
            segmented=remove(source.convert("RGB"),session=self._matte_session).convert("RGBA")
            if segmented.size!=source.size:raise ValueError("Matte dimensions changed")
            candidate=inspect(segmented)
            # Prefer passing masks, then the one with fewer technical defects.
            if candidate["passed"] or len(candidate["issues"])<len(report["issues"]):
                best,method,report=segmented,"isnet-general-use",candidate
        except Exception as exc:
            errors.append("isnet-general-use: "+str(exc))
        return best,method,report,errors

    def generate_checked(self, prompt, status=lambda s:None, *, reference=None,
                         control=None, identity=None, strength=.35, seed=None,
                         stop=lambda:False, candidates=2, view=None, pose=None, guided=False, draft=False, profile_id=None, profile_quality="balanced", art_size=None, art_steps=None, preserve_reference_alpha=True):
        """User-facing single-sprite flow; raw output + technical candidate audit.
        The established render API remains available for benchmark and masked-edit tools.
        """
        import json
        validate_direction(view, pose)
        if profile_id is not None:
            from character_profiles import profile_prompt
            if guided or reference is not None or control is not None or self.config.lora or prompt!=profile_prompt(profile_id,view,pose):
                raise ValueError("Profile generation requires the canonical description.")
        if type(preserve_reference_alpha) is not bool:raise ValueError("Invalid alpha preservation mode")
        if type(guided) is not bool or type(draft) is not bool:
            raise ValueError("guided and draft must be boolean")
        from character_art import profile_steps
        profile_steps(profile_quality)
        if profile_quality!="balanced" and (profile_id is None or self.config.family!="sdxl"):
            raise ValueError("Деталізація призначена для фіксованих SDXL-профілів у костюмах.")
        if art_size is not None:
            if len(art_size)!=2 or any(type(n) is not int or not 64<=n<=1536 or n%64 for n in art_size):
                raise ValueError("Invalid native art size")
        if art_steps is not None and (type(art_steps) is not int or not 1<=art_steps<=100):
            raise ValueError("Invalid art steps")
        if profile_id is not None and (art_steps is not None or art_size is not None):
            raise ValueError("Fixed profile size/steps follow its approved profile settings.")
        from composition_draft import DRAFT_VIEWS, DRAFT_POSES, DRAFT_STRENGTH, DRAFT_RETRY_STRENGTH, profile_draft_strength
        if draft and (guided or self.config.family!="sdxl" or view not in DRAFT_VIEWS or pose not in DRAFT_POSES or reference is not None or control is not None):
            raise ValueError("Draft requires SDXL front/threequarter with an explicit pose and no edit/control input")
        if type(candidates) is not int or not 1<=candidates<=3:
            raise ValueError("Candidate count must be 1..3")
        if not isinstance(prompt,str) or not 0<len(prompt.strip())<=2000:
            raise ValueError("Invalid prompt")
        if seed is not None and (type(seed) is not int or not 0<=seed<2**63):
            raise ValueError("Invalid seed")
        if stop(): raise GenerationCancelled("Генерацію зупинено.")
        if guided:
            # The current original rig is frontal only. Never send it through
            # a Canny model or advertise a side/back skeleton it cannot create.
            if self.config.family != "sdxl" or view != "front" or pose is None or reference is not None or control is not None:
                raise ValueError("OpenPose requires SDXL, front view, a pose, and no edit/control image")
            from pose_guides import draw_guide, POSE_MODEL
            with self.lock:
                old_config = self.config
                self._clear()
                self.config = replace(old_config, control_model=POSE_MODEL)
                try:
                    # Text-only identity conditioning may coexist with the rig.
                    return self.generate_checked(prompt,status,control=draw_guide(pose),identity=identity,
                            strength=strength,seed=seed,stop=stop,candidates=candidates,view=view,pose=pose,art_size=art_size,art_steps=art_steps)
                finally:
                    self._clear()
                    self.config = old_config
        root=self.output or Path(os.environ.get("KLYVRA_GRAPHICS_OUTPUT",str(Path.home()/"Documents"/"KLYVRA"/"LOCAL")))
        root.mkdir(parents=True,exist_ok=True)
        with self.lock:
            last=None
            feedback=""
            framing_retry=profile_id is not None
            draft_retry=draft
            prior_draft=False
            for idx in range(candidates):
                current_seed=randbits(63) if seed is None else (seed+idx)%2**63
                status(f"Кандидат {idx+1}/{candidates}; seed {current_seed}")
                image=self.render(prompt,status,reference=reference,control=control,identity=identity,
                                  strength=(profile_draft_strength(profile_id,prior_draft and framing_retry) if profile_id else DRAFT_RETRY_STRENGTH if prior_draft and framing_retry else DRAFT_STRENGTH) if draft_retry else strength,seed=current_seed,sprite=True,single_character=True,view=view,pose=pose,draft=draft_retry,
                                  preserve_alpha=reference is not None and preserve_reference_alpha,stop=stop,negative_detail=feedback,framing_retry=framing_retry,
                                  steps=art_steps if art_steps is not None else profile_steps(profile_quality,draft_retry) if self.config.family=="sdxl" else None,
                                  guidance_scale=6.5 if self.config.family=="sdxl" else None,
                                  **({"size":art_size} if art_size is not None else {}),
                                  **({"profile_id":profile_id} if profile_id is not None else {}))
                if stop(): raise GenerationCancelled("Генерацію зупинено.")
                path=root/(uuid4().hex+".png")
                raw=path.with_suffix(".raw.png")
                image.save(raw,format="PNG")
                status("Перевіряю фон та силует…")
                image,matte_method,qc,matte_errors=self.matte_candidate(image)
                if profile_id is not None:
                    from studio_sprite_qc import apply_profile_floor_gate
                    apply_profile_floor_gate(image,qc,profile_id=profile_id,pose=pose)
                if stop(): raise GenerationCancelled("Генерацію зупинено.")
                base_generation=self.last_run
                detail_audit=None
                if (art_steps is not None and art_steps>=38 and self.config.family=="sdxl"
                    and profile_id is None and not draft_retry and reference is None
                    and identity is None and control is None and qc["passed"]):
                    from art_options import refine_sprite_detail
                    status("Деталізація спрайта: другий прохід з контролем силуету…")
                    detail_source=open_image(raw,"RGB")
                    refined,detail_audit=refine_sprite_detail(self,prompt,detail_source,image,status,stop,current_seed,view=view,pose=pose)
                    if refined is not None:
                        # Preserve both actual denoising results for visual review.
                        detail_source.save(path.with_suffix(".first_pass.raw.png"))
                        image.save(path.with_suffix(".first_pass.png"))
                        detail_audit["initial_generation"]=base_generation
                        detail_audit["first_pass_file"]=path.with_suffix(".first_pass.png").name
                        polished,image,matte_method,qc,matte_errors=refined
                        polished.save(raw,format="PNG")
                        base_generation=detail_audit["generation"]
                    else:
                        status("Другий прохід не пройшов перевірку; залишаю перший спрайт.")
                repair_audit=None
                if profile_id is None and draft_retry and reference is None and control is None and identity is None:
                    from head_detail_repair import repairable,repair_head
                    if repairable(qc):
                        previous=image.copy();previous_qc=qc
                        try:
                            image,qc,mask,repair_audit=repair_head(self,image,qc,prompt,
                                seed=(current_seed+1000003)%2**63,status=status,stop=stop)
                            if repair_audit["applied"]:
                                previous.save(path.with_suffix(".before_repair.png"),format="PNG")
                                mask.save(path.with_suffix(".repair_mask.png"),format="PNG")
                                repair_audit["before_file"]=path.with_suffix(".before_repair.png").name
                                repair_audit["mask_file"]=path.with_suffix(".repair_mask.png").name
                        except GenerationCancelled:raise
                        except (ValueError,RuntimeError,OSError) as exc:
                            image,qc=previous,previous_qc
                            path.with_suffix(".before_repair.png").unlink(missing_ok=True)
                            path.with_suffix(".repair_mask.png").unlink(missing_ok=True)
                            repair_audit={"attempted":True,"applied":False,"error":str(exc)}
                image.save(path,format="PNG")
                report=dict(qc,seed=current_seed,matte_method=matte_method,generation=base_generation,
                            auto_head_repair=repair_audit,detail_refinement=detail_audit,
                            matte_errors=matte_errors,source_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
                            candidate_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),retry_negative_detail=feedback,framing_retry=framing_retry,
                            art_review=art_checklist(view,pose))
                if profile_id:
                    from character_profiles import STYLE_LOCK
                    report["profile_review"]={"id":profile_id,"style_lock":STYLE_LOCK,"quality_mode":profile_quality,"reference_conditioned":identity is not None,"required_wardrobe_match":None,"required_identity_match":None,
                         "required_proportion_match":None,"status":"pending_human_review","verified":False}
                    from profile_review import guide_advice
                    report["profile_review"]["guide_advice"]=guide_advice(image,profile_id,view,pose)
                    if identity is not None:
                        from profile_review import palette_advice
                        try:report["profile_review"]["palette_advice"]=palette_advice(identity,image)
                        except (ValueError,OSError) as exc:report["profile_review"]["palette_advice"]={"advisory_only":True,"error":str(exc)}
                path.with_suffix(".json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
                if qc["passed"]:
                    status("Технічні перевірки пройдено; потрібне ручне затвердження анатомії та стилю.")
                    return path
                last=path
                # A different seed alone cannot fix recurring framing/background failures.
                feedback=qc_retry_negative(qc["issues"])
                framing_retry=bool(reference is None and control is None and
                    set(qc["issues"]) & {"clipped_or_no_margin","visible_border","raw_frame_contact","possible_background_panels","possible_inset_or_extra_subject"})
                prior_draft=draft_retry
                if framing_retry and self.config.family=="sdxl" and view in DRAFT_VIEWS and pose in DRAFT_POSES:
                    draft_retry=True
                if idx+1<candidates and framing_retry:
                    status("Повторюю з оригінальним ескізом композиції." if draft_retry else "Повторюю з віддаленим повнофігурним кадром і запасом простору.")
                if idx+1<candidates and feedback:status("Коригую негативний опис для наступного кандидата.")
                status("Кандидат відхилено: "+", ".join(qc["issues"]))
            raise QualityRejected(f"Жоден кандидат не пройшов технічну перевірку. Останній: {last}",last)
