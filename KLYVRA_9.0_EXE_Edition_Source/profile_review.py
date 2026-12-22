"""Roster review and color-drift triage; neither is a semantic classifier."""
from collections import Counter
from pathlib import Path
from PIL import Image
from character_art import VIEWS, POSES
from character_profiles import profile_ids,profile_record,profile_sha256,profile_prompt,STYLE_LOCK,PROFILE_LABELS

def _palette_bands(value):
    from local_engine import open_image
    image=open_image(value)
    alpha=image.getchannel("A").point(lambda a:255 if a>=128 else 0)
    box=alpha.getbbox()
    if box is None or alpha.getextrema()==(255,255):raise ValueError("Isolated transparent sprite required")
    image=image.crop(box).resize((128,192),Image.Resampling.NEAREST)
    def palette(y0,y1):
        region=image.crop((0,y0,128,y1))
        counts=Counter(tuple(v//32 for v in pixel[:3]) for pixel in region.getdata() if pixel[3]>=128)
        total=sum(counts.values())
        return {k:n/total for k,n in counts.items()} if total else {}
    return {"whole":palette(0,192),"upper":palette(0,64),"middle":palette(64,128),"lower":palette(128,192)}

def palette_advice(reference,candidate):
    """Normalize each silhouette independently; different views are permitted.
    Coarse palette bands are spatial, not actual skin/hair/wardrobe masks."""
    a,b=_palette_bands(reference),_palette_bands(candidate)
    scores={k:round(sum(min(n,b[k].get(p,0)) for p,n in a[k].items()),4) for k in a}
    return {"method":"foreground_bbox_palette_bands_v1","intersection":scores,
            "possible_color_drift":scores["whole"]<.35 or scores["upper"]<.25,
            "advisory_only":True,"identity_verified":False,"style_verified":False,
            "note":"Pose/light/occlusion affect this heuristic; compare the actual image and reference."}

def profile_progress(library,profile_id):
    """Count only hash-bound, canonical, human-approved current candidates.
    The journal is not a proof that views are drawn accurately."""
    profile_record(profile_id)
    slots={(v,p):{"approved":[],"pending":[],"rejected":[],"invalid":0} for v in VIEWS for p in POSES}
    invalid=0
    for row in library.load()["candidates"]:
        cond=row.get("conditioning") or {}
        if cond.get("character_profile")!=profile_id:continue
        slot=slots.get((cond.get("view"),cond.get("pose")))
        if slot is None:
            invalid+=1;continue
        try:
            path,report=library._verified(row,require_pass=row.get("status") in ("approved","review"))
            gen=report.get("generation") or {}
            if (cond.get("profile_sha256")!=profile_sha256(profile_id) or cond.get("style_lock")!=STYLE_LOCK
                or gen.get("character_profile")!=profile_id or gen.get("character_profile_sha256")!=cond.get("profile_sha256")
                or gen.get("character_style_lock")!=STYLE_LOCK
                or gen.get("requested_view")!=cond["view"] or gen.get("requested_pose")!=cond["pose"]
                or row.get("prompt")!=profile_prompt(profile_id,cond["view"],cond["pose"])):
                raise ValueError("Canonical profile provenance mismatch")
            status=row.get("status")
            if status=="approved":
                if row.get("review",{}).get("human") is not True:raise ValueError("Human review missing")
                slot["approved"].append(row["id"])
            elif status=="review":slot["pending"].append(row["id"])
            elif status in ("rejected","technical_rejected"):slot["rejected"].append(row["id"])
            else:raise ValueError("Unknown status")
        except (ValueError,OSError,KeyError,TypeError):
            slot["invalid"]+=1;invalid+=1
    return {"id":profile_id,"style_lock":STYLE_LOCK,"target_slots":len(slots),
      "approved_slots":sum(bool(s["approved"]) for s in slots.values()),
      "pending_slots":sum(bool(s["pending"]) and not s["approved"] for s in slots.values()),
      "invalid_candidates":invalid,
      "slots":[dict(view=v,pose=p,**s) for (v,p),s in slots.items()]}

def progress_text(library,profile_id):
    r=profile_progress(library,profile_id)
    views={"front":"спереду","threequarter":"три-чверті","side":"збоку","back":"ззаду"}
    poses={"neutral":"стоячи","alert":"бойова","seated":"сидячи"}
    lines=[f"{PROFILE_LABELS[profile_id]} • {r['approved_slots']}/{r['target_slots']} ракурсів/поз затверджено."]
    for s in r["slots"]:
        label=f"{views[s['view']]} / {poses[s['pose']]}"
        if s["approved"]:label+=" — затверджено "+s["approved"][-1][:12]
        elif s["pending"]:label+=" — на перегляді "+s["pending"][-1][:12]
        elif s["rejected"]:label+=" — відхилено"
        else:label+=" — немає"
        lines.append(label)
    if r["invalid_candidates"]:lines.append(f"Не враховано несумісних/змінених записів: {r['invalid_candidates']}.")
    return "\n".join(lines)

def roster_progress_text(library):
    lines=["TENKO • художнє затвердження ракурсів та поз"]
    for key in profile_ids():
        r=profile_progress(library,key)
        lines.append(f"{PROFILE_LABELS[key]} ({key}) — {r['approved_slots']}/12; очікують {r['pending_slots']}")
    return "\n".join(lines)
