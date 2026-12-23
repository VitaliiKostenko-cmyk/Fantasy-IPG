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

def guide_advice(candidate, profile_id, view, pose):
    """Compare isolated geometry and broad material colors with the original
    guide, not with a copied artwork. Measurements are advisory, not joint,
    garment, anatomy or identity detections. Never approve or modify pixels.
    """
    import numpy as np
    from PIL import ImageColor
    from composition_draft import make_draft, PROFILE_PALETTES, DRAFT_VIEWS, DRAFT_POSES, DRAFT_REVISION
    profile_record(profile_id)
    result={"method":"original_guide_geometry_palette_v2","advisory_only":True,
            "anatomy_verified":False,"identity_verified":False,"style_verified":False}
    if view not in DRAFT_VIEWS or pose not in DRAFT_POSES:
        return dict(result,available=False,reason="no_matching_geometric_guide")
    im=candidate.convert("RGBA")
    def describe(image):
        mask=image.getchannel("A").point(lambda a:255 if a>=128 else 0)
        box=mask.getbbox()
        if not box:raise ValueError("Empty silhouette")
        x,y,X,Y=box
        if mask.getextrema()==(255,255):raise ValueError("Not an isolated silhouette")
        norm=np.asarray(image.crop(box).resize((128,192),Image.Resampling.NEAREST))
        m=norm[:,:,3]>=128
        width=[]
        for lo,hi in ((0,38),(38,77),(77,115),(115,154),(154,192)):
            widths=[]
            for row in m[lo:hi]:
                cols=np.flatnonzero(row)
                if len(cols):widths.append((int(cols[-1])-int(cols[0])+1)/128)
            width.append(round(float(np.median(widths)),4) if widths else 0.)
        return (X-x)/(Y-y),width,norm,m
    try:
        guide=make_draft((320,512),view,pose,wide_margin=True,profile_id=profile_id)
        rgb=np.asarray(guide)
        bg=np.asarray(ImageColor.getrgb(PROFILE_PALETTES[profile_id][-1]))
        alpha=(np.any(rgb!=bg,axis=2)*255).astype(np.uint8)
        guide=guide.convert("RGBA");guide.putalpha(Image.fromarray(alpha))
        gr,gw,gn,gm=describe(guide)
        cr,cw,cn,cm=describe(im)
    except ValueError as exc:
        return dict(result,available=False,reason=str(exc))
    # Broad silhouette metrics relative to same-pose costume guide, independent
    # of padding and scale. Bands are not anatomical landmarks.
    deltas=[round(abs(a-b),4) for a,b in zip(gw,cw)]
    ratio=cr/gr
    findings=[]
    if not .72<=ratio<=1.38 or sum(deltas)/5>.18:
        findings.append("possible_silhouette_drift")
    # v13 blond elf: upper arms absent in raw SDXL despite an isolated matte.
    # Detect unusually narrow consecutive upper torso/waist silhouette bands.
    # This cannot distinguish a different pose, arm occlusion or anatomy.
    if view=="front" and pose=="neutral" and gw[1]>=.55 and gw[2]>=.70 and cw[1]<gw[1]*.70 and cw[2]<gw[2]*.78:
        findings.append("possible_upper_limb_silhouette_loss")
    colors=np.asarray([ImageColor.getrgb(c) for c in PROFILE_PALETTES[profile_id][:-1]],dtype=np.int32)
    def support(arr,mask):
        values=arr[:,:,:3][mask].astype(np.int32)
        if not len(values):return 0.
        return round(float((np.min(np.sum((values[:,None,:]-colors[None,:,:])**2,axis=2),axis=1)<=55**2).mean()),4)
    supports={}
    for name,lo,hi in (("upper",0,64),("middle",64,128),("lower",128,192)):
        supports[name]=support(cn[lo:hi],cm[lo:hi])
    if min(supports.values())<.30:findings.append("possible_material_palette_drift")
    material_cues={}
    if pose=="neutral":
        # Interior horizontal detail, excluding silhouette/background edges.
        # Flat cel-shaded panels are legitimate; only an advisory measurement.
        mid=cn[60:112,35:93,:3].astype(np.int16)
        valid=cm[60:112,35:93]
        adjacent=valid[:,1:] & valid[:,:-1]
        change=np.max(np.abs(mid[:,1:]-mid[:,:-1]),axis=2)
        if int(adjacent.sum())>=300:
            fraction=float((change[adjacent]<=3).mean())
            material_cues["middle_low_contrast_fraction"]=round(fraction,4)
            if fraction>.94:findings.append("possible_flat_costume_shading")
    # Compare broad head and boot material bands to original guides. These
    # are color cues, not face/foot/keypoint recognition. If the guide has
    # little usable evidence or nonmatching placement, avoid a claim.
    if view=="front" and pose=="neutral":
        def support_fraction(arr, mask, shades, distance):
            values=arr[:,:,:3][mask].astype(np.int32)
            if not len(values):return None
            refs=np.asarray([ImageColor.getrgb(c) for c in shades],dtype=np.int32)
            return round(float((np.min(np.sum((values[:,None,:]-refs[None,:,:])**2,axis=2),axis=1)<=distance**2).mean()),4)
        palette=PROFILE_PALETTES[profile_id]
        if profile_id in ("catfolk","rabbitfolk"):
            # Long ears require a taller upper band. Keep the candidate and
            # guide normalized to their own bounding boxes.
            head_end=50 if profile_id=="rabbitfolk" else 42
            shades=palette[4:6]
            ref=support_fraction(gn[:head_end],gm[:head_end],shades,45)
            actual=support_fraction(cn[:head_end],cm[:head_end],shades,45)
            material_cues["guide_upper_skin_palette_support"]=ref
            material_cues["candidate_upper_skin_palette_support"]=actual
            if ref is not None and actual is not None and ref>=.11 and actual<min(.10,ref*.35):
                findings.append("possible_upper_human_complexion_drift")
        def bright_fraction(arr,mask):
            vals=arr[:,:,:3][mask].astype(np.int32)
            return round(float((vals.min(axis=1)>=150).mean()),4) if len(vals) else None
        # The last 8% of a full-body frontal standing figure normally shows
        # closed footwear. Exclude seated/angled shots and avoid a hard gate.
        ref=bright_fraction(gn[177:],gm[177:])
        actual=bright_fraction(cn[177:],cm[177:])
        material_cues["guide_bottom_bright_fraction"]=ref
        material_cues["candidate_bottom_bright_fraction"]=actual
        if ref is not None and actual is not None and ref<=.12 and actual>.30 and actual-ref>.25:
            findings.append("possible_closed_footwear_drift")
    if profile_id=="klyvra_dark_elf":
        # Lavender face/neck/ear design, never a skin or face detector. A
        # large bright warm-peach patch in the upper middle contradicts the
        # intended mauve material cue; hair and jewelry can affect this aid.
        roi=cn[10:46,35:93,:3].astype(np.int16)
        valid=cm[10:46,35:93]
        rr,gg,bb=roi[:,:,0],roi[:,:,1],roi[:,:,2]
        warm=(rr-bb>=26)&(gg-bb>=8)&(rr>=160)
        warm_fraction=round(float(warm[valid].mean()),4) if valid.any() else None
        material_cues["upper_center_warm_peach_fraction"]=warm_fraction
        if warm_fraction is not None and warm_fraction>.18:
            findings.append("possible_lavender_complexion_drift")
    return dict(result,available=True,guide_revision=DRAFT_REVISION,profile_id=profile_id,view=view,pose=pose,
                guide_aspect=round(gr,4),candidate_aspect=round(cr,4),aspect_ratio_relative=round(ratio,4),
                guide_band_widths=gw,candidate_band_widths=cw,band_width_absolute_deltas=deltas,
                broad_palette_support=supports,material_cues=material_cues,findings=findings,
                note="Five silhouette bands and three palette bands; check face, limbs, clothes and angles visually.")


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
