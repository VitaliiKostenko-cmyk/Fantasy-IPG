"""Local, conservative candidate masks for contextual edits.

The built-in selector is a color/geometry heuristic for a *single full-length
character with a short cape*. It is not neural semantic segmentation. Optional
local CLIPSeg accepts other named objects; its uncertain masks are refused.
No image is sent to a remote inference API.
"""
from pathlib import Path
import re
from PIL import Image, ImageFilter
import numpy as np

TARGETS={
    "cape":r"\b(?:плащ\w*|накидк\w*|cape|cloak)\b",
    "hair":r"\b(?:волосс\w*|hair)\b",
    "sleeve":r"\b(?:рукав\w*|sleeves?)\b",
    "uniform":r"\b(?:костюм\w*|uniform|outfit)\b",
}
COLORS=(
    (r"\b(?:forest green|лісов\w* зелен\w*)\b","#386746"),
    (r"\b(?:dark green|темно[- ]?зелен\w*)\b","#254b37"),
    (r"\b(?:green|зелен\w*)\b","#467b4e"),
    (r"\b(?:navy blue|dark blue|темно[- ]?син\w*)\b","#243b77"),
    (r"\b(?:blue|син\w*)\b","#4769a8"),
    (r"\b(?:red|червон\w*)\b","#a83e42"),
    (r"\b(?:purple|фіолетов\w*)\b","#79518e"),
    (r"\b(?:black|чорн\w*)\b","#25262a"),
    (r"\b(?:white|біл\w*)\b","#e8e5df"),
    (r"\b(?:yellow|жовт\w*|golden|золот\w*)\b","#d5a848"),
)

def local_target(prompt):
    # Only the instruction before 'preserve' / 'keep' describes the target.
    main=re.split(r",\s*(?:preserve|keep|збережи|залиш)\b",prompt,maxsplit=1,flags=re.I)[0]
    items=[key for key,pattern in TARGETS.items() if re.search(pattern,main,re.I)]
    return items[0] if len(items)==1 else None

def target_color(prompt):
    # The destination of an edit must be unambiguous: after to / на / у / в.
    main=re.split(r",\s*(?:preserve|keep|збережи|залиш)\b",prompt,maxsplit=1,flags=re.I)[0]
    match=re.search(r"(?:\b(?:to|на|у|в)\s+)([^,.;]+)",main,re.I)
    if not match:return None
    tail=match[1]
    hex_match=re.search(r"#[0-9a-f]{6}\b",tail,re.I)
    if hex_match:return hex_match[0].lower()
    for pattern,color in COLORS:
        if re.search(pattern,tail,re.I):return color
    return None

def _components(mask, size_floor):
    try:
        import cv2
        count,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
        areas=stats[:,cv2.CC_STAT_AREA]
    except ImportError:
        from scipy.ndimage import label
        labels,count=label(mask,structure=np.ones((3,3),dtype=np.uint8));count+=1
        areas=np.bincount(labels.ravel())
    return labels,[(i,int(areas[i])) for i in range(1,count) if areas[i]>=size_floor]

def foreground(source):
    from sprite_matte import matte_plain_background,significant_components
    im=source.convert("RGBA")
    alpha=im.getchannel("A")
    if alpha.getextrema()==(255,255):
        matte,audit=matte_plain_background(im);alpha=matte.getchannel("A")
        n=audit["substantial_regions"]
    else:n=significant_components(alpha)
    if n!=1:raise ValueError("Автовиділення потребує одного цілісного персонажа; виберіть маску вручну.")
    box=alpha.getbbox()
    if not box:raise ValueError("Порожній силует.")
    return np.asarray(alpha)>190,box

def _smooth_support(mask):
    """Remove isolated dust. Soften only inward; never spread beyond selection."""
    support=Image.fromarray(mask.astype(np.uint8)*255)
    interior=support.filter(ImageFilter.MinFilter(3))
    return Image.blend(support,interior,.35)

def cape_mask(source):
    im=source.convert("RGBA")
    fg,(x,y,X,Y)=foreground(im)
    w,h=X-x,Y-y
    if h<1.45*w or h<96:raise ValueError("Автоматичний плащ: потрібен персонаж у повний зріст.")
    hsv=np.asarray(im.convert("RGB").convert("HSV"))
    hue,sat,val=(hsv[:,:,i].astype(np.int16) for i in range(3))
    # Shoulder-side samples relative to the silhouette, never fixed pixels.
    # A seed's hue must dominate its sample. Distinct panels can have different colors.
    # Low-saturation background and very dark ink are excluded.
    chromatic=fg&(sat>=75)&(val>=60)
    combined=np.zeros(fg.shape,bool);panels=[]
    for l,r in ((.28,.45),(.59,.79)):
        sample=np.zeros(fg.shape,bool)
        sample[y+int(h*.16):y+int(h*.245),x+int(w*l):x+int(w*r)]=True
        seed=sample&chromatic
        if seed.sum()<max(18,w*h*.0004):continue
        hist=np.bincount(hue[seed],minlength=256)
        smooth=sum(np.roll(hist,d) for d in range(-4,5))
        peak=int(smooth.argmax())
        if smooth[peak]<.40*seed.sum():continue
        # Do not let a seed select orange hair: ambiguity is refused unless a
        # separate user mask is supplied. Ochre is retained; copper is excluded.
        if peak<19 or peak>244:continue
        circular=np.minimum(abs(hue-peak),256-abs(hue-peak))
        candidate=chromatic&(circular<=5)
        roi=np.zeros(fg.shape,bool)
        roi[y+int(h*.135):y+int(h*.355),x:X]=True
        candidate &=roi
        labels,components=_components(candidate,max(18,int(w*h*.00025)))
        eligible=[]
        for ident,area in components:
            part=labels==ident
            overlap=int((part&sample).sum())
            if overlap<max(12,int(seed.sum()*.035)):continue
            # Refuse large lower clothing panels that reach the lower ROI
            # boundary. A valid short cape may end near it but cannot continue.
            if part[y+int(h*.355)-2:y+int(h*.355)].sum()>max(6,area*.018):continue
            eligible.append((ident,area,overlap))
        if not eligible:continue
        eligible.sort(key=lambda q:-q[2])
        # One main connected panel per shoulder.
        ident,area,overlap=eligible[0]
        if len(eligible)>1 and eligible[1][2]>.65*overlap:continue
        combined|=labels==ident;panels.append({"hue":peak,"pixels":area,"seed_overlap":overlap})
    if len(panels)!=2:raise ValueError("Плащ виділено неоднозначно. Додайте чорно-білу маску або область.")
    area=int(combined.sum())
    if not .009<=area/(w*h)<=.18:raise ValueError("Автоматична область плаща надто мала або велика.")
    # Reject speckle at anti-aliased edges and avoid recoloring line art.
    cleaned=Image.fromarray(combined.astype(np.uint8)*255).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    support=(np.asarray(cleaned)>0)&combined
    mask=_smooth_support(support)
    if not mask.getbbox():raise ValueError("Порожня область після очищення.")
    return mask,{"method":"cape_shoulders_color_components_v1","target":"cape",
      "foreground_box":[x,y,X,Y],"panels":panels,"candidate_pixels":int(support.sum()),
      "review_required":True,"semantic_model":None}

def hair_mask(source):
    """Conservative chromatic hair candidate from head seeds, not face detection."""
    im=source.convert("RGBA")
    fg,(x,y,X,Y)=foreground(im)
    w,h=X-x,Y-y
    if h<1.4*w or h<96:raise ValueError("Автовиділення волосся: потрібен один персонаж у повний зріст.")
    hsv=np.asarray(im.convert("RGB").convert("HSV")).astype(np.int16)
    hue,sat,val=(hsv[:,:,i] for i in range(3))
    sample=np.zeros(fg.shape,bool)
    sample[y+int(h*.025):y+int(h*.105),x+int(w*.30):x+int(w*.70)]=True
    seed=sample&fg&(sat>=130)&(val>=55)
    if seed.sum()<max(28,w*h*.001):raise ValueError("Волосся не має надійного кольорового зразка.")
    hist=np.bincount(hue[seed],minlength=256)
    smooth=sum(np.roll(hist,d) for d in range(-5,6));peak=int(smooth.argmax())
    if smooth[peak]<.62*seed.sum():raise ValueError("Неоднозначний колір волосся.")
    distance=np.abs(hue-peak);distance=np.minimum(distance,256-distance)
    saturation=max(125,int(np.percentile(sat[seed],20))-35)
    roi=np.zeros(fg.shape,bool)
    roi[y:y+int(h*.285),x+int(w*.15):x+int(w*.85)]=True
    candidate=fg&roi&(sat>=saturation)&(val>=45)&(distance<=5)
    labels,parts=_components(candidate,max(20,int(w*h*.00015)))
    core=np.zeros(fg.shape,bool)
    for i,area in parts:
        part=labels==i
        if (part&seed).sum()>=max(12,seed.sum()*.035):core |= part
    if core.sum()<max(60,w*h*.002):raise ValueError("Не вдалося відокремити волосся.")
    # Neighboring strands may be separated by drawn ink. Only include connected
    # components immediately adjacent to seeded hair; do not flood the outfit.
    span=max(3,min(24,round(h*.025)))*2+1
    def dilate(values):
        try:
            import cv2
            return cv2.dilate(values.astype(np.uint8),np.ones((span,span),np.uint8))>0
        except ImportError:
            from scipy.ndimage import maximum_filter
            return maximum_filter(values,size=span)
    for _ in range(3):
        near=dilate(core)
        for i,area in parts:
            part=labels==i
            if (part&near).sum()>=max(8,area*.12):core|=part
    if not .002<=core.sum()/(w*h)<=.10:raise ValueError("Розмір області волосся неоднозначний.")
    mask=_smooth_support(core)
    return mask,{"method":"seeded_hair_color_v1","target":"hair","foreground_box":[x,y,X,Y],
      "hue":peak,"saturation_floor":saturation,"candidate_pixels":int(core.sum()),
      "review_required":True,"semantic_model":None,"partial_strands_possible":True}

def clipseg_mask(source,target,model_path):
    """Optional locally installed model. Explicitly refuse ambiguous regions."""
    from transformers import CLIPSegProcessor,CLIPSegForImageSegmentation
    import torch
    path=Path(model_path).expanduser().resolve()
    if not path.is_dir():raise ValueError("Локальний каталог CLIPSeg не знайдено.")
    processor=CLIPSegProcessor.from_pretrained(str(path),local_files_only=True)
    model=CLIPSegForImageSegmentation.from_pretrained(str(path),local_files_only=True).eval()
    descriptions={"cape":"short shoulder cape garment","hair":"hair of the character",
                  "sleeve":"sleeves of the garment","uniform":"medieval uniform clothing"}
    im=source.convert("RGBA")
    with torch.inference_mode():
        inputs=processor(text=[descriptions[target],"background"],images=[im.convert("RGB")]*2,
                         padding=True,return_tensors="pt")
        scores=model(**inputs).logits.sigmoid().cpu().numpy()
    score=np.asarray(Image.fromarray(scores[0]).resize(im.size,Image.Resampling.BILINEAR))
    bg=np.asarray(Image.fromarray(scores[1]).resize(im.size,Image.Resampling.BILINEAR))
    support=(score>=.65)&(score-bg>=.20)&(np.asarray(im.getchannel("A"))==255)
    labels,parts=_components(support,max(24,int(im.width*im.height*.001)))
    if not parts:raise ValueError("CLIPSeg не знайшов надійної області.")
    parts.sort(key=lambda v:-v[1])
    if len(parts)>2 and parts[2][1]>.25*parts[0][1]:raise ValueError("CLIPSeg знайшов кілька неоднозначних областей.")
    keep=[i for i,n in parts[:2] if n>=.15*parts[0][1]]
    support=np.isin(labels,keep)
    fraction=float(support.mean())
    if not .002<=fraction<=.45:raise ValueError("CLIPSeg: ненадійний розмір області.")
    return _smooth_support(support),{"method":"clipseg_local_v1","target":target,
        "candidate_pixels":int(support.sum()),"mean_score":round(float(score[support].mean()),3),
        "review_required":True,"semantic_model":path.name}

def propose_mask(source,target,model_path=None):
    if target not in TARGETS:raise ValueError("Невідома ціль локального редагування.")
    if model_path:return clipseg_mask(source,target,model_path)
    if target=="cape":return cape_mask(source)
    if target=="hair":return hair_mask(source)
    raise ValueError("Для цієї деталі необхідний локальний CLIPSeg або ручна маска.")

def audit_single_figure(image, *, plain=True):
    """Plain-background connected components are a warning, not person detection."""
    try:
        _,box=foreground(image.convert("RGBA"))
        x,y,X,Y=box
        margins=[x,y,image.width-X,image.height-Y]
        # Foreground can be a figure plus ornament touching the canvas. Do not
        # pass such a silhouette as a clean isolated figure or polish it blindly.
        if plain and (min(margins[0],margins[2])<max(2,image.width*.025)
                      or min(margins[1],margins[3])<max(2,image.height*.008)):
            return {"status":"review_required","reason":"foreground_touches_safe_margin",
                    "bbox":list(box),"margins":margins,"visual_review_required":True}
        return {"status":"one_connected_foreground","bbox":list(box),"margins":margins,"visual_review_required":True}
    except ValueError as exc:
        return {"status":"review_required","reason":str(exc),"visual_review_required":True}
