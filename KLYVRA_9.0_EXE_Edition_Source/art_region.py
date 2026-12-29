"""Local, conservative candidate masks for contextual edits.

The built-in selector is a color/geometry heuristic for a *single full-length
character with a short cape*. It is not neural semantic segmentation. Optional
local CLIPSeg accepts other named objects; its uncertain masks are refused.
No image is sent to a remote inference API.
"""
from pathlib import Path
import re
from PIL import Image, ImageFilter, ImageDraw
import numpy as np

TARGETS={
    "cape":r"\b(?:плащ\w*|накидк\w*|cape|cloak)\b",
    "hair":r"\b(?:волосс\w*|hair)\b",
    "face":r"\b(?:обличч\w*|face|facial features)\b",
    "sleeve":r"\b(?:рукав\w*|sleeves?)\b",
    "uniform":r"\b(?:костюм\w*|uniform|outfit)\b",
    "armor":r"\b(?:нагрудник\w*|обладунк\w*|брон\w*|breastplate|armor|armour)\b",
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

def face_mask(source):
    """Try the established mask first, then a bounded deeper warm-skin profile.
    
    Neither profile is a general face detector; ambiguous candidates are refused.
    """
    try:
        return _face_palette(source, deep=False)
    except ValueError as first:
        try:
            return _face_palette(source, deep=True)
        except ValueError:
            raise first


def _face_palette(source, *, deep=False):
    """Bounded color/geometry selection for full-length original illustrations."""
    im=source.convert("RGBA")
    fg,(x,y,X,Y)=foreground(im);w,h=X-x,Y-y
    if h<1.4*w or h<160:raise ValueError("Для локальної маски обличчя потрібен персонаж у повний зріст.")
    hsv=np.asarray(im.convert("RGB").convert("HSV")).astype(np.int16)
    hue,sat,val=(hsv[:,:,i] for i in range(3))
    roi=np.zeros(fg.shape,bool)
    bottom=.22 if deep else .19
    roi[y+round(h*.025):y+round(h*bottom),x+round(w*.23):x+round(w*(.90 if deep else .80))]=True
    seed=np.zeros(fg.shape,bool)
    if deep:
        # Three-quarter dark-elf reference: red-brown hue straddles zero,
        # skin is darker than the v3 cutoff and the face is off centre.
        seed[y+round(h*.065):y+round(h*.17),x+round(w*.40):x+round(w*.78)]=True
        skin=fg&roi&((hue<=35)|(hue>=250))&(sat>=22)&(sat<=165)&(val>=110)
    else:
        seed[y+round(h*.055):y+round(h*.12),x+round(w*.43):x+round(w*.64)]=True
        skin=fg&roi&(hue>=5)&(hue<=35)&(sat>=10)&(sat<=125)&(val>=155)
    labels,parts=_components(skin,max(32,round(w*h*.0005)))
    ranked=sorted(((int(((labels==i)&seed).sum()),i,area) for i,area in parts),reverse=True)
    if not ranked or ranked[0][0]<max(30,round(seed.sum()*.14)):
        raise ValueError("Не вдалося надійно виділити обличчя за палітрою.")
    n,i,area=ranked[0]
    if len(ranked)>1 and ranked[1][0]>.4*n:raise ValueError("Неоднозначна область обличчя.")
    # Fill enclosed eyes and lips, never disconnected color regions.
    inverse,_=_components(~(labels==i),1)
    core=(inverse!=inverse[0,0])&roi&fg
    ys,xs=np.where(core);bw=xs.max()-xs.min()+1;bh=ys.max()-ys.min()+1
    if not (.08*w<=bw<=.40*w and .035*h<=bh<=.15*h and .42<=bw/bh<=1.65
            and .002<=core.sum()/(w*h)<=.055):
        raise ValueError("Геометрія області обличчя неоднозначна.")
    if ys.max()>=y+round(h*bottom)-1:raise ValueError("Обличчя зливається з нижньою областю.")
    # Ink may connect an eye to the exterior of the skin component (v6
    # excluded most of one eye on the real reference). Fill bounded gaps
    # between skin pixels and within their convex envelope, not hair.
    rows=[]
    for iy in range(int(ys.min()),int(ys.max())+1):
        xx=np.flatnonzero(core[iy])
        if len(xx)>=2:rows.extend([(int(xx[0]),iy),(int(xx[-1]),iy)])
    points=sorted(set(rows))
    def cross(o,a,b):return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    def half(points):
        chain=[]
        for p in points:
            while len(chain)>=2 and cross(chain[-2],chain[-1],p)<=0:chain.pop()
            chain.append(p)
        return chain
    hull=half(points)[:-1]+half(reversed(points))[:-1]
    if len(hull)<3:raise ValueError("Не вдалося замкнути контур обличчя.")
    envelope=Image.new("L",im.size)
    ImageDraw.Draw(envelope).polygon(hull,fill=255)
    interior=np.asarray(envelope.filter(ImageFilter.MinFilter(3)))>0
    # Only internal ink and muted colors, not vivid hair or background.
    additions=interior&roi&fg&~core&((sat<=145)|(val<=65))
    # The v5 original guard has large brown irises/strong lashes. Its skin
    # component wraps around both eyes, but erosion removed much of the ink.
    # Permit only bounded gaps between skin on both sides in the eye-height
    # band; never grow the outside contour or bridge to colored hair.
    eye_band=np.zeros_like(core)
    for iy in range(int(ys.min()+bh*.28),int(ys.min()+bh*.66)+1):
        xx=np.flatnonzero(core[iy])
        if len(xx)>=4 and xx[-1]-xx[0]>=bw*.44:
            eye_band[iy,xx[0]+2:xx[-1]-1]=True
    pupil_fill=eye_band&interior&roi&fg&~core&((val<=165)|(sat<=145))
    additions|=pupil_fill
    if additions.sum()>max(24,core.sum()*.36):
        raise ValueError("Надто велика неоднозначна область очей/контуру.")
    core|=additions
    recovered_irises=np.zeros_like(core)
    if deep:
        # A saturated contrasting iris may lie at the open side of the skin
        # envelope in three-quarter view. Recover two small red components
        # near the independently supported face, not the complete eyelash/hair.
        # For other eye colors rely on the normal interior or a manual mask.
        # Exclude the cool pale hair and lower neck from this fallback.
        try:
            import cv2
            distance=cv2.distanceTransform((~core).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        except ImportError:
            from scipy.ndimage import distance_transform_edt
            distance=distance_transform_edt(~core)
        near=distance<=max(3,bw*.12)
        deep_band=np.zeros_like(core)
        deep_band[int(ys.min()+bh*.27):int(ys.min()+bh*.67)+1,
                  max(0,int(xs.min()-bw*.12)):min(im.width,int(xs.max()+bw*.12)+1)]=True
        bright_red=fg&near&deep_band&((hue<9)|(hue>245))&(sat>135)&(val>90)
        el,ep=_components(bright_red,max(8,round(bw*bh*.00065)))
        eye_parts=[]
        for ident,area in ep:
            yy,xx=np.where(el==ident)
            if area<=bw*bh*.035 and xx.max()-xx.min()<bw*.30 and yy.max()-yy.min()<bh*.16:
                eye_parts.append((ident,area,float(xx.mean()),float(yy.mean())))
        if len(eye_parts)==2 and abs(eye_parts[0][2]-eye_parts[1][2])>=bw*.24 and abs(eye_parts[0][3]-eye_parts[1][3])<=bh*.14:
            recovered_irises=np.isin(el,[p[0] for p in eye_parts])
        protect_hair=(hue>=170)&(hue<245)&(val>=115)
        core&=~protect_hair
        pupil_fill&=~protect_hair
        core[int(ys.min()+bh*.88):,:]=False
        core|=recovered_irises
    mask=Image.fromarray(core.astype(np.uint8)*255).filter(ImageFilter.MinFilter(3))
    # Reapply only the strongly bounded interior, so eyes do not develop
    # holes after the erosion used to protect the face/hair contour.
    stable=(np.asarray(mask)>0)|(pupil_fill&eye_band)|recovered_irises
    return _smooth_support(stable),{"method":"bounded_face_palette_v4_deep" if deep else "bounded_face_palette_v3","target":"face",
        "interior_ink_recovered":int(additions.sum()),"eye_band_recovered":int(pupil_fill.sum()),"contrasting_iris_pixels":int(recovered_irises.sum()),
        "foreground_box":[x,y,X,Y],"candidate_pixels":int(stable.sum()),
        "review_required":True,"semantic_model":None,"palette_scope":"deeper_warm_skin_only" if deep else "warm_skin_only"}

# CLIPSeg scores are heuristic probabilities, not calibrated certainty.
# Use synonyms and two views to recover small details without simply lowering
# the threshold everywhere. Each inference batch is small and local to the PC.
SEMANTIC_QUERIES={
    "cape":("short shoulder cape", "cloak covering the shoulders", "cape fabric"),
    "hair":("hair on the head", "hairstyle and braids", "strands of hair"),
    "face":("face", "human face", "facial features"),
    "sleeve":("sleeve", "clothing sleeve", "fabric covering the arm"),
    "uniform":("medieval uniform clothing", "clothed costume", "fabric garment"),
    "armor":("metal breastplate", "chest armor plate", "steel chestplate"),
}

def _semantic_views(im,target):
    box=(0,0,*im.size)
    fg=np.asarray(im.getchannel("A"))==255
    silhouette=None
    try:
        silhouette,bb=foreground(im)
        fg &= silhouette
    except ValueError:
        bb=None
    views=[box]
    if bb:
        x,y,X,Y=bb; w,h=X-x,Y-y
        # A full frame loses individual braids/small sleeves at CLIPSeg's 352px
        # input. Add a contextual upper-body crop; no hard crop on portraits.
        if h>=1.35*w and target!="uniform":
            fraction={"hair":.39,"cape":.53,"sleeve":.68,"face":.27,"armor":.43}[target]
            pad=max(8,int(w*.09))
            crop=(max(0,x-pad),max(0,y-pad),min(im.width,X+pad),min(im.height,y+round(h*fraction)+pad))
            if crop!=box:views.append(crop)
            if target=="face":
                close=(max(0,x+round(w*.20)),max(0,y-pad),min(im.width,x+round(w*.85)),min(im.height,y+round(h*.20)))
                if close not in views:views.append(close)
                fg[y+round(h*.22):,:]=False
            if target=="armor":
                fg[:y+round(h*.15),:]=False
                fg[y+round(h*.43):,:]=False
            if target=="sleeve":
                # Add side views for narrow sleeves at the model's small input
                # resolution. Keep original coordinates; never union disjoint masks.
                top=max(0,y+round(h*.13));bottom=min(im.height,y+round(h*.67))
                for left,right in ((max(0,x-pad),x+round(w*.61)),(x+round(w*.39),min(im.width,X+pad))):
                    side=(left,top,right,bottom)
                    if side not in views:views.append(side)
                fg[:y+round(h*.13),:]=False
                fg[y+round(h*.72):,:]=False
    return fg,views

def _score_support(scores,contrast,fg):
    """Confidence hysteresis: lower-score pixels must connect to strong seeds."""
    score=np.asarray(scores,dtype=np.float32);contrast=np.asarray(contrast,dtype=np.float32)
    if score.shape!=fg.shape or contrast.shape!=fg.shape or not np.isfinite(score).all() or not np.isfinite(contrast).all():
        raise ValueError("CLIPSeg: некоректна карта ймовірностей.")
    core=fg&(score>=.62)&(contrast>=.16)
    loose=fg&(score>=.49)&(contrast>=.10)
    labels,parts=_components(loose,max(24,int(fg.sum()*.00065)))
    eligible=[]
    for i,area in parts:
        n=int(((labels==i)&core).sum())
        if n>=max(12,area*.12):eligible.append((i,area,n))
    if not eligible:raise ValueError("CLIPSeg не знайшов надійної області.")
    eligible.sort(key=lambda v:-v[2])
    if len(eligible)>2 and eligible[2][2]>.25*eligible[0][2]:
        raise ValueError("CLIPSeg знайшов кілька неоднозначних областей.")
    keep=[i for i,area,n in eligible[:2] if n>=.12*eligible[0][2]]
    support=np.isin(labels,keep)
    fraction=float(support.sum()/max(1,fg.sum()))
    if not .002<=fraction<=.55:raise ValueError("CLIPSeg: ненадійний розмір області.")
    return support,int((support&core).sum())

def anchor_support(score,contrast,fg,anchor):
    """Independent local geometry + relative neural evidence, fail closed.

    Never turns a weak probability map into a free-standing semantic mask.
    Compare against the nearby foreground ring, not easy background pixels.
    """
    active=(np.asarray(anchor.convert("L"))>0)&fg
    if active.sum()<40:raise ValueError("CLIPSeg: замало незалежної області для перевірки.")
    bb=anchor.getbbox();span=max(7,min(61,round(max(bb[2]-bb[0],bb[3]-bb[1])*.28)))|1
    near=np.asarray(Image.fromarray(active.astype(np.uint8)*255).filter(ImageFilter.MaxFilter(span)))>0
    ring=near&fg&~active
    if ring.sum()<40:raise ValueError("CLIPSeg: недостатньо сусідніх пікселів для порівняння.")
    inner=float(np.median(score[active]));outer=float(np.median(score[ring]))
    contrast_inner=float(np.median(contrast[active]))
    threshold=max(.18,outer+.065)
    evidence=active&(score>=threshold)&(contrast>=.045)
    fraction=float(evidence.sum()/active.sum())
    if inner-outer<.055 or contrast_inner<.045 or fraction<.45:
        raise ValueError("CLIPSeg: відносна впевненість недостатня.")
    return evidence,int(evidence.sum()),{"inside_median":round(inner,4),"nearby_median":round(outer,4),
        "median_margin":round(contrast_inner,4),"supported_fraction":round(fraction,4),
        "threshold":round(threshold,4),"not_independent_mask":True}


class ClipsegSession:
    """Load local weights once; bound query batches to two images."""
    def __init__(self,model_path):
        from transformers import CLIPSegProcessor,CLIPSegForImageSegmentation
        import torch
        path=Path(model_path).expanduser().resolve()
        if not path.is_dir():raise ValueError("Локальний каталог CLIPSeg не знайдено.")
        self.processor=CLIPSegProcessor.from_pretrained(str(path),local_files_only=True)
        self.model=CLIPSegForImageSegmentation.from_pretrained(str(path),local_files_only=True).eval()
        self.torch=torch
    def __call__(self,frame,queries):
        outputs=[]
        with self.torch.inference_mode():
            for start in range(0,len(queries),2):
                chunk=list(queries[start:start+2])
                inputs=self.processor(text=chunk,images=[frame]*len(chunk),padding=True,return_tensors="pt")
                logits=self.model(**inputs).logits.sigmoid().cpu().numpy()
                outputs.append(logits if logits.ndim==3 else logits[None])
        return np.concatenate(outputs,axis=0)


def clipseg_mask(source,target,model_path,*,predict=None,anchor=None):
    """Local model, original coordinates, confidence-bounded mask."""
    path=Path(model_path).expanduser().resolve()
    if predict is None:predict=ClipsegSession(path)
    im=source.convert("RGBA")
    # Transparent RGB stored behind alpha must not influence identification.
    rgb=Image.new("RGBA",im.size,(235,235,235,255));rgb.alpha_composite(im);rgb=rgb.convert("RGB")
    fg,views=_semantic_views(im,target)
    score=np.zeros(fg.shape,np.float32);contrast=np.zeros(fg.shape,np.float32)
    queries=SEMANTIC_QUERIES[target]+("background",)
    for box in views:
        x,y,X,Y=box
        raw=np.asarray(predict(rgb.crop(box),queries),dtype=np.float32)
        if raw.ndim!=3 or raw.shape[0]!=len(queries) or not np.isfinite(raw).all():
            raise ValueError("CLIPSeg: некоректний результат моделі.")
        # Median of three related descriptions prevents one prompt from taking
        # over; compare with negative/background score on the same view.
        positive=np.median(raw[:-1],axis=0); negative=raw[-1]
        def resize(a):
            return np.asarray(Image.fromarray(a).resize((X-x,Y-y),Image.Resampling.BILINEAR))
        ps,margin=resize(positive),resize(positive-negative)
        region=score[y:Y,x:X]; old=contrast[y:Y,x:X]
        # Keep score and its corresponding margin from the same view, rather
        # than taking independent maxima from unrelated predictions.
        better=ps-np.maximum(0,.16-margin)>region-np.maximum(0,.16-old)
        np.copyto(region,ps,where=better);np.copyto(old,margin,where=better)
    try:support,seeds=_score_support(score,contrast,fg)
    except ValueError:
        if anchor is None:raise
        # Low absolute scores occur on stylized drawings. Use CLIPSeg only
        # to corroborate independently validated geometry, never grow it.
        support,seeds,relative=anchor_support(score,contrast,fg,anchor)
        return _smooth_support(support),{"method":"clipseg_anchor_relative_v1","target":target,
            "candidate_pixels":int(support.sum()),"strong_seed_pixels":seeds,
            "relative_evidence":relative,"views":[list(v) for v in views],
            "queries":list(queries),"review_required":True,"semantic_model":path.name}
    return _smooth_support(support),{"method":"clipseg_multiview_v3_"+target if target in ("face","sleeve") else "clipseg_multiview_v2","target":target,
        "candidate_pixels":int(support.sum()),"strong_seed_pixels":seeds,
        "mean_score":round(float(score[support].mean()),3),"views":[list(v) for v in views],
        "queries":list(queries),"foreground_constrained":bool(fg.sum()<fg.size),
        "review_required":True,"semantic_model":path.name}

def reconcile_masks(heuristic,semantic):
    """Do not silently trust incomplete or conflicting masks.

    Color geometry is preferred only if it is validated independently and
    semantic evidence substantially overlaps it. Never union disjoint areas.
    """
    h,ha=heuristic;s,sa=semantic
    a=np.asarray(h)>0;b=np.asarray(s)>0
    intersection=int((a&b).sum());na=int(a.sum());nb=int(b.sum())
    sem_overlap=intersection/max(1,nb);local_overlap=intersection/max(1,na)
    comparison={"semantic_pixels":nb,"heuristic_pixels":na,"intersection_pixels":intersection,
        "semantic_overlap":round(sem_overlap,4),"heuristic_overlap":round(local_overlap,4),
        "iou":round(intersection/max(1,int((a|b).sum())),4)}
    if sa.get("method")=="clipseg_anchor_relative_v1":
        if sem_overlap>=.98 and local_overlap>=.45:
            return h,dict(ha,semantic_status="relative_anchor_only",semantic_audit=sa,mask_comparison=comparison)
        raise ValueError("CLIPSeg: відносна перевірка не підтримує незалежну маску.")
    if sem_overlap>=.55 and local_overlap<.67:
        return h,dict(ha,semantic_status="partial",semantic_audit=sa,mask_comparison=comparison)
    if local_overlap>=.67 and sem_overlap>=.55:
        # Do not add pixels beyond the independently supported color mask;
        # this guards face/skin, ink lines and other clothing in recolor edits.
        return h,dict(ha,semantic_status="corroborated",semantic_audit=sa,mask_comparison=comparison)
    raise ValueError("CLIPSeg та локальне виділення суперечать одне одному. Потрібна ручна маска.")

def corroborate_anchor_crop(source,target,heuristic,model_path,predict):
    """On global disagreement, ask the real network about an independent crop.

    No union with global or crop masks. Accept only the prevalidated region if
    the crop model discriminates it from the nearby foreground and competitor.
    Useful for small drawn faces and shoulder capes at 352px model resolution.
    """
    h,ha=heuristic
    x,y,X,Y=h.getbbox()
    pad=max(8,round(max(X-x,Y-y)*.48))
    box=(max(0,x-pad),max(0,y-pad),min(source.width,X+pad),min(source.height,Y+pad))
    fg,_=foreground(source)
    im=source.convert("RGBA")
    rgb=Image.new("RGBA",im.size,(235,235,235,255));rgb.alpha_composite(im)
    queries=SEMANTIC_QUERIES[target]+(("hair and clothing" if target=="face" else "hair and face"),)
    raw=np.asarray(predict(rgb.crop(box).convert("RGB"),queries),dtype=np.float32)
    if raw.ndim!=3 or raw.shape[0]!=len(queries) or not np.isfinite(raw).all():
        raise ValueError("CLIPSeg: некоректна локальна карта.")
    w,t=box[2]-box[0],box[3]-box[1]
    def resize(a):return np.asarray(Image.fromarray(a).resize((w,t),Image.Resampling.BILINEAR))
    ps=np.median(raw[:-1],axis=0)
    score=resize(ps);margin=resize(ps-raw[-1])
    ff=fg[box[1]:box[3],box[0]:box[2]]
    local=h.crop(box)
    evidence,n,relative=anchor_support(score,margin,ff,local)
    # Strong, spatially discriminating support on the independent crop,
    # even if a globally stronger competing region was proposed.
    audit=dict(ha,semantic_status="relative_anchor_crop_only",semantic_audit={
        "method":"clipseg_anchor_crop_v1","semantic_model":Path(model_path).name,
        "views":[list(box)],"queries":list(queries),"relative_evidence":relative,
        "supported_pixels":n,"global_disagreement":True,"review_required":True})
    return h,audit


def propose_mask(source,target,model_path=None,*,predict=None):
    if target not in TARGETS:raise ValueError("Невідома ціль локального редагування.")
    selector={"cape":cape_mask,"hair":hair_mask,"face":face_mask}.get(target)
    if not model_path:
        if selector:return selector(source)
        raise ValueError("Для цієї деталі необхідний локальний CLIPSeg або ручна маска.")
    heuristic=None
    if selector:
        try:heuristic=selector(source)
        except ValueError:pass
    try:
        if predict is None:
            session=None
            def predict(frame,queries):
                nonlocal session
                if session is None:session=ClipsegSession(model_path)
                return session(frame,queries)
        semantic=clipseg_mask(source,target,model_path,predict=predict,**({"anchor":heuristic[0]} if heuristic else {}))
    except (ValueError,ImportError,OSError,RuntimeError) as exc:
        # A failed optional model must not disable a working bounded selector.
        # Record the fallback explicitly; it is not a neural segmentation.
        if heuristic:
            mask,audit=heuristic
            return mask,dict(audit,semantic_status="unavailable_or_refused",semantic_error=str(exc))
        raise
    if heuristic:
        try:return reconcile_masks(heuristic,semantic)
        except ValueError:
            if target in ("face","cape") and predict is not None:
                return corroborate_anchor_crop(source,target,heuristic,model_path,predict)
            raise
    mask,audit=semantic
    return mask,dict(audit,semantic_status="semantic_only")
    
def audit_single_figure(image, *, plain=True):
    """Plain-background connected components are a warning, not person detection."""
    try:
        fg,box=foreground(image.convert("RGBA"))
        x,y,X,Y=box
        margins=[x,y,image.width-X,image.height-Y]
        # Foreground can be a figure plus ornament touching the canvas. Do not
        # pass such a silhouette as a clean isolated figure or polish it blindly.
        if plain and (min(margins[0],margins[2])<max(2,image.width*.025)
                      or min(margins[1],margins[3])<max(2,image.height*.008)):
            return {"status":"review_required","reason":"foreground_touches_safe_margin",
                    "bbox":list(box),"margins":margins,"visual_review_required":True}
        audit={"status":"one_connected_foreground","bbox":list(box),"margins":margins,"visual_review_required":True}
        if plain and image.convert("RGBA").getchannel("A").getextrema()==(255,255):
            # Compare only background well away from the extracted silhouette.
            # A texture threshold is an advisory composition rejection, not
            # semantic recognition of a wall or ornamental frame.
            pad=max(3,min(15,round(min(image.size)*.023)))|1
            expanded=np.asarray(Image.fromarray(fg.astype(np.uint8)*255).filter(ImageFilter.MaxFilter(pad)))>0
            outside=~expanded
            if outside.sum()>=image.width*image.height*.10:
                rgb=np.asarray(image.convert("RGB"),dtype=np.int16)[outside]
                delta=np.max(np.abs(rgb-np.median(rgb,axis=0)),axis=1)
                grey=image.convert("L")
                high=np.abs(np.asarray(grey,dtype=np.float32)-np.asarray(grey.filter(ImageFilter.GaussianBlur(1.5)),dtype=np.float32))[outside]
                stats={"pixels":int(outside.sum()),"nonuniform_fraction":round(float((delta>20).mean()),5),
                       "texture_fraction":round(float((high>5).mean()),5),"mean_highpass":round(float(high.mean()),5)}
                audit["background_audit"]=stats
                if stats["nonuniform_fraction"]>.18 or (stats["texture_fraction"]>.08 and stats["mean_highpass"]>1.25):
                    audit.update(status="review_required",reason="nonplain_background_texture")
        return audit
    except ValueError as exc:
        return {"status":"review_required","reason":str(exc),"visual_review_required":True}
