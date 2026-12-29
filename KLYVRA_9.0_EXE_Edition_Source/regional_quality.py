"""Measured, conservative candidate checks for color-guided local art edits.

This is not an artistic score or a semantic detector. Metrics operate only on
strong mask coverage. Rejected candidates are kept separately for review.
"""
import colorsys
import numpy as np
from PIL import Image, ImageColor, ImageFilter

def palette_guide(source, mask, color):
    """Hue replacement with local tonal variation; exact mask boundary."""
    if not isinstance(color,str) or len(color)!=7 or not color.startswith('#'):
        raise ValueError('Колір має бути у форматі #RRGGBB.')
    r,g,b=ImageColor.getrgb(color)
    h,s,v=colorsys.rgb_to_hsv(r/255,g/255,b/255)
    recolored=Image.new('RGBA',source.size)
    pixels=[]
    for R,G,B,A in source.getdata():
        _,ss,vv=colorsys.rgb_to_hsv(R/255,G/255,B/255)
        rgb=colorsys.hsv_to_rgb(h,s*min(1,ss/.18),min(1,vv*v/.78))
        pixels.append((*[round(c*255) for c in rgb],A))
    recolored.putdata(pixels)
    return Image.composite(recolored,source,mask)

def inspect_region(reference, candidate, mask, color=None):
    """Flag severe clipping/saturation or failure to follow requested hue."""
    selected=np.asarray(mask)>=180
    n=int(selected.sum())
    if n<32:
        return {'method':'regional_color_gate_v1','status':'manual_review',
                'reason':'low_mask_support','pixels':n,'issues':[]}
    def stats(image):
        rgb=np.asarray(image.convert('RGB'))[selected].astype(np.int16)
        hsv=np.asarray(image.convert('HSV'))[selected].astype(np.int16)
        v=hsv[:,2];s=hsv[:,1]
        return {
            'neon_fraction':round(float(((s>230)&(v>150)).mean()),5),
            'clipped_rgb_fraction':round(float(((rgb.max(1)>=249)&(rgb.min(1)<=6)).mean()),5),
            'extreme_value_fraction':round(float(((v>=249)|(v<=10)).mean()),5),
        },hsv
    base,_=stats(reference);actual,hsv=stats(candidate)
    issues=[]
    if actual['neon_fraction']>max(.16,base['neon_fraction']+.14):issues.append('new_neon_saturation')
    if actual['clipped_rgb_fraction']>max(.08,base['clipped_rgb_fraction']+.06):issues.append('new_channel_clipping')
    if actual['extreme_value_fraction']>max(.18,base['extreme_value_fraction']+.14):issues.append('new_value_clipping')
    if color:
        target=colorsys.rgb_to_hsv(*[x/255 for x in ImageColor.getrgb(color)])
        if target[1]>=.22:
            hue=np.round(target[0]*255)
            distance=np.abs(hsv[:,0]-hue)
            chromatic=(hsv[:,1]>=45)&(hsv[:,2]>=28)
            # Require a substantial amount of the intended hue over the whole
            # confident region (not merely one green speck in a wrong result).
            coverage=float((chromatic&(np.minimum(distance,256-distance)<=24)).mean())
        else:
            coverage=float((hsv[:,1]<=55).mean())
        actual['target_color_coverage']=round(coverage,5)
        if coverage<.64:issues.append('target_color_not_preserved')
    return {'method':'regional_color_gate_v1','status':'rejected' if issues else 'candidate',
            'pixels':n,'baseline':base,'candidate':actual,'issues':issues,
            'visual_review_required':True}

def detail_requested(prompt):
    """Only a request about fine material/detail opts into the stricter check."""
    import re
    return bool(re.search(r"\b(?:detailed|detail|detailing|embroider\w*|woven|weave|stitch\w*|intricate|texture|textured|детал\w*|вишив\w*|фактур\w*|тканн\w*)\b",prompt,re.I))

def inspect_detail(reference,candidate,mask,*,min_ratio=.85):
    """Measure visible luminance detail strictly inside the selected region.

    A cheap technical guard, not a perceptual or artistic quality classifier.
    Border pixels are excluded so new mask seams cannot masquerade as detail.
    Reject destructive smoothing and excessive high-frequency amplification.
    """
    interior=np.asarray(mask.convert("L").filter(ImageFilter.MinFilter(7)))>=180
    n=int(interior.sum())
    if n<64:
        return {"method":"regional_detail_guard_v1","status":"manual_review","pixels":n,"issues":["insufficient_interior"]}
    def highpass(im):
        g=im.convert("L")
        return np.asarray(g,dtype=np.float32)-np.asarray(g.filter(ImageFilter.GaussianBlur(2)),dtype=np.float32)
    a,b=highpass(reference)[interior],highpass(candidate)[interior]
    base=float(np.mean(np.abs(a)));actual=float(np.mean(np.abs(b)))
    change=float(np.mean(np.abs(a-b)))
    ratio=actual/max(base,.10)
    issues=[]
    if base>=.45 and ratio<min_ratio:issues.append("lost_fine_detail")
    if actual>max(3.5,base*3.0):issues.append("excess_high_frequency")
    if change<.35 or (base<.25 and actual<.40):issues.append("insufficient_detail_change")
    return {"method":"regional_detail_guard_v1","status":"rejected" if issues else "candidate",
        "pixels":n,"reference_highpass_mean":round(base,5),"candidate_highpass_mean":round(actual,5),
        "detail_ratio":round(ratio,5),"minimum_ratio":min_ratio,"highpass_change":round(change,5),"issues":issues,
        "visual_review_required":True}

def inspect_face_structure(reference,candidate,mask):
    """Reject erased or displaced facial ink; not identity recognition."""
    interior=np.asarray(mask.convert("L").filter(ImageFilter.MinFilter(3)))>=180
    def edges(im):
        g=np.asarray(im.convert('L'),dtype=np.float32)
        dx=np.abs(g[:,2:]-g[:,:-2]);dy=np.abs(g[2:,:]-g[:-2,:])
        magnitude=np.zeros(g.shape,np.float32)
        magnitude[1:-1,1:-1]=np.maximum(dx[1:-1,:],dy[:,1:-1])
        return (magnitude>=45)&interior
    a,b=edges(reference),edges(candidate)
    def near(edge):
        return np.asarray(Image.fromarray(edge.astype(np.uint8)*255).filter(ImageFilter.MaxFilter(5)))>0
    n=int(a.sum());m=int(b.sum())
    if n<20:
        return {"method":"face_ink_structure_v1","status":"manual_review","reference_edges":n,"issues":["insufficient_reference_ink"]}
    nearby=near(b)
    retained=float((a&nearby).sum()/n);ratio=m/n
    issues=[];halves={}
    # Aggregate retention hid the missing or flattened smaller eye in v6.
    # Compare horizontal halves only when both contain measurable source ink.
    bb=mask.getbbox()
    center=(bb[0]+bb[2])//2 if bb else a.shape[1]//2
    for name,span in (("left",slice(None,center)),("right",slice(center,None))):
        ai=a[:,span];bi=b[:,span];count=int(ai.sum())
        if count>=18:
            r=float((ai&nearby[:,span]).sum()/count);density=float(bi.sum()/count)
            halves[name]={"reference_edges":count,"retained_fraction":round(r,4),"edge_ratio":round(density,4)}
            if r<.65 or not .55<=density<=3.0:issues.append("facial_ink_"+name)
        else:halves[name]={"reference_edges":count,"status":"insufficient_ink"}
    if retained<.72:issues.append("facial_ink_displaced")
    if not .65<=ratio<=2.8:issues.append("facial_ink_density_changed")
    return {"method":"face_ink_structure_v2","status":"rejected" if issues else "candidate",
            "reference_edges":n,"candidate_edges":m,"retained_edge_fraction":round(retained,4),
            "edge_density_ratio":round(ratio,4),"half_audit":halves,"issues":issues,"visual_review_required":True}
