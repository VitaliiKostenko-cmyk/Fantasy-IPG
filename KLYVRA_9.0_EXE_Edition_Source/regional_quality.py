"""Measured, conservative candidate checks for color-guided local art edits.

This is not an artistic score or a semantic detector. Metrics operate only on
strong mask coverage. Rejected candidates are kept separately for review.
"""
import colorsys
import numpy as np
from PIL import Image, ImageColor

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
