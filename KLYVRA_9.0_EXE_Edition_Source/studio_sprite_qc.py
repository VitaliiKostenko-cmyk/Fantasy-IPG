"""Technical QC for single-character RGBA sprites; not an anatomy classifier."""
from collections import deque
from PIL import Image, ImageStat

def inspect_sprite(image):
    im = image.convert('RGBA')
    w, h = im.size
    alpha = im.getchannel('A')
    solid = alpha.point(lambda p: 255 if p >= 128 else 0)
    box = solid.getbbox()
    hist = alpha.histogram()
    clear = hist[0] / (w*h)
    coverage = sum(hist[128:]) / (w*h)
    issues = []
    soft=sum(hist[1:128])/(w*h)
    # Widespread low-opacity fog is not a clean transparent gameplay sprite.
    if soft>.12 and soft>coverage*.25:issues.append('alpha_haze')
    edges=[alpha.crop((0,0,w,1)),alpha.crop((0,h-1,w,h)),
           alpha.crop((0,1,1,max(1,h-1))),alpha.crop((w-1,1,w,max(1,h-1)))] if h>=2 else [alpha]
    border_visible=sum(sum(e.histogram()[16:]) for e in edges)/max(1,sum(e.width*e.height for e in edges))
    if border_visible>.05:issues.append('visible_border')
    if clear < .08: issues.append('insufficient_transparency')
    if not .12 <= coverage <= .82: issues.append('foreground_coverage')
    margins=None;frame_contact=False
    if not box:
        issues.append('empty_foreground')
    else:
        x, y, X, Y = box
        margins={'left':round(x/w,4),'top':round(y/h,4),'right':round((w-X)/w,4),'bottom':round((h-Y)/h,4)}
        frame_contact=min(x,y,w-X,h-Y)==0
        if min(x, y, w-X, h-Y) < max(2, round(min(w,h)*.01)):
            issues.append('clipped_or_no_margin')
        if (Y-y)/h < .65 or (X-x)/w < .18:
            issues.append('subject_too_small')
        if max(ImageStat.Stat(im.convert('RGB'), solid).stddev) < 8:
            issues.append('flat_foreground')
    # Count major disconnected foreground regions on a small mask.
    small = solid.copy()
    small.thumbnail((128, 128), Image.Resampling.NEAREST)
    sw, sh = small.size
    pixels = bytearray(small.tobytes())
    areas = []
    for i in range(len(pixels)):
        if not pixels[i]: continue
        pixels[i] = 0
        q = deque([i]); area = 0
        while q:
            p = q.popleft(); area += 1
            x, y = p % sw, p // sw
            for j in (p-1 if x else -1, p+1 if x+1<sw else -1,
                      p-sw if y else -1, p+sw if y+1<sh else -1):
                if j >= 0 and pixels[j]:
                    pixels[j] = 0; q.append(j)
        areas.append(area)
    areas.sort(reverse=True)
    if len(areas)>1 and areas[1] >= max(16, areas[0]*.18):
        issues.append('multiple_large_regions')
    fragments=sum(areas[1:])/max(1,sum(areas))
    if len(areas)>=8 and fragments>.04:issues.append('fragmented_foreground')
    return {'passed': not issues, 'issues': issues, 'size': [w,h],
            'transparent_fraction': round(clear,4), 'foreground_fraction': round(coverage,4),
            'low_alpha_fraction':round(soft,4),'visible_border_fraction':round(border_visible,4),
            'fragment_fraction':round(fragments,4),'frame_contact':frame_contact,'margins':margins,
            'bbox': list(box) if box else None, 'major_regions': sum(x>=max(16,areas[0]*.18) for x in areas),
            'requires_human_review': True,
            'anatomy_verified': False, 'style_verified': False}
