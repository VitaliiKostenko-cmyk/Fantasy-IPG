"""Technical QC for single-character RGBA sprites; not an anatomy classifier."""
from collections import deque
from PIL import Image, ImageStat
from sprite_composition import alpha_panel_evidence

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
    components = []
    for i in range(len(pixels)):
        if not pixels[i]: continue
        pixels[i] = 0
        q = deque([i]); area = 0
        x0=x1=i%sw; y0=y1=i//sw
        while q:
            p = q.popleft(); area += 1
            x, y = p % sw, p // sw
            x0=min(x0,x); x1=max(x1,x); y0=min(y0,y); y1=max(y1,y)
            for j in (p-1 if x else -1, p+1 if x+1<sw else -1,
                      p-sw if y else -1, p+sw if y+1<sh else -1):
                if j >= 0 and pixels[j]:
                    pixels[j] = 0; q.append(j)
        areas.append(area)
        components.append((area,x0,y0,x1+1,y1+1))
    areas.sort(reverse=True)
    if len(areas)>1 and areas[1] >= max(16, areas[0]*.18):
        issues.append('multiple_large_regions')
    # Smaller inset portraits can be substantial without reaching the old
    # 18%-of-main-component test. Require explanatory size and extent.
    components.sort(reverse=True)
    secondary=[]
    for area,x,y,X,Y in components[1:]:
        if area>=max(24,areas[0]*.045) and (X-x)/sw>=.13 and (Y-y)/sh>=.10:
            secondary.append({'area_fraction':round(area/max(1,sum(areas)),4),
                              'box':[round(x/sw,3),round(y/sh,3),round(X/sw,3),round(Y/sh,3)]})
    if secondary:issues.append('possible_inset_or_extra_subject')
    panels=alpha_panel_evidence(alpha)
    if panels:issues.append('possible_background_panels')
    fragments=sum(areas[1:])/max(1,sum(areas))
    if len(areas)>=8 and fragments>.04:issues.append('fragmented_foreground')
    return {'passed': not issues, 'issues': issues, 'size': [w,h],
            'transparent_fraction': round(clear,4), 'foreground_fraction': round(coverage,4),
            'low_alpha_fraction':round(soft,4),'visible_border_fraction':round(border_visible,4),
            'fragment_fraction':round(fragments,4),'frame_contact':frame_contact,'margins':margins,
            'bbox': list(box) if box else None, 'secondary_foreground_regions':secondary, 'panel_bands':panels, 'major_regions': sum(x>=max(16,areas[0]*.18) for x in areas),
            'requires_human_review': True,
            'anatomy_verified': False, 'style_verified': False}


def apply_draft_detail_gate(image,report):
    """Reject a very large flat colour patch in the upper silhouette of a draft.
    Conservative, not a face detector or a proof of correct anatomy. Only used
    on composition-draft output; a good score still requires art review.
    """
    from collections import Counter
    from PIL import ImageFilter
    im=image.convert("RGBA")
    box=report.get("bbox")
    if not box:return report
    x,y,X,Y=box
    head=im.crop((x,y,X,y+max(1,round((Y-y)*.24))))
    mask=head.getchannel("A").point(lambda a:255 if a>=128 else 0)
    if min(mask.size)>=5:mask=mask.filter(ImageFilter.MinFilter(5))
    count=Counter(tuple(c//16 for c in pixel[:3]) for pixel,valid in zip(head.getdata(),mask.getdata()) if valid)
    total=sum(count.values())
    dominant=max(count.values(),default=0)
    full=max(1,round(report["foreground_fraction"]*im.width*im.height))
    evidence={"upper_region_pixels":total,"dominant_color_fraction":round(dominant/max(1,total),4),
              "dominant_fraction_of_foreground":round(dominant/full,4)}
    report["draft_head_detail"]=evidence
    # Wide near-neutral bands close to the feet can survive color matting.
    # Flag rather than erase: grey clothing/props can legitimately be present.
    band_rows=[]
    width=X-x
    for offset in range(max(0,Y-round((Y-y)*.16)),Y):
        run=longest=0
        for r,g,b,a in im.crop((x,offset,X,offset+1)).getdata():
            if a>=128 and max(r,g,b)-min(r,g,b)<=32 and 195<=r+g+b<=720:
                run+=1; longest=max(longest,run)
            else:run=0
        if longest>=max(16,round(width*.45)):band_rows.append(offset)
    consecutive=max((sum(y+i in band_rows for i in range(3)) for y in band_rows),default=0)
    report["possible_ground_shadow"]={"wide_neutral_rows":len(band_rows),"minimum_width_fraction":.45}
    if consecutive>=3:
        if "possible_ground_shadow" not in report["issues"]:report["issues"].append("possible_ground_shadow")
        report["passed"]=False
    if total>=256 and dominant/total>.40 and dominant/full>.065:
        if "draft_low_head_detail" not in report["issues"]:report["issues"].append("draft_low_head_detail")
        report["passed"]=False
    return report


def apply_floor_residue_gate(image,report,*,pose=None):
    """Flag shallow pale horizontal regions near the soles of standing drafts.

    Cast-shadow candidates can be connected to a boot and survive border matte
    and the old wide-row check. Never erase footwear based on color alone.
    """
    if pose not in ("neutral","alert") or not report.get("bbox") or max(image.size)>1536:
        return report
    import numpy as np
    from ground_shadow_repair import _components
    x,y,X,Y=report["bbox"];w=X-x;h=Y-y
    start=max(y,Y-round(h*.09))
    ar=np.asarray(image.convert("RGBA").crop((x,start,X,Y))).astype(np.int16)
    rgb=ar[:,:,:3];brightness=rgb.mean(axis=2)
    pale=(ar[:,:,3]>=128)&(brightness>=165)&(brightness<=244)&((rgb.max(axis=2)-rgb.min(axis=2))<=40)
    evidence=[]
    for points in _components(pale):
        if len(points)<max(24,w*h*.002):continue
        yy,xx=points.T;pw=int(xx.max()-xx.min()+1);ph=int(yy.max()-yy.min()+1)
        if pw>=w*.28 and ph<=h*.06 and pw>=4*ph and len(points)>=pw*ph*.22:
            evidence.append({"box":[int(x+xx.min()),int(start+yy.min()),int(x+xx.max()+1),int(start+yy.max()+1)],"pixels":len(points)})
    if evidence:
        report["floor_residue_regions"]=evidence
        report["issues"]=list(dict.fromkeys(report["issues"]+["possible_pale_floor_residue"]))
        report["passed"]=False
    return report


def apply_profile_floor_gate(image,report,*,profile_id=None,pose=None):
    """Conservative paired light ornaments near dark-elf boot soles.
    A connected arch may survive both matte and neutral-shadow detection.
    Restrict to the approved dark-boot/cape design, never delete any pixels,
    and don't infer an accessory as a defect in other designs or seated poses.
    """
    if not profile_id or pose not in ("neutral","alert") or not report.get("bbox") or max(image.size)>1536:
        return report
    import numpy as np
    from ground_shadow_repair import _components
    x,y,X,Y=report["bbox"]; w=X-x; h=Y-y
    if w<60 or h<120:return report
    # Run 51046832653: most of a low-contrast blue-gray ellipse was
    # removed, but disconnected gray flecks survived well outside the
    # dark elf's boots. Detect sizeable, detached, pale peripheral pieces
    # instead of declaring a clean matte or erasing valid clothing.
    top=Y-round(h*.18)
    a=np.asarray(image.convert("RGBA").crop((x,top,X,Y))).astype(np.int16)
    fragments=[]; detached_marks=[]
    for pts in _components(a[:,:,3]>=128):
        yy,xx=pts.T
        pw=int(xx.max()-xx.min()+1);ph=int(yy.max()-yy.min()+1)
        # Thin, sparse detached marks (e.g. a generated signature) can be
        # wider than small floor flecks. Do not erase them; retain evidence.
        if (yy.min()>0 and max(80,w*h*.001)<=len(pts)<=w*h*.012
                and w*.15<=pw<=w*.35 and ph<=h*.11
                and len(pts)<=pw*ph*.24 and (xx.mean()<w*.25 or xx.mean()>w*.75)):
            rgb=a[yy,xx,:3];lum=rgb.mean(1)
            if ((lum>=90)&(lum<=245)&(np.ptp(rgb,axis=1)<=45)).mean()>=.85:
                detached_marks.append({"box":[x+int(xx.min()),top+int(yy.min()),x+int(xx.max()+1),top+int(yy.max()+1)],"pixels":len(pts)})
        if (yy.min()==0 or len(pts)<max(36,w*h*.0006) or
                pw>w*.22 or ph>h*.08 or not (xx.max()<w*.18 or xx.min()>w*.82)):
            continue
        rgb=a[yy,xx,:3];lum=rgb.mean(1)
        neutral=(lum>=150)&(lum<=245)&(np.ptp(rgb,axis=1)<=42)
        if neutral.mean()>=.90:
            fragments.append({"box":[x+int(xx.min()),top+int(yy.min()),x+int(xx.max()+1),top+int(yy.max()+1)],"pixels":len(pts)})
    if detached_marks:
        report["profile_detached_mark_regions"]=detached_marks
        report["issues"]=list(dict.fromkeys(report["issues"]+["possible_profile_detached_mark"]))
        report["passed"]=False
    if fragments:
        report["profile_shadow_fragments"]=fragments
        report["issues"]=list(dict.fromkeys(report["issues"]+["possible_profile_shadow_fragment"]))
        report["passed"]=False
    # Thin ground strokes may be coloured and attached to a boot, so the
    # old gray/shallow-component checks miss them. Require vertically
    # unsupported long runs at the foot level on two overlapping rows.
    alpha=np.asarray(image.convert("RGBA").getchannel("A"))>=128
    k=max(3,round(h*.01));previous=[];lines=[]
    for yy in range(max(y+k,Y-round(h*.12)),Y-k):
        thin=alpha[yy,x:X]&~alpha[yy-k,x:X]&~alpha[yy+k,x:X]
        edges=np.flatnonzero(np.diff(np.r_[False,thin,False]))
        runs=[(int(a+x),int(b+x)) for a,b in zip(edges[::2],edges[1::2]) if b-a>=max(24,w*.15)]
        for a,b in runs:
            for c,d in previous:
                if min(b,d)-max(a,c)>=max(18,w*.10):
                    lines.append({"box":[min(a,c),yy-1,max(b,d),yy+1]})
                    break
        previous=runs
    if lines:
        report["profile_floor_line_regions"]=lines
        report["issues"]=list(dict.fromkeys(report["issues"]+["possible_profile_floor_line"]))
        report["passed"]=False
    # Broad pale/colored contact ovals can remain attached to the soles
    # and are thicker than the thin-line detector. Look for horizontally
    # spread pixels unsupported by the silhouette just above the foot band.
    # This is a non-destructive flag, never automatic deletion of boots/capes.
    rgba=np.asarray(image.convert("RGBA").crop((x,y,X,Y))).astype(np.int16)
    solid=rgba[:,:,3]>=128
    support=solid[max(0,round(h*.83)):max(1,round(h*.89))].any(0)
    pad=max(2,round(w*.018))
    support=np.convolve(support.astype(int),np.ones(2*pad+1,dtype=int),mode="same")>0
    rows=[]
    for row in range(round(h*.90),h):
        unsupported=solid[row]&~support
        cols=np.flatnonzero(unsupported)
        if len(cols)<max(26,w*.24) or cols[-1]-cols[0]<w*.54:continue
        rgb=rgba[row,cols,:3]; med=np.median(rgb,axis=0)
        if not 105<=med.mean()<=245 or np.ptp(med)>85:continue
        if (np.max(np.abs(rgb-med),axis=1)<=23).mean()<.75:continue
        rows.append(row)
    if len(rows)>=max(3,round(h*.006)):
        report["profile_contact_oval_rows"]=[y+int(rows[0]),y+int(rows[-1])]
        report["issues"]=list(dict.fromkeys(report["issues"]+["possible_profile_contact_oval"]))
        report["passed"]=False
    if profile_id!="klyvra_dark_elf":return report
    top=Y-round(h*.23)
    a=np.asarray(image.convert("RGBA").crop((x,top,X,Y))).astype(np.int16)
    rgb=a[:,:,:3]; lum=rgb.mean(2)
    active=(a[:,:,3]>=128)&(lum>=150)&(lum<=245)&((rgb.max(2)-rgb.min(2))<=85)
    left=[]; right=[]
    for pts in _components(active):
        if len(pts)<max(48,w*h*.004):continue
        yy,xx=pts.T
        x0,x1=int(xx.min()),int(xx.max()+1); y0,y1=int(yy.min()),int(yy.max()+1)
        # A region spreading far sideways and reaching the soles. Tall pale
        # vertical boots or a narrow exposed cuff do not pass these tests.
        if x1-x0<w*.17 or y1-y0<h*.055 or top+y1<Y-h*.025:continue
        entry={"box":[x+x0,top+y0,x+x1,top+y1],"pixels":len(pts)}
        if x0<=w*.04 and x1<=w*.38:left.append(entry)
        if x1>=w*.96 and x0>=w*.62:right.append(entry)
    if left and right:
        report["profile_floor_ornament_regions"]=left+right
        report["issues"]=list(dict.fromkeys(report["issues"]+["possible_profile_floor_ornament"]))
        report["passed"]=False
    return report
