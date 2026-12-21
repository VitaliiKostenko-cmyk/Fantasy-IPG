"""Conservative frame evidence. Geometric heuristics only, not anatomy detection."""
from statistics import median
from PIL import Image

def _longest(bits):
    longest=run=0
    for bit in bits:
        run=run+1 if bit else 0
        longest=max(longest,run)
    return longest

def raw_edge_evidence(image):
    """Detect a foreground-like run on an otherwise uniform individual edge.

    Different top/bottom background colours are allowed (e.g. a gradient).
    Positive evidence is a warning: do not let a later matte erase it.
    """
    im=image.convert("RGBA")
    if im.getchannel("A").getextrema()!=(255,255):
        return {}
    rgb=im.convert("RGB")
    w,h=rgb.size
    if min(w,h)<32:return {}
    px=rgb.load()
    edges={"top":[px[x,0] for x in range(w)],"bottom":[px[x,h-1] for x in range(w)],
           "left":[px[0,y] for y in range(h)],"right":[px[w-1,y] for y in range(h)]}
    evidence={}
    for name,values in edges.items():
        bg=tuple(median(p[c] for p in values) for c in range(3))
        dist=[max(abs(a-b) for a,b in zip(p,bg)) for p in values]
        uniform=sum(x<=25 for x in dist)/len(dist)
        run=_longest(x>=48 for x in dist)/len(dist)
        # A few noisy pixels and a wholly varying edge are not positive evidence.
        if uniform>=.63 and run>=.025:
            evidence[name]={"uniform_fraction":round(uniform,4),"contrast_run_fraction":round(run,4)}
    return evidence

def alpha_panel_evidence(alpha):
    """Look for near-solid rectangular bands at the outer sides of an alpha mask.

    A long, wide, rectilinear run outside the middle 60% is unlike a normal
    isolated human silhouette. Reject candidates for review instead of erasing it.
    Narrow staffs or detached small accessories do not trigger this test.
    """
    w,h=alpha.size
    if min(w,h)<32:return []
    # Fixed-size analysis ensures resolution-independent thresholds.
    m=alpha.resize((100,150),Image.Resampling.NEAREST).point(lambda v:255 if v>=128 else 0)
    px=m.load(); bands=[]
    for label,xrange in (("left",range(0,20)),("right",range(80,100))):
        columns=[]
        for x in xrange:
            # nearly uninterrupted vertical run over 70% of the frame
            columns.append(_longest(px[x,y]>0 for y in range(150))>=105)
        if _longest(columns)>=8:bands.append(label)
    # Horizontal strips spanning most of canvas, close to the top or bottom.
    for label,yrange in (("top",range(0,23)),("bottom",range(127,150))):
        rows=[_longest(px[x,y]>0 for x in range(100))>=75 for y in yrange]
        if _longest(rows)>=8:bands.append(label)
    return bands
