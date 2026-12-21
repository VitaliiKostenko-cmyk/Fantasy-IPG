"""Original clothed geometric composition prior for SDXL img2img.

This is a rough spatial guide, never finished art, anatomy detection, reference
likeness or a LoRA training image. The model can deviate from the guide.
"""
from PIL import Image, ImageDraw
from pose_guides import joints, HEAD_HEIGHT
from math import hypot

DRAFT_REVISION="original_clothed_fantasy_layout_v6"
DRAFT_STRENGTH=.88
DRAFT_RETRY_STRENGTH=.80
DRAFT_VIEWS=("front","threequarter")
DRAFT_POSES=("neutral","alert","seated")

def make_draft(size, view="front", pose="neutral", *, wide_margin=False):
    w,h=size
    if any(type(v) is not int or v<64 or v>1536 or v%64 for v in size) or h<w:
        raise ValueError("Composition draft needs a portrait canvas of 64–1536 pixels, multiples of 64")
    if view not in DRAFT_VIEWS or pose not in DRAFT_POSES:
        raise ValueError("Composition draft supports front/threequarter and neutral/alert/seated poses")
    p=joints(pose)
    if pose=="seated":
        for side in ("r","l"):
            hip=p[side+"_hip"];knee=p[side+"_knee"];ankle=p[side+"_ankle"]
            q=(hip[0]+(knee[0]-hip[0])*.30,hip[1]+.58)
            p[side+"_knee"]=q;p[side+"_ankle"]=(q[0]+ankle[0]-knee[0],q[1]+ankle[1]-knee[1])
    # The original alert rig already bends its elbows. Avoid separately
    # compressing knees, wrists and ankles: that distorted projected lengths.
    # A mild 3/4 projection is an illustration guide, not a 3D mesh.
    def project(q):
        x,y=q
        return (x*.76+(y-2.5)*.035,y) if view=="threequarter" else q
    p={k:project(q) for k,q in p.items()}
    # Include head, hair, hands and footwear in bounds BEFORE calculating scale.
    # Enough margin even on alert poses with wide arms. Do not crop the guide.
    minx=min(x for x,y in p.values())-.53; maxx=max(x for x,y in p.values())+.53
    miny=min(0,min(y for x,y in p.values())-.42);maxy=max(y for x,y in p.values())+.45
    if type(wide_margin) is not bool:raise ValueError("wide_margin must be boolean")
    width_budget,height_budget=(.75,.78) if wide_margin else (.80,.86)
    scale=min(w*width_budget/(maxx-minx),h*height_budget/(maxy-miny))
    cx=(minx+maxx)/2;cy=(miny+maxy)/2
    def point(q):return (round(w/2+(q[0]-cx)*scale),round(h/2+(q[1]-cy)*scale))
    xy={k:point(q) for k,q in p.items()}
    im=Image.new("RGB",size,"white");d=ImageDraw.Draw(im)
    # Softly tapered, anatomically readable silhouettes instead of a
    # cylindrical mannequin. Neutral palette is deliberately NOT an identity
    # or a particular garment colour specification.
    ink="#514850";coat="#a69c98";shadow="#827779";pants="#585761"
    pants_dark="#41414b";skin="#dec9b5";skin_dark="#bfa38f";hair="#776c70"
    def poly(points,fill,outline=ink):
        d.polygon(points,fill=fill,outline=outline,width=max(1,round(.014*scale)))
    def shape(coords,fill,outline=ink):
        poly([point(project(q)) for q in coords],fill,outline)
    def oval(q,rx,ry,fill,outline=None):
        x,y=q
        d.ellipse((round(x-rx*scale),round(y-ry*scale),round(x+rx*scale),round(y+ry*scale)),
                  fill=fill,outline=outline,width=max(1,round(.014*scale)))
    def tapered(a,b,ra,rb,color,shade):
        # Rounded ends and a narrow side shadow; no concentric joint circles.
        x,y=xy[a];X,Y=xy[b];length=max(1,hypot(X-x,Y-y))
        nx,ny=-(Y-y)/length,(X-x)/length
        def offset(px,py,r):
            return (round(px+nx*r*scale),round(py+ny*r*scale))
        A=offset(x,y,ra); B=offset(X,Y,rb)
        C=offset(X,Y,-rb);D=offset(x,y,-ra)
        oval((x,y),ra,ra,color);oval((X,Y),rb,rb,color)
        poly([A,B,C,D],color,None)
        d.line([A,B],fill=ink,width=max(1,round(.014*scale)))
        d.line([C,D],fill=ink,width=max(1,round(.014*scale)))
        poly([offset(x,y,ra*.45),offset(X,Y,rb*.48),B,A],shade,None)
        # Blend the seam at the parent into the same solid colour.
        oval((x,y),ra*.74,ra*.74,color)
    # Legs behind tunic. Distinct tapered calves and practical short boots.
    for side in ("r","l"):
        tapered(side+"_hip",side+"_knee",.28,.19,pants,pants_dark)
        tapered(side+"_knee",side+"_ankle",.215,.125,pants,pants_dark)
        x,y=xy[side+"_ankle"]
        sign=-1 if side=="r" else 1
        if view=="threequarter":sign=1
        def boot(dx,dy):return (round(x+sign*dx*scale),round(y+dy*scale))
        poly([boot(-.14,-.28),boot(.14,-.28),boot(.15,.03),
              boot(.34,.16),boot(.36,.28),boot(.27,.34),boot(-.20,.34),boot(-.21,.14)],
             "#8d7060")
        d.line([boot(-.14,-.20),boot(.14,-.20)],fill=ink,width=max(1,round(.022*scale)))
        d.line([boot(-.17,.26),boot(.32,.26)],fill=ink,width=max(1,round(.03*scale)))
    # Natural upper/lower arm widths and one continuous sleeve silhouette.
    for side in ("r","l"):
        tapered(side+"_shoulder",side+"_elbow",.215,.135,coat,shadow)
        tapered(side+"_elbow",side+"_wrist",.145,.10,coat,shadow)
        x,y=xy[side+"_wrist"]
        X,Y=xy[side+"_elbow"];length=max(1,hypot(x-X,y-Y))
        ux,uy=(x-X)/length,(y-Y)/length
        nx,ny=-uy,ux
        def hand(along,across):
            return (round(x+(along*ux+across*nx)*scale),
                    round(y+(along*uy+across*ny)*scale))
        poly([hand(-.06,-.09),hand(.13,-.12),hand(.21,-.17),
              hand(.28,-.13),hand(.23,-.065),hand(.41,-.075),
              hand(.45,-.025),hand(.43,.075),hand(.34,.12),hand(.12,.12),
              hand(-.03,.085)],skin)
        for across in (-.025,.035,.085):
            d.line([hand(.28,across),hand(.39,across)],fill=skin_dark,
                   width=max(1,round(.012*scale)))
    # Original closed fantasy tunic: shoulder slope, waist, flared lower
    # fabric, collar, belt and an offset closure, without a copied design.
    # The seated guide keeps the lower hem clear of the projected knees.
    hem=3.18 if pose=="seated" else 3.38
    shape([(-.30,1.03),(-.67,1.16),(-.83,1.32),(-.73,1.65),
           (-.58,2.16),(-.48,2.55),(-.94,3.00),(-.85,hem),
           (.85,hem),(.94,3.00),(.48,2.55),(.58,2.16),
           (.73,1.65),(.83,1.32),(.67,1.16),(.30,1.03)],coat)
    shape([(.46,1.48),(.73,1.65),(.58,2.16),(.48,2.55),
           (.94,3.00),(.85,hem),(.34,hem),(.24,2.93),(.30,2.31)],shadow,None)
    # Neck and opaque raised collar overlap the shirt, not a gap.
    oval(xy["neck"],.205,.235,skin)
    shape([(-.31,1.12),(-.26,1.34),(0,1.46),(.26,1.34),(.31,1.12),
           (.13,1.23),(0,1.30),(-.13,1.23)],shadow)
    d.line([point(project((.02,1.46))),point(project((.10,2.55)))],fill=ink,
           width=max(1,round(.017*scale)))
    belt_y=2.55
    shape([(-.51,belt_y),(.51,belt_y),(.55,belt_y+.16),(-.55,belt_y+.16)],"#655960")
    oval(point(project((.05,belt_y+.08))),.07,.065,"#c0a98a",ink)
    # Head: tapered jaw, subtle expressive facial marks, broad hair locks.
    # Face is not copied from any reference; no character likeness encoded.
    center=p["nose"][0]
    def head(dx,yy):return point((center+dx,yy))
    d.ellipse([head(-.47,0),head(.47,HEAD_HEIGHT)],fill=hair,outline=ink,width=max(1,round(.018*scale)))
    poly([head(dx,yy) for dx,yy in ((-.36,.30),(-.375,.60),(-.30,.76),(-.18,.89),
            (0,.98),(.19,.88),(.31,.75),(.36,.59),(.35,.30))],skin)
    poly([head(dx,yy) for dx,yy in ((.36,.45),(.35,.65),(.28,.78),(.19,.88),(0,.98),
            (.09,.81),(.24,.70),(.26,.56))],skin_dark,None)
    poly([head(dx,yy) for dx,yy in ((-.44,.40),(-.41,.17),(-.28,.07),(.08,.035),(.35,.13),
           (.43,.37),(.27,.29),(.12,.17),(-.06,.35),(-.20,.28),(-.34,.48))],hair)
    poly([head(dx,yy) for dx,yy in ((-.33,.17),(-.10,.10),(.10,.09),(-.07,.18),(-.27,.24))],
         "#a3999b",None)
    shift=.065 if view=="threequarter" else 0
    for x in (shift-.15,shift+.15):
        poly([head(x-.10,.49),head(x+.09,.49),head(x+.09,.57),head(x,.61),head(x-.09,.57)],
             "#f5e9dc")
        oval(head(x+.012,.55),.037,.049,ink)
        d.line([head(x-.081,.465),head(x+.07,.46)],fill=ink,width=max(1,round(.022*scale)))
    d.line([head(shift,.62),head(shift-.035,.70),head(shift+.013,.71)],fill=skin_dark,
           width=max(1,round(.018*scale)))
    d.line([head(shift-.075,.80),head(shift+.06,.79)],fill=ink,width=max(1,round(.018*scale)))
    return im
