"""Original clothed geometric composition prior for SDXL img2img.

This is a rough spatial guide, never finished art, anatomy detection, reference
likeness or a LoRA training image. The model can deviate from the guide.
"""
from PIL import Image, ImageDraw
from pose_guides import joints, HEAD_HEIGHT
from math import hypot

DRAFT_REVISION="original_clothed_fantasy_layout_v7"
DRAFT_STRENGTH=.88
DRAFT_RETRY_STRENGTH=.80
DRAFT_VIEWS=("front","threequarter")
DRAFT_POSES=("neutral","alert","seated")

# Original material/color guides, not reference likeness or training images.
# The generic geometry is unchanged; these are only spatial color hints.
PROFILE_PALETTES={
 "elf_blonde":("#bc925f","#916b47","#505738","#364027","#e1bc9f","#be967e","#d9ad61","#f3d38f","#79563d","#c18c41","#f8f1e7"),
 "guard":("#485371","#303a55","#353a48","#252a36","#dfbba1","#b99080","#323950","#687292","#33313f","#bdab85","#f2efe7"),
 "klyvra_dark_elf":("#78506e","#543751","#47354c","#362b40","#bf97b9","#9a7295","#d8c0df","#f0daed","#513b53","#d4aa58","#e0e8ec"),
 "witch":("#6e486f","#50364f","#4a4657","#363141","#e2bfae","#ba968c","#b7a0c7","#dfc7e4","#48414f","#b58c66","#f4f0e6"),
 "forest_elf":("#8b9b69","#62754e","#6e5546","#4f3e34","#debe9e","#b69675","#526345","#91a170","#544239","#cfad65","#f5eee2"),
 "noblewoman":("#8c5264","#61374b","#6e4c69","#4d354c","#e4c3a8","#c09986","#a57642","#deb578","#4b3d48","#c3aa83","#edf1ec"),
 "bartender":("#8b4a49","#6b3437","#785c4b","#524033","#e5b79b","#c18d77","#a24839","#d7774f","#544039","#cba16c","#edf1ed"),
 "rabbitfolk":("#54878b","#3b656d","#765d4b","#524136","#dec0a7","#ba9383","#c99480","#e5b39c","#4d4b50","#bb9364","#f6eee7"),
 "catfolk":("#53535e","#383744","#4a414b","#342d37","#d5ab93","#ad8272","#4d3040","#966478","#3b313e","#bd895e","#f3ede6"),
}

def make_draft(size, view="front", pose="neutral", *, wide_margin=False,profile_id=None):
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
    bg="white";boot_color="#8d7060";highlight="#a3999b";metal="#c0a98a"
    if profile_id is not None and profile_id not in PROFILE_PALETTES:raise ValueError("Unknown profile palette")
    # Softly tapered, anatomically readable silhouettes instead of a
    # cylindrical mannequin. Neutral palette is deliberately NOT an identity
    # or a particular garment colour specification.
    ink="#514850";coat="#a69c98";shadow="#827779";pants="#585761"
    pants_dark="#41414b";skin="#dec9b5";skin_dark="#bfa38f";hair="#776c70"
    if profile_id is not None:
        coat,shadow,pants,pants_dark,skin,skin_dark,hair,highlight,boot_color,metal,bg=PROFILE_PALETTES[profile_id]
    im=Image.new("RGB",size,bg);d=ImageDraw.Draw(im)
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
             boot_color)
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
    oval(point(project((.05,belt_y+.08))),.07,.065,metal,ink)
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
         highlight,None)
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
