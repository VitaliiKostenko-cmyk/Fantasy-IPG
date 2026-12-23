"""Original clothed geometric composition prior for SDXL img2img.

This is a rough spatial guide, never finished art, anatomy detection, reference
likeness or a LoRA training image. The model can deviate from the guide.
"""
from PIL import Image, ImageDraw
from pose_guides import joints, HEAD_HEIGHT
from math import hypot

DRAFT_REVISION="original_clothed_fantasy_layout_v14"
DRAFT_STRENGTH=.88
DRAFT_RETRY_STRENGTH=.80
# Preserve identity-sensitive guide features, especially human faces and
# closed footwear. Explicit benchmark/user strength remains respected.
PROFILE_STRENGTH={"catfolk":.69,"rabbitfolk":.73,"witch":.73,
                  "klyvra_dark_elf":.71,"elf_blonde":.74,"guard":.73,
                  "forest_elf":.78,"noblewoman":.71,"bartender":.72}
def profile_draft_strength(profile_id,retry=False):
    value=PROFILE_STRENGTH[profile_id]
    return max(.55,value-.05) if retry else value
DRAFT_VIEWS=("front","threequarter")
DRAFT_POSES=("neutral","alert","seated")

# Original material/color guides, not reference likeness or training images.
# The generic geometry is unchanged; named profiles also add costume geometry.
PROFILE_PALETTES={
 "elf_blonde":("#bc925f","#916b47","#505738","#364027","#e1bc9f","#be967e","#d9ad61","#f3d38f","#79563d","#c18c41","#dce7ec"),
 "guard":("#485371","#303a55","#353a48","#252a36","#dfbba1","#b99080","#323950","#687292","#33313f","#bdab85","#ccd8e2"),
 "klyvra_dark_elf":("#78506e","#543751","#47354c","#362b40","#bf97b9","#9a7295","#d8c0df","#f0daed","#513b53","#d4aa58","#e0e8ec"),
 "witch":("#6e486f","#50364f","#4a4657","#363141","#e2bfae","#ba968c","#b7a0c7","#dfc7e4","#48414f","#b58c66","#f4f0e6"),
 "forest_elf":("#8b9b69","#62754e","#6e5546","#4f3e34","#debe9e","#b69675","#526345","#91a170","#544239","#cfad65","#f5eee2"),
 "noblewoman":("#8c5264","#61374b","#6e4c69","#4d354c","#e4c3a8","#c09986","#a57642","#deb578","#4b3d48","#c3aa83","#edf1ec"),
 "bartender":("#8b4a49","#6b3437","#785c4b","#524033","#e5b79b","#c18d77","#a24839","#d7774f","#544039","#cba16c","#edf1ed"),
 "rabbitfolk":("#54878b","#3b656d","#765d4b","#524136","#dec0a7","#ba9383","#c99480","#e5b39c","#4d4b50","#bb9364","#dfe9ed"),
 "catfolk":("#53535e","#383744","#4a414b","#342d37","#d9b39c","#b58b77","#633c48","#b17c82","#3b313e","#bd895e","#dfe9ed"),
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
        # Reduce the exaggerated shoulder/upper-arm silhouette of the named
        # costume guides, without changing the separate canonical joint rig.
        if profile_id is not None and profile_id!="guard":
            weight=max(0.,min(1.,(y-.90)/.28,(2.85-y)/.60))
            x*=1-.10*weight
        return (x*.76+(y-2.5)*.035,y) if view=="threequarter" else (x,y)
    p={k:project(q) for k,q in p.items()}
    # Include head, hair, hands and footwear in bounds BEFORE calculating scale.
    # Enough margin even on alert poses with wide arms. Do not crop the guide.
    minx=min(x for x,y in p.values())-.53; maxx=max(x for x,y in p.values())+.53
    miny=min(0,min(y for x,y in p.values())-.42);maxy=max(y for x,y in p.values())+.45
    if profile_id=="rabbitfolk":miny=min(miny,-.90)
    if profile_id in ("klyvra_dark_elf","catfolk","noblewoman"):miny=min(miny,-.55)
    if profile_id=="catfolk":maxx=max(maxx,1.85)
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
    # Distinct clothing silhouette behind the fixed joint rig. Opaque
    # garments, illustrated hints only, no copied character pixels.
    if profile_id=="klyvra_dark_elf":
        hem_y=3.72 if pose=="seated" else 5.16
        cape=[(-.47,1.07),(-.84,1.21),(-1.10,hem_y),(-.33,hem_y-.22),
              (.12,hem_y-.10),(.99,hem_y-.62),(.80,1.24),(.38,1.10)]
        shape(cape,shadow)
        d.line([point(project(q)) for q in cape[1:6]],fill=metal,width=max(1,round(.045*scale)))
    elif profile_id=="catfolk":
        # Tail is kept behind the coat, outside the leg silhouette.
        tail=[(.52,2.95),(1.23,3.18),(1.61,2.96),(1.74,2.63),(1.63,2.41)]
        d.line([point(project(q)) for q in tail],fill=ink,width=max(3,round(.17*scale)),joint="curve")
        d.line([point(project(q)) for q in tail],fill=hair,width=max(2,round(.12*scale)),joint="curve")
    # Legs behind tunic. Distinct tapered calves and practical short boots.
    for side in ("r","l"):
        tapered(side+"_hip",side+"_knee",.28,.19,pants,pants_dark)
        tapered(side+"_knee",side+"_ankle",.215,.125,pants,pants_dark)
        if profile_id in ("guard","klyvra_dark_elf","elf_blonde","forest_elf","noblewoman","catfolk","witch"):
            # Tall boot shaft, not an ankle shoe. Keep feet at the same rig anchors.
            a,b=side+"_knee",side+"_ankle"
            tapered(a,b,.205,.139,boot_color,shadow)
            x1,y1=xy[a]
            oval((x1,y1),.225,.09,boot_color,ink)
            if profile_id=="klyvra_dark_elf":
                x2,y2=xy[b]
                for t in (.25,.43,.61):
                    xx=x1+(x2-x1)*t;yy=y1+(y2-y1)*t
                    d.line([(xx-.07*scale,yy-.045*scale),(xx+.07*scale,yy+.045*scale)],fill=metal,width=max(1,round(.014*scale)))
                    d.line([(xx+.07*scale,yy-.045*scale),(xx-.07*scale,yy+.045*scale)],fill=metal,width=max(1,round(.014*scale)))
        x,y=xy[side+"_ankle"]
        sign=-1 if side=="r" else 1
        if view=="threequarter":sign=1
        def boot(dx,dy):return (round(x+sign*dx*scale),round(y+dy*scale))
        poly([boot(-.14,-.28),boot(.14,-.28),boot(.15,.03),
              boot(.24,.12),boot(.29,.19),boot(.28,.25),boot(.23,.30),boot(-.20,.30),boot(-.23,.22),boot(-.21,.14)],
             boot_color)
        # Dark toe-cap shading makes closed boots legible to img2img.
        if profile_id:
            poly([boot(-.19,.23),boot(.24,.23),boot(.25,.27),boot(.23,.30),boot(-.20,.30)],pants_dark,None)
            d.line([boot(.01,.08),boot(.21,.13)],fill=highlight,width=max(1,round(.016*scale)))
        d.line([boot(-.14,-.20),boot(.14,-.20)],fill=ink,width=max(1,round(.022*scale)))
        d.line([boot(-.17,.26),boot(.25,.26)],fill=ink,width=max(1,round(.03*scale)))
    # Linen sleeve material belongs beneath the vest, not burgundy armor.
    sleeve,sleeve_shadow=("#e6d8b8","#bcab90") if profile_id in ("elf_blonde","bartender") else (coat,shadow)
    # Natural upper/lower arm widths and one continuous sleeve silhouette.
    for side in ("r","l"):
        tapered(side+"_shoulder",side+"_elbow",.17 if profile_id and profile_id!="guard" else .215,.135,sleeve,sleeve_shadow)
        tapered(side+"_elbow",side+"_wrist",.145,.10,sleeve,sleeve_shadow)
        x,y=xy[side+"_wrist"]
        X,Y=xy[side+"_elbow"];length=max(1,hypot(x-X,y-Y))
        ux,uy=(x-X)/length,(y-Y)/length
        nx,ny=-uy,ux
        def hand(along,across):
            if profile_id and side=="l":across=-across
            return (round(x+(along*ux+across*nx)*scale),
                    round(y+(along*uy+across*ny)*scale))
        poly([hand(-.06,-.09),hand(.13,-.12),hand(.21,-.17),
              hand(.28,-.13),hand(.23,-.065),hand(.41,-.075),
              hand(.425,-.025),hand(.415,.075),hand(.34,.12),hand(.12,.12),
              hand(-.03,.085)],skin)
        for across in (-.025,.035,.085):
            d.line([hand(.28,across),hand(.39,across)],fill=skin_dark,
                   width=max(1,round(.012*scale)))
    # Original closed fantasy tunic: shoulder slope, waist, flared lower
    # fabric, collar, belt and an offset closure, without a copied design.
    # The seated guide keeps the lower hem clear of the projected knees.
    hem=3.18 if pose=="seated" else 3.38
    shape([(-.30,1.03),(-.55,1.15),(-.69,1.23),(-.76,1.34),(-.73,1.65),
           (-.58,2.16),(-.48,2.55),(-.94,3.00),(-.85,hem),
           (.85,hem),(.94,3.00),(.48,2.55),(.58,2.16),
           (.73,1.65),(.76,1.34),(.69,1.23),(.55,1.15),(.30,1.03)],coat)
    shape([(.46,1.48),(.73,1.65),(.58,2.16),(.48,2.55),
           (.94,3.00),(.85,hem),(.34,hem),(.24,2.93),(.30,2.31)],shadow,None)
    if profile_id:
        # Narrow offset cloth highlights and two shorter waist folds keep
        # the conditioning guide from reading as a flat paper cutout.
        shape([(-.58,1.53),(-.47,1.64),(-.43,2.14),(-.50,2.02)],highlight,None)
        shape([(-.47,2.34),(-.18,2.45),(-.43,2.50)],shadow,None)
        shape([(-.69,3.02),(-.51,2.82),(-.56,hem-.05)],shadow,None)
        shape([(-.49,1.60),(-.23,1.73),(-.42,1.87),(-.50,2.06)],shadow,None)
        shape([(.12,2.08),(.31,2.40),(.10,2.29)],highlight,None)
    # Costume-specific shapes, not only recolors. Keep these on the torso
    # and leave exposed hands visible. The seated hem does not cross knees.
    if profile_id=="guard":
        # Quilted navy gambeson and small metal pauldrons.
        for sx in (-1,1):
            shape([(sx*.35,1.16),(sx*.68,1.10),(sx*.88,1.26),(sx*.87,1.43),(sx*.71,1.58),(sx*.40,1.43)],"#b7bec7")
            shape([(sx*.43,1.39),(sx*.71,1.47),(sx*.86,1.34),(sx*.87,1.43),(sx*.71,1.58),(sx*.40,1.43)],"#8e99aa")
            d.line([point(project((sx*.42,1.20))),point(project((sx*.65,1.17))),point(project((sx*.80,1.29)))],fill="#e0e5e9",width=max(1,round(.025*scale)))
        for yy in (1.63,1.88,2.13,2.38):
            d.line([point(project((-.40,yy))),point(project((.40,yy+.10)))],fill=shadow,width=max(1,round(.016*scale)))
            d.line([point(project((.40,yy))),point(project((-.40,yy+.10)))],fill=shadow,width=max(1,round(.016*scale)))
    elif profile_id=="klyvra_dark_elf":
        # Closed bodice and gold edging across the shoulders.
        shape([(-.75,1.16),(-.18,1.23),(0,1.43),(.18,1.23),(.75,1.16),(.64,1.50),(0,1.66),(-.64,1.50)],shadow)
        d.line([point(project(q)) for q in [(-.70,1.43),(0,1.62),(.70,1.43)]],fill=metal,width=max(1,round(.04*scale)))
        oval(point(project((0,1.59))),.095,.075,metal,ink)
        for sx in (-1,1):
            d.line([point(project((sx*.44,1.69))),point(project((sx*.40,2.51)))],fill=metal,width=max(1,round(.022*scale)))
    elif profile_id in ("noblewoman","witch","bartender"):
        end=3.50 if pose=="seated" else {"noblewoman":4.72,"witch":4.52,"bartender":4.02}[profile_id]
        shape([(-.48,2.62),(-.94,end),(-.12,end-.10),(0,3.00),(.14,end-.08),(.94,end),(.48,2.62)],shadow)
        if profile_id=="bartender":
            shape([(-.46,2.69),(.46,2.69),(.58,end-.15),(-.58,end-.15)],metal)
            shape([(-.30,1.08),(0,1.34),(.30,1.08),(.23,1.85),(-.23,1.85)],sleeve)
        elif profile_id=="noblewoman":
            # Plum skirt panels are distinct from the wine jacket and have
            # explicit long folds, rather than a short peplum silhouette.
            shape([(-.48,2.70),(-.88,end),(-.21,end-.08),(-.04,3.04)],pants)
            shape([(.48,2.70),(.88,end),(.21,end-.08),(.04,3.04)],pants_dark)
            shape([(-.26,1.17),(0,1.35),(.26,1.17),(.23,1.91),(-.23,1.91)],"#e9dcc4")
            for sx in (-1,1):
                shape([(sx*.30,1.21),(sx*.50,1.42),(sx*.22,2.28),(sx*.10,1.79)],highlight)
                d.line([point(project((sx*.38,2.16))),point(project((sx*.35,2.50)))],fill=metal,width=max(1,round(.018*scale)))
        else:
            oval(point(project((0,1.60))),.085,.09,metal,ink)
    elif profile_id=="elf_blonde":
        shape([(-.58,1.37),(-.16,1.35),(0,1.65),(.16,1.35),(.58,1.37),(.46,2.50),(-.46,2.50)],"#904a3c")
    elif profile_id=="forest_elf":
        for sx in (-1,1):
            x,y=xy[("r" if sx<0 else "l")+"_wrist"]
            oval((x,y),.13,.075,metal,ink)
        shape([(-.09,1.57),(.14,1.44),(.18,1.56),(.02,1.72)],metal)
        d.line([point(project((-.05,1.64))),point(project((.12,1.49)))],fill=shadow,width=max(1,round(.019*scale)))
    elif profile_id=="rabbitfolk":
        shape([(-.20,1.11),(.20,1.11),(.20,2.47),(-.20,2.47)],"#e1cfb1")
        shape([(-.30,1.24),(.29,1.23),(.21,1.48),(-.20,1.45)],"#c27c4c")
        shape([(.16,1.41),(.31,1.49),(.30,1.89),(.13,1.81)],"#c27c4c")
    elif profile_id=="catfolk":
        shape([(-.24,1.16),(.24,1.16),(.22,2.54),(-.22,2.54)],"#70404c")
        oval(point(project((.54,1.38))),.075,.075,metal,ink)
    if profile_id=="elf_blonde":
        # Pale linen collar and rust waistcoat seams add contrast near the face.
        shape([(-.37,1.09),(-.18,1.14),(0,1.45),(-.17,1.54)],sleeve)
        shape([(.37,1.09),(.18,1.14),(0,1.45),(.17,1.54)],sleeve)
        for sx in (-1,1):
            d.line([point(project((sx*.38,1.65))),point(project((sx*.32,2.44)))],fill=metal,width=max(1,round(.021*scale)))
    # Neck and opaque raised collar overlap the shirt, not a gap.
    oval(xy["neck"],.205,.235,skin)
    shape([(-.31,1.12),(-.26,1.34),(0,1.46),(.26,1.34),(.31,1.12),
           (.13,1.23),(0,1.30),(-.13,1.23)],shadow)
    d.line([point(project((.02,1.46))),point(project((.10,2.55)))],fill=ink,
           width=max(1,round(.017*scale)))
    if profile_id=="noblewoman":
        oval(point(project((0,1.42))),.075,.075,"#f0e6ce",metal)
    belt_y=2.55
    shape([(-.51,belt_y),(.51,belt_y),(.55,belt_y+.16),(-.55,belt_y+.16)],"#655960")
    oval(point(project((.05,belt_y+.08))),.07,.065,metal,ink)
    if profile_id=="witch":
        # A separate star clasp is unmistakable against the robe, not a seam.
        from math import cos,sin,pi
        q=point(project((-.22,1.52)))
        poly([(round(q[0]+scale*(.105 if i%2==0 else .045)*cos(i*pi/5-pi/2)),
               round(q[1]+scale*(.105 if i%2==0 else .045)*sin(i*pi/5-pi/2))) for i in range(10)],metal)
    if profile_id=="klyvra_dark_elf":
        shape([(.29,2.63),(.61,2.67),(.65,3.05),(.34,3.09)],"#79563d")
        shape([(.29,2.63),(.61,2.67),(.60,2.83),(.34,2.82)],"#ab7953")
        oval(point(project((.46,2.82))),.045,.045,metal,ink)
    # Head: tapered jaw, subtle expressive facial marks, broad hair locks.
    # Face is not copied from any reference; no character likeness encoded.
    center=p["nose"][0]
    def head(dx,yy):return point((center+dx,yy))
    # Readable species and hairstyle silhouette, with ears/hair reserved
    # in framing bounds. Face marks remain a generic adult guide.
    if profile_id in ("elf_blonde","klyvra_dark_elf","forest_elf"):
        for sx in (-1,1):
            poly([head(sx*.29,.48),head(sx*.72,.42),head(sx*.47,.70)],skin,ink)
    if profile_id=="rabbitfolk":
        for sx in (-1,1):
            poly([head(sx*.13,.13),head(sx*.40,-.79),head(sx*.48,-.66),head(sx*.37,.12)],"#e9ddc8",ink)
            poly([head(sx*.23,.05),head(sx*.39,-.62),head(sx*.39,-.48),head(sx*.33,.07)],skin_dark,None)
    elif profile_id=="catfolk":
        for sx in (-1,1):
            poly([head(sx*.16,.08),head(sx*.43,-.29),head(sx*.53,.19)],hair,ink)
            poly([head(sx*.25,.06),head(sx*.42,-.17),head(sx*.45,.10)],"#bd8e98",None)
    if profile_id in ("klyvra_dark_elf","noblewoman"):
        bun_y=-.19 if profile_id=="klyvra_dark_elf" else -.055
        oval(head(.06,bun_y),.29,.27,hair,ink)
        oval(head(.015,bun_y-.07),.17,.10,highlight)
    if profile_id=="noblewoman":
        for sx in (-1,1):
            oval(head(sx*.36,.36),.21,.18,hair,ink)
            oval(head(sx*.36,.29),.11,.06,highlight)
    if profile_id=="rabbitfolk":
        for sx in (-1,1):
            poly([head(sx*.31,.22),head(sx*.45,.30),head(sx*.46,.63),
                  head(sx*.31,.78),head(sx*.36,.51)],hair,ink)
    if profile_id in ("witch","catfolk","elf_blonde","forest_elf","bartender","klyvra_dark_elf"):
        for sx in (-1,1):
            poly([head(sx*.29,.24),head(sx*.49,.38),head(sx*.44,1.20),head(sx*.23,1.12)],hair,ink)
            if profile_id in ("elf_blonde","forest_elf"):
                for yy in (.72,.90,1.08):
                    oval(head(sx*.38,yy),.08,.10,hair,ink)
    d.ellipse([head(-.47,0),head(.47,HEAD_HEIGHT)],fill=hair,outline=ink,width=max(1,round(.018*scale)))
    # Human facial plane is visibly distinct from hair and ears. Widen the
    # exposed cheek planes for the two ear-bearing human designs.
    face_width=1.09 if profile_id in ("rabbitfolk","catfolk") else 1.
    poly([head(dx*face_width,yy) for dx,yy in ((-.36,.30),(-.375,.60),(-.30,.76),(-.18,.89),
            (0,.98),(.19,.88),(.31,.75),(.36,.59),(.35,.30))],skin)
    poly([head(dx,yy) for dx,yy in ((.36,.45),(.35,.65),(.28,.78),(.19,.88),(0,.98),
            (.09,.81),(.24,.70),(.26,.56))],skin_dark,None)
    poly([head(dx,yy) for dx,yy in ((-.44,.40),(-.41,.17),(-.28,.07),(.08,.035),(.35,.13),
           (.43,.37),(.27,.29),(.12,.17),(-.06,.35),(-.20,.28),(-.34,.48))],hair)
    poly([head(dx,yy) for dx,yy in ((-.33,.17),(-.10,.10),(.10,.09),(-.07,.18),(-.27,.24))],
         highlight,None)
    shift=.065 if view=="threequarter" else 0
    iris={"elf_blonde":"#8a7948","guard":"#8996a5","klyvra_dark_elf":"#a64a80",
          "witch":"#8a699f","forest_elf":"#bd8b42","noblewoman":"#58916d",
          "bartender":"#82563c","rabbitfolk":"#568e70","catfolk":"#b98c47"}.get(profile_id,ink)
    for x in (shift-.15,shift+.15):
        poly([head(x-.115,.52),head(x-.06,.48),head(x+.065,.48),head(x+.111,.52),head(x+.075,.583),head(x,.613),head(x-.075,.58)],
             "#f5e9dc")
        if profile_id:
            oval(head(x+.008,.548),.057,.065,iris,ink)
            oval(head(x+.017,.55),.025,.039,ink)
            oval(head(x-.009,.519),.017,.016,"#fff6d9")
            d.line([head(x-.115,.52),head(x-.06,.48),head(x+.065,.48),head(x+.111,.52)],fill=ink,width=max(1,round(.026*scale)))
        else:
            oval(head(x+.012,.55),.037,.049,ink)
        d.line([head(x-.081,.465),head(x+.07,.46)],fill=ink,width=max(1,round(.022*scale)))
    d.line([head(shift,.62),head(shift-.035,.70),head(shift+.013,.71)],fill=skin_dark,
           width=max(1,round(.018*scale)))
    d.line([head(shift-.075,.80),head(shift+.06,.79)],fill=ink,width=max(1,round(.018*scale)))
    if profile_id:
        # Small warm face accents, distinct nose bridge and lip plane.
        poly([head(shift-.23,.60),head(shift-.13,.61),head(shift-.17,.64)],highlight,None)
        d.line([head(shift-.02,.67),head(shift+.012,.675)],fill=highlight,width=max(1,round(.018*scale)))
        oval(head(shift-.19,.66),.055,.022,skin_dark)
        oval(head(shift+.15,.66),.050,.021,skin_dark)
        d.line([head(shift+.006,.62),head(shift+.021,.68)],fill=skin_dark,width=max(1,round(.016*scale)))
        d.line([head(shift-.042,.825),head(shift+.045,.823)],fill=skin_dark,width=max(1,round(.015*scale)))
    if profile_id=="klyvra_dark_elf":
        for sx in (-1,1):
            oval(head(sx*.40,.72),.053,.081,metal,ink)
            oval(head(sx*.40,.72),.025,.047,skin_dark)
    return im
