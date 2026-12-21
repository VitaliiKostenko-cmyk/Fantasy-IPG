"""Original clothed geometric composition prior for SDXL img2img.

This is a rough spatial guide, never finished art, anatomy detection, reference
likeness or a LoRA training image. The model can deviate from the guide.
"""
from PIL import Image, ImageDraw
from pose_guides import joints, HEAD_HEIGHT

DRAFT_REVISION="original_clothed_fantasy_layout_v4"
DRAFT_STRENGTH=.88
DRAFT_VIEWS=("front","threequarter")
DRAFT_POSES=("neutral","alert","seated")

def make_draft(size, view="front", pose="neutral"):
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
    if pose=="alert":
        # Bring hands and feet toward the body so a wide stance does not force
        # the entire character to shrink on a portrait canvas.
        for side in ("r","l"):
            for joint_name, factor in (("elbow",.85),("wrist",.72),("knee",.86),("ankle",.82)):
                key=side+"_"+joint_name;x,y=p[key];p[key]=(x*factor,y)
    # Mild 3/4 projection, not a true 3D anatomical mesh.
    if view=="threequarter":
        p={k:(x*.76+(y-2.5)*.035,y) for k,(x,y) in p.items()}
    # Include head, hair, hands and footwear in bounds BEFORE calculating scale.
    # Enough margin even on alert poses with wide arms. Do not crop the guide.
    minx=min(x for x,y in p.values())-.47; maxx=max(x for x,y in p.values())+.47
    miny=min(0,min(y for x,y in p.values())-.42);maxy=max(y for x,y in p.values())+.45
    scale=min(w*.80/(maxx-minx),h*.86/(maxy-miny))
    cx=(minx+maxx)/2;cy=(miny+maxy)/2
    def point(q):return (round(w/2+(q[0]-cx)*scale),round(h/2+(q[1]-cy)*scale))
    xy={k:point(q) for k,q in p.items()}
    im=Image.new("RGB",size,"white");d=ImageDraw.Draw(im)
    # Flat neutral colour masses suggest a covered costume; no copied design.
    ink="#534e58"; coat="#a2a8b0"; shadow="#777e89"; pants="#8b919a"; skin="#dec9b5"; hair="#777077"
    def joint(q,r,fill):
        x,y=q;rr=max(1,round(r*scale));d.ellipse((x-rr,y-rr,x+rr,y+rr),fill=fill)
    def limb(a,b,r,color):
        x,y=xy[a],xy[b];ww=max(1,round(r*scale*2))
        d.line([x,y],fill=ink,width=ww+max(1,round(.025*scale)))
        joint(x,r+.012,ink);joint(y,r+.012,ink)
        d.line([x,y],fill=color,width=ww);joint(x,r,color);joint(y,r,color)
    # Trousers and boots, layered behind opaque tunic.
    for side in ("r","l"):
        limb(side+"_hip",side+"_knee",.25,pants)
        limb(side+"_knee",side+"_ankle",.19,shadow)
        x,y=xy[side+"_ankle"];end=(x+round((.15 if side=="l" else -.15)*scale),y+round(.20*scale))
        d.line((x,y,*end),fill=ink,width=max(2,round(.40*scale)));joint(end,.19,ink)
    # Covered sleeves, hands, tunic. The geometry intentionally remains simple.
    for side in ("r","l"):
        limb(side+"_shoulder",side+"_elbow",.20,coat)
        limb(side+"_elbow",side+"_wrist",.15,shadow)
        joint(xy[side+"_wrist"],.13,skin)
    d.polygon([xy["r_shoulder"],xy["l_shoulder"],point((p["l_hip"][0]+.22,p["l_hip"][1]+.27)),
               point((p["r_hip"][0]-.22,p["r_hip"][1]+.27))],fill=coat,outline=ink)
    # Readable fantasy tunic / waist belt cues, no copied garment design.
    belt_y=2.78
    belt_left=point((-.68,belt_y)); belt_right=point((.68,belt_y+.11))
    d.rectangle([belt_left,belt_right], fill=shadow, outline=ink)
    buckle=point((0,belt_y+.055));joint(buckle,.075,"#b6a287")
    # Neutral head/neck. No facial identity is encoded.
    joint(xy["neck"],.20,skin)
    head=point((p["nose"][0],.50))
    # Slightly larger head, with a readable jaw rather than a second
    # featureless sphere. The guide is still a simple original spatial prior.
    d.ellipse([point((p["nose"][0]-.47,0)),point((p["nose"][0]+.47,HEAD_HEIGHT))],fill=hair)
    d.polygon([point((p["nose"][0]+dx,yy)) for dx,yy in
               ((-.34,.37),(-.35,.67),(-.23,.86),(0,.96),(.23,.86),(.35,.67),(.34,.37))],
              fill=skin,outline=ink)
    # Minimal readable facial landmarks (not an identity or final illustration).
    # The previous unmarked face became a blank mask in actual SDXL output.
    shift=.07 if view=="threequarter" else 0
    nose=p["nose"][0]+shift
    for x in (nose-.15,nose+.15):
        a=point((x-.075,.55));b=point((x+.075,.55))
        d.line([a,b],fill=ink,width=max(1,round(.023*scale)))
        joint(point((x,.59)),.033,ink)
    d.line([point((nose,.64)),point((nose-.035,.70)),point((nose+.018,.71))],fill="#aa9587",width=max(1,round(.015*scale)))
    d.line([point((nose-.075,.79)),point((nose+.075,.79))],fill=ink,width=max(1,round(.018*scale)))
    return im
