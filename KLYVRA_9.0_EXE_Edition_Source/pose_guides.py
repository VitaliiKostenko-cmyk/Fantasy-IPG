"""Original 2D proportion rig and OpenPose-style ControlNet conditioning maps.

These are projected guide joints, not detections or an anatomical reconstruction.
"""
import argparse
import json
from math import cos, sin, radians, hypot
from pathlib import Path
from PIL import Image, ImageDraw

POSE_MODEL = "xinsir/controlnet-openpose-sdxl-1.0"
# COCO body-18 order, left/right refer to the subject.
NAMES = ("nose","neck","r_shoulder","r_elbow","r_wrist","l_shoulder","l_elbow","l_wrist",
         "r_hip","r_knee","r_ankle","l_hip","l_knee","l_ankle","r_eye","l_eye","r_ear","l_ear")
LINKS = ((1,2),(1,5),(2,3),(3,4),(5,6),(6,7),(1,8),(8,9),(9,10),(1,11),(11,12),(12,13),
         (1,0),(0,14),(14,16),(0,15),(15,17))
COLORS = ((255,0,0),(255,85,0),(255,170,0),(255,255,0),(170,255,0),(85,255,0),
          (0,255,0),(0,255,85),(0,255,170),(0,255,255),(0,170,255),(0,85,255),
          (0,0,255),(85,0,255),(170,0,255),(255,0,255),(255,0,170))
# Angles measured from downwards vertical; the same segment lengths are used for every pose.
POSES = {
    "neutral": (-14, -6, 14, 6, -5, 3, 5, -3),
    "alert": (-58, -120, 53, 118, -29, -8, 27, 6),
    "seated": (-20, -60, 24, 65, -76, 0, 76, 0),
}
# Compact adult fantasy illustration: shorter legs relative to a readable
# adult face. One fixed rig for all poses; not a child/chibi body.
LENGTHS = {"upper_arm":1.17,"forearm":1.05,"thigh":1.38,"shin":1.34}
PROPORTION_REVISION = "compact_adult_fantasy_v1"
HEAD_TOP = .02
HEAD_HEIGHT = .96


def joints(pose):
    if pose not in POSES:
        raise ValueError("Unknown pose")
    a,b,c,d,e,f,g,h = POSES[pose]
    p = {"nose":(0,0.64),"neck":(0,1.12),"r_shoulder":(-.78,1.23),
         "l_shoulder":(.78,1.23),"r_hip":(-.54,3.02),"l_hip":(.54,3.02),
         "r_eye":(-.19,.49),"l_eye":(.19,.49),"r_ear":(-.42,.58),"l_ear":(.42,.58)}
    def advance(parent,length,angle):
        x,y=p[parent]; a=radians(angle); return (x+length*sin(a),y+length*cos(a))
    for side,upper,lower,thigh,shin in (("r",a,b,e,f),("l",c,d,g,h)):
        p[side+"_elbow"]=advance(side+"_shoulder",LENGTHS["upper_arm"],upper)
        p[side+"_wrist"]=advance(side+"_elbow",LENGTHS["forearm"],lower)
        p[side+"_knee"]=advance(side+"_hip",LENGTHS["thigh"],thigh)
        p[side+"_ankle"]=advance(side+"_knee",LENGTHS["shin"],shin)
    return p


def bone_lengths(points):
    return {f"{side}_{bone}": round(hypot(points[side+"_"+start][0]-points[side+"_"+end][0],
                                         points[side+"_"+start][1]-points[side+"_"+end][1]),5)
            for side in ("r","l") for bone,start,end in
            (("upper_arm","shoulder","elbow"),("forearm","elbow","wrist"),("thigh","hip","knee"),("shin","knee","ankle"))}


def draw_guide(pose,size=(768,1152)):
    w,h=size
    if min(w,h)<256 or max(w,h)>1536 or w%64 or h%64:
        raise ValueError("Guide size must be 256–1536, multiples of 64")
    p=joints(pose)
    if pose == "seated":
        # Frontal projection of bent thighs: foreshorten toward the viewer,
        # reduce lateral spread and move the entire lower-leg segment with the
        # projected knee. The source rig retains its original bone lengths.
        for side in ("r","l"):
            hip=p[side+"_hip"]; knee=p[side+"_knee"]; ankle=p[side+"_ankle"]
            projected=(hip[0]+(knee[0]-hip[0])*.30, hip[1]+.58)
            p[side+"_knee"]=projected
            p[side+"_ankle"]=(projected[0]+ankle[0]-knee[0],projected[1]+ankle[1]-knee[1])
    # Stable scale across poses, not auto-fit by each pose's bounds.
    scale=min(w/6.6,h/7.5)
    xy={k:(round(w/2+x*scale),round(h*.06+y*scale)) for k,(x,y) in p.items()}
    if any(not 0<=x<w or not 0<=y<h for x,y in xy.values()):
        raise ValueError("Guide coordinates outside canvas")
    im=Image.new("RGB",size,"black"); d=ImageDraw.Draw(im)
    width=max(3,round(scale*.085)); radius=max(3,round(scale*.045))
    for i,(a,b) in enumerate(LINKS):
        d.line([xy[NAMES[a]],xy[NAMES[b]]],fill=COLORS[i],width=width)
    for i,k in enumerate(NAMES):
        x,y=xy[k]; d.ellipse((x-radius,y-radius,x+radius,y+radius),fill=COLORS[i%len(COLORS)])
    return im


def prepare(output, prompt, identity=None, lora=None, size=(768,1152), seed=42, compare_lora=False):
    """Create local benchmark manifest and guide maps; no inference or training here."""
    from local_engine import open_image
    if compare_lora and lora is None: raise ValueError("LoRA comparison requires local adapter weights")
    if not prompt.strip(): raise ValueError("Original character prompt required")
    if identity is not None: ref=open_image(identity)
    if lora is not None:
        lora=Path(lora).resolve()
        if not lora.is_file() or lora.suffix.lower()!=".safetensors": raise ValueError("Expected local LoRA weights")
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    if identity is not None: ref.save(output/"identity.png")
    config={"family":"sdxl","control_model":POSE_MODEL}
    if lora is not None and not compare_lora: config["lora"]=str(lora)
    cases=[]
    for pose in POSES:
        name=pose+".png";draw_guide(pose,size).save(output/name)
        opts={"control":name,"size":list(size),"steps":30}
        if identity is not None: opts["identity"]="identity.png"
        cases.append({"id":pose,"prompt":"Full body, "+pose+" pose, "+prompt+", opaque outfit, original character",
                      "seeds":[seed],"options":opts})
    profiles=[{"id":"sdxl_pose","config":config}]
    if compare_lora:
        profiles=[{"id":"sdxl_baseline","config":config}]+[
            {"id":f"sdxl_lora_{int(scale*100)}","config":config|{"lora":str(lora),"lora_scale":scale}}
            for scale in (.5,.8,1.)]
    manifest={"profiles":profiles,"cases":cases}
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    (output/"rig.json").write_text(json.dumps({"units":"relative head-height units","proportion_revision":PROPORTION_REVISION,"poses":{p:joints(p) for p in POSES},
                                              "bone_lengths":bone_lengths(joints("neutral"))},indent=2),encoding="utf-8")
    return output/"manifest.json"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--prompt",required=True)
    parser.add_argument("--identity",help="Original authorized character reference")
    parser.add_argument("--lora")
    parser.add_argument("--compare-lora",action="store_true")
    args=parser.parse_args()
    print(prepare(args.output,args.prompt,args.identity,args.lora,compare_lora=args.compare_lora))
