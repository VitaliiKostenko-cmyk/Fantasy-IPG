"""Explicit sprite selection and baseline alignment; no generative reconstruction."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image
from local_engine import open_image
from sprite_quality import inspect_sprite
from sprite_matte import significant_components, looks_like_filled_panel


def align_sprite(source, *, crop=None, canvas=(640,960), margin=32, baseline=912):
    im=open_image(source)
    w,h=im.size
    if im.getchannel("A").getextrema()==(255,255):
        raise ValueError("Transparent candidate required")
    if crop is not None:
        if len(crop)!=4 or any(type(v) is not int for v in crop):
            raise ValueError("Crop must contain four integer coordinates")
        x0,y0,x1,y1=crop
        if not (0<=x0<x1<=w and 0<=y0<y1<=h):raise ValueError("Crop outside source")
        im=im.crop(crop)
    alpha=im.getchannel("A")
    box=alpha.getbbox()
    if not box:raise ValueError("No visible foreground")
    if box[0]==0 or box[1]==0 or box[2]==im.width or box[3]==im.height:
        raise ValueError("Foreground touches selection boundary; do not hide a possibly cropped sprite")
    if looks_like_filled_panel(alpha):
        raise ValueError("Possible framed scene; use an explicit subject mask or regenerate")
    if significant_components(alpha)!=1:
        raise ValueError("Expected one substantial connected foreground region; inspect and select manually")
    if len(canvas)!=2 or any(type(v) is not int or not 64<=v<=4096 for v in canvas):
        raise ValueError("Invalid canvas")
    cw,ch=canvas
    if type(margin) is not int or type(baseline) is not int or not 0<margin<min(cw,ch)//2 or not margin<baseline<=ch-margin:
        raise ValueError("Invalid margin or baseline")
    cropped=im.crop(box)
    # Preserve source aspect ratio and use a consistent bottom anchor.
    scale=min((cw-2*margin)/cropped.width,(baseline-margin)/cropped.height)
    nw,nh=max(1,round(cropped.width*scale)),max(1,round(cropped.height*scale))
    resized=cropped.resize((nw,nh),Image.Resampling.LANCZOS)
    x,y=(cw-nw)//2,baseline-nh
    out=Image.new("RGBA",canvas)
    out.alpha_composite(resized,(x,y))
    report=inspect_sprite(out)
    report.update(source_crop=list(crop) if crop is not None else None,
                  source_foreground_box=list(box),placement=[x,y,x+nw,y+nh],
                  scale=round(scale,6),baseline=baseline,
                  note="Explicit selection and resampling only; not anatomy repair or newly generated artwork.")
    return out,report


def save_layout(source,output,**options):
    src=Path(source).resolve();out=Path(output).resolve()
    report_path=out.with_suffix(".layout.json")
    if src==out or out.suffix.lower()!=".png" or out.exists() or report_path.exists():
        raise ValueError("New separate PNG and report required")
    image,report=align_sprite(src,**options)
    report["source_sha256"]=hashlib.sha256(src.read_bytes()).hexdigest()
    with out.open("xb") as f:image.save(f,format="PNG")
    report["candidate_sha256"]=hashlib.sha256(out.read_bytes()).hexdigest()
    with report_path.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source");p.add_argument("output")
    p.add_argument("--crop",nargs=4,type=int)
    p.add_argument("--canvas",nargs=2,type=int,default=(640,960))
    p.add_argument("--margin",type=int,default=32);p.add_argument("--baseline",type=int,default=912)
    a=p.parse_args()
    print(json.dumps(save_layout(a.source,a.output,crop=a.crop,canvas=tuple(a.canvas),
                                 margin=a.margin,baseline=a.baseline),indent=2))
