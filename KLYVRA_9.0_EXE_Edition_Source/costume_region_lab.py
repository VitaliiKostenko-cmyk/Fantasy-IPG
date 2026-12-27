"""Two isolated original-clothed character refinements, plus a new roster candidate.
No art or training approval is inferred; original source alpha stays immutable.
"""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageStat
from costume_detail_lab import source, sha, CONTROL_HASH

# Coordinates are registered to the exact public original, not to other art.
REGIONS = {
    "face": {
        "box": (416,168,672,424), "size": (640,640),
        "polygon": [(484,221),(532,197),(589,201),(624,228),(624,286),(603,326),(570,354),(522,342),(490,312),(474,269)],
        "strength": .46, "steps": 36, "seed": 137,
        "prompt": "close portrait of an adult dark elf woman, red almond eyes with sharp dark eyeliner, defined brows, refined nose and jaw, natural asymmetric three-quarter facial perspective, warm brown complexion, silver lilac hair, gold jewelry, fine tapered ink contour, clean flat cel shading, subtle warm shadow, coherent eyes",
        "negative": "different identity, differently colored eyes, extra eyes, extra fingers, distorted pupils, warped face, doll face, blurry, photographic, lipstick",
    },
    "costume": {
        "box": (384,320,704,736), "size": (512,640),
        "polygon": [(444,366),(554,341),(621,365),(658,438),(640,504),(622,565),(644,614),(611,645),(538,625),(483,618),(452,580),(426,518),(418,449)],
        "strength": .41, "steps": 36, "seed": 137,
        "prompt": "closed plum purple medieval fantasy jacket on original adult elf adventurer, fitted tailored fabric with natural folds, delicate crisp gold embroidery on sleeve cuffs, narrow gold piping and original geometric fastenings, precise fine ink, clean two-tone graphic cel shading, matte woven cloth, subtle secondary shadow, preserve costume design and palette",
        "negative": "changed costume, metal chest plate, exposed skin, additional buckles, random buttons, ornate new patterns, photographic texture, plastic shine, muddy shadows",
    },
}

def regional_mask(original, region):
    box=region["box"]
    crop=original.crop(box)
    alpha=crop.getchannel("A").point(lambda v:255 if v>=245 else 0)
    opaque=alpha.filter(ImageFilter.MinFilter(9))
    m=Image.new("L", crop.size)
    ImageDraw.Draw(m).polygon([(x-box[0],y-box[1]) for x,y in region["polygon"]],fill=255)
    # Blur an eroded mask, then intersect original support and exact polygon.
    feather=m.filter(ImageFilter.MinFilter(11)).filter(ImageFilter.GaussianBlur(5))
    return ImageChops.multiply(ImageChops.multiply(m,feather),opaque)

def apply_edit(original, edit, region):
    box=region["box"];crop=original.crop(box)
    if edit.size!=crop.size:raise ValueError("Crop and edit dimensions do not match")
    mask=regional_mask(original,region)
    if not mask.getbbox():raise ValueError("No safe regional mask")
    changed=Image.composite(edit.convert("RGB"),crop.convert("RGB"),mask).convert("RGBA")
    changed.putalpha(crop.getchannel("A"))
    result=original.copy();result.paste(changed,box[:2])
    full=Image.new("L",original.size);full.paste(mask,box[:2])
    delta=ImageChops.difference(result.convert("RGB"),original.convert("RGB"))
    outside=full.point(lambda v:0 if v else 255)
    if any(ImageChops.multiply(c,outside).getbbox() for c in delta.split()):raise RuntimeError("Unmasked pixels changed")
    if result.getchannel("A").tobytes()!=original.getchannel("A").tobytes():raise RuntimeError("Alpha changed")
    peak=ImageChops.lighter(ImageChops.lighter(delta.getchannel("R"),delta.getchannel("G")),delta.getchannel("B"))
    n=sum(peak.histogram()[1:])
    if not n:raise RuntimeError("No visible adjustment")
    core=full.point(lambda v:255 if v>=230 else 0)
    # These are audit signals, not artistic quality scores.
    def edge(im):
        g=im.convert("L").filter(ImageFilter.FIND_EDGES)
        return ImageStat.Stat(g,core).mean[0]
    return result,full,{"changed_rgb_pixels":n,"unchanged_outside_mask":True,"alpha_exact":True,
        "region_pixels":sum(full.histogram()[1:]),"mean_abs_rgb_change":round(sum(ImageStat.Stat(delta,core).mean)/3,3),
        "core_edge_energy_before":round(edge(original),3),"core_edge_energy_after":round(edge(result),3),
        "metrics_are_advisory_only":True}

def run(region_id, output):
    from cpu_preflight import probe
    from local_engine import EngineConfig, LocalEngine
    reg=REGIONS[region_id]; output=Path(output);output.mkdir(parents=True,exist_ok=False)
    original=source();crop=original.crop(reg["box"])
    report=probe();(output/"preflight.json").write_text(json.dumps(report,indent=2))
    if report.get("error") and not report.get("cuda_available"):raise RuntimeError(report["error"])
    engine=LocalEngine(EngineConfig(family="sdxl",cpu_dtype=report.get("selected_dtype","bfloat16"),model_variant="fp16",scheduler="dpmpp_2m_karras"))
    try:
        edit=engine.render(reg["prompt"],print,reference=crop,size=reg["size"],sprite=False,preserve_alpha=False,
            seed=reg["seed"],strength=reg["strength"],steps=reg["steps"],guidance_scale=5.,negative_detail=reg["negative"])
        actual=engine.last_run
        if not actual or actual.get("mode")!="edit" or actual.get("family")!="sdxl" or not actual.get("denoising_trace"):raise RuntimeError("Missing actual SDXL denoising evidence")
    finally:engine.release()
    result,mask,metrics=apply_edit(original,edit,reg)
    edit.save(output/"raw_detail.png");mask.save(output/"mask.png");result.save(output/"candidate.png")
    review={"region":region_id,"source_sha256":CONTROL_HASH,"crop":reg["box"],"metrics":metrics,"actual":actual,
        "candidate_sha256":sha(output/"candidate.png"),"source_family":"klyvra_dark_elf_design",
        "approved_for_game":False,"approved_for_training":False,"manual_review_required":True}
    (output/"review.json").write_text(json.dumps(review,indent=2));print(json.dumps(metrics),flush=True)

def forest(output):
    """New, unaffiliated candidate; never use old elf as an independent lineage."""
    from cpu_preflight import probe
    from graphics_benchmark import run_manifest
    from character_profiles import profile_prompt,profile_record
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    report=probe();(output/"preflight.json").write_text(json.dumps(report,indent=2))
    if report.get("error") and not report.get("cuda_available"):raise RuntimeError(report["error"])
    key="forest_elf";view="threequarter";pose="neutral"
    spec={"purpose":"art_candidate","profiles":[{"id":"sdxl_original","config":{"family":"sdxl","cpu_dtype":report.get("selected_dtype","bfloat16"),"model_variant":"fp16","scheduler":"dpmpp_2m_karras"}}],
      "cases":[{"id":"forest_elf_review","prompt":profile_prompt(key,view,pose),"seeds":[211],"options":{"profile_id":key,"single_character":True,"size":[640,960],"steps":26,"guidance_scale":6.0,"view":view,"pose":pose,"draft":False,"framing_retry":True,"negative_detail":"architecture, scenery, frame, duplicate figure, wrong costume"},"matte":True,"layout":False}]}
    (output/"manifest.json").write_text(json.dumps(spec,indent=2))
    rows=run_manifest(output/"manifest.json",output/"result",max_seconds=2100)
    if len(rows)!=1 or not rows[0].get("image") or not rows[0].get("actual",{}).get("denoising_trace"):raise RuntimeError("No actual independent SDXL candidate")
    (output/"pending_review.json").write_text(json.dumps({"source_family":profile_record(key)["source_family"],
       "profile_id":key,"approved_for_training":False,"rights_confirmed":False,"approved_for_game":False,"manual_review_required":True,"result":rows[0]},indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("trial",choices=(*REGIONS,"forest"));p.add_argument("output");a=p.parse_args()
    if a.trial=="forest":forest(a.output)
    else:run(a.trial,a.output)
