"""Reference-preserving single-character SDXL trial. No automatic art approval.

The public CI control uses only the existing bundled, previously published
reference. The local reviewed mode accepts an exact approved sample record
and does not upload any materials or start LoRA training.
"""
import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from PIL import Image
from cpu_preflight import probe
from graphics_benchmark import run_manifest
from reference_metrics import compare_reference

ROOT = Path(__file__).resolve().parent
PUBLIC_REFERENCE_SHA256 = "ab46b9d5c61167f06c86896fc2d4b05f27066a6377d97786350b3cdd7b00d489"
FAMILY = "klyvra_dark_elf_design"
STRENGTHS = {"retain": .20, "refine": .35}
PUBLIC_PROMPT = ("adult dark elf woman, warm brown skin, open crimson eyes, pointed ears, "
                 "silver lilac high ponytail, gold braided headband and drop earrings, "
                 "closed purple jacket with floral gold embroidery, gloves, brown belt and pouch, "
                 "split purple skirt, dark leggings, violet ankle boots")
LOCAL_PROMPT = ("adult dark elf woman, lavender skin, magenta eyes, pointed ears, silver lilac updo, "
                "gold hoop earrings, plum gold-trimmed asymmetric long cape, fitted medieval bodice, "
                "brown belt and pouch, dagger at hip, dark leggings, tall laced purple boots")
ART = "precise clean ink, graphic hair highlights, two-tone cel shading, soft secondary shadows, coherent silk and leather"
NEG = "different haircut, human ears, wrong eye color, wrong skin color, changed outfit, missing jewelry, missing boots, blurred fingers, extra limbs, floor shadow"

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verified_public():
    path = ROOT / "reference_assets/approved.png"
    meta = json.loads((path.parent / "approved_training.json").read_text(encoding="utf-8"))
    if sha(path) != PUBLIC_REFERENCE_SHA256 or meta.get("sha256") != PUBLIC_REFERENCE_SHA256:
        raise ValueError("Public control reference changed")
    return path, PUBLIC_PROMPT, "existing_public_reference_control"

def verified_local(reviews, sample_id):
    reviews = Path(reviews).resolve()
    records = json.loads(reviews.read_text(encoding="utf-8"))
    match = [r for r in records if r.get("sample_id") == sample_id]
    if len(match) != 1:
        raise ValueError("Exact reviewed sample required")
    row = match[0]
    if not (row.get("source_family") == FAMILY and row.get("approved_for_training") is True
            and row.get("rights_confirmed") is True and row.get("rights") == "licensed_for_ml"
            and row.get("style_review_status") == "approved" and row.get("technical", {}).get("passed")
            and row.get("permission_note")):
        raise ValueError("Original dark elf reference is not approved for local use")
    name, caption_name = row["file"], row["caption_file"]
    if Path(name).name != name or Path(caption_name).name != caption_name:
        raise ValueError("Review paths must be local filenames")
    path, caption = reviews.parent / name, reviews.parent / caption_name
    if not path.resolve().is_relative_to(reviews.parent) or not caption.resolve().is_relative_to(reviews.parent):
        raise ValueError("Review asset escapes local folder")
    if sha(path) != row.get("prepared_sha256") or sha(caption) != row.get("caption_sha256"):
        raise ValueError("Approved image or caption hash changed")
    return path, LOCAL_PROMPT, "exact_local_approved_costume"

def make_spec(source, prompt, trial, dtype, native=False):
    if trial not in STRENGTHS:
        raise ValueError("Unknown trial")
    # Same seed, same model and prompt. Only denoising strength changes.
    # Do not force a generic profile pose or copy source alpha to fake fidelity.
    return {"purpose":"art_candidate", "profiles":[{"id":"sdxl_elf_img2img",
        "config":{"family":"sdxl","cpu_dtype":dtype,"model_variant":"fp16","scheduler":"dpmpp_2m_karras"}}],
        "cases":[{"id":trial,"prompt":prompt+", "+ART,"seeds":[137],"options":{
            "reference":source,"size":[1024,1536] if native else [768,1152],
            "steps":40,"guidance_scale":5.0,"strength":STRENGTHS[trial],
            "single_character":True,"preserve_alpha":False,"negative_detail":NEG,
            "draft":False},"matte":True,"layout":False}]}

def run(source, prompt, scope, output, trial, *, native=False, preflight=probe, runner=run_manifest):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    with Image.open(source) as im:
        if im.mode!="RGBA" or im.size!=(1024,1536):
            raise ValueError("Expected approved 1024x1536 transparent original")
    report = preflight()
    (output/"preflight.json").write_text(json.dumps(report,indent=2))
    if report.get("error") and not report.get("cuda_available"):
        raise RuntimeError(report["error"])
    if native and not report.get("cuda_available"):
        raise RuntimeError("Native-quality local trial requires CUDA")
    # A local copy stays inside the output folder; never publish locally scoped
    # source or generated output as a CI artifact.
    copyfile(source, output/"reference.png")
    spec=make_spec("reference.png",prompt,trial,report.get("selected_dtype","bfloat16"),native)
    (output/"manifest.json").write_text(json.dumps(spec,indent=2))
    rows=runner(output/"manifest.json",output/"candidates",max_seconds=1900)
    summary={"source_sha256":sha(source),"source_scope":scope,"trial":trial,
             "native":native,"loRA_trained":False,"approved_for_game":False,
             "approved_for_training":False,"manual_review_required":True,"candidates":[]}
    for row in rows:
        info={"case":row["case"],"seed":row["seed"],"error":row.get("error"),
              "actual":row.get("actual"),"image":row.get("image"),"matte":row.get("matte",{}).get("image"),
              "quality_gate":row.get("quality_gate")}
        if info["matte"]:
            try:
                info["reference_metrics"]=compare_reference(source,output/"candidates"/info["matte"])
            except (ValueError,OSError) as exc:
                info["reference_metric_error"]=str(exc)
        summary["candidates"].append(info)
    (output/"review.json").write_text(json.dumps(summary,indent=2))
    if len(rows)!=1 or "image" not in rows[0] or "error" in rows[0]:
        raise RuntimeError("Actual SDXL trial did not finish")
    actual=rows[0]["actual"]
    if actual.get("mode")!="edit" or actual.get("composition_draft") or not actual.get("denoising_trace"):
        raise RuntimeError("Missing real img2img denoising evidence")
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial",choices=tuple(STRENGTHS))
    p.add_argument("output")
    p.add_argument("--reviews")
    p.add_argument("--sample-id")
    p.add_argument("--native",action="store_true")
    a=p.parse_args()
    if bool(a.reviews)!=bool(a.sample_id):
        p.error("Local reviewed mode requires --reviews and --sample-id")
    src,prompt,scope=verified_local(a.reviews,a.sample_id) if a.reviews else verified_public()
    if a.reviews and __import__("os").environ.get("GITHUB_ACTIONS")=="true":
        p.error("Local-only approved samples must not be sent to GitHub Actions")
    run(src,prompt,scope,a.output,a.trial,native=a.native)
if __name__=="__main__":
    main()
