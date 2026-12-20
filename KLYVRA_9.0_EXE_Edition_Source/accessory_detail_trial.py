"""Refine gold hair braid and jewelry while protecting the corrected eye pixels."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image
from cpu_preflight import probe
from local_engine import EngineConfig,LocalEngine
from roi_refinement import refine_region,region_color_evidence
from graphics_benchmark import candidate_gate
from reference_metrics import compare_reference

ROOT=Path(__file__).resolve().parent
SOURCE_HASH="9e637bb125a0a981bf8baad1668ceebb9d440b7bf4815fe5e5bf75238c7213ef"
REFERENCE_HASH="ab46b9d5c61167f06c86896fc2d4b05f27066a6377d97786350b3cdd7b00d489"
PLAN={"crop_box":[260,75,425,245],"identity_box":[416,120,680,392],
      "regions":[[279,99,323,155],[298,181,325,225],[369,189,389,225]],
      "prompt":"Adult dark elf illustration, intricately braided golden headband, long elegant gold teardrop earrings, warm bronze highlights, clean fine ink outlines, silver lilac hair, precise cel shading",
      "negative_detail":"flat gold stripe, tangled hair, noisy jewelry, oversized ornaments, malformed ears",
      "size":[512,576],"steps":28,"strength":.63,"seed":42,"guidance_scale":7.0,"feather":2}

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source");p.add_argument("eye_mask");p.add_argument("output")
    a=p.parse_args()
    source=Path(a.source);mask=Path(a.eye_mask);reference=ROOT/"reference_assets/approved.png"
    expected=json.loads((ROOT/"reference_assets/review_candidates/eye_refinement_provenance.json").read_text())
    if sha(source)!=SOURCE_HASH or sha(reference)!=REFERENCE_HASH or sha(mask)!=expected["eye_mask_sha256"]:
        raise ValueError("Input artifact hash mismatch")
    with Image.open(source) as im:
        if im.mode!="RGBA" or im.size!=(640,960):raise ValueError("Expected native eye-refined candidate")
    output=Path(a.output);output.mkdir(parents=True,exist_ok=False)
    preflight=probe();(output/"preflight.json").write_text(json.dumps(preflight,indent=2))
    if preflight.get("error") or not preflight.get("native_bf16") or preflight["available_gib"]<10:
        raise RuntimeError("Accessory refinement requires native BF16 and 10 GiB available RAM")
    engine=LocalEngine(EngineConfig(family="sdxl",ip_variant="plus",ip_scale=.75,
                        cpu_dtype="bfloat16",model_variant="fp16",scheduler="dpmpp_2m_karras"))
    try:
        out,edit_mask,audit=refine_region(engine,source,reference,protected_mask=mask,**PLAN)
    finally: engine.close()
    target=output/"detail_42_accessory_refined.png";out.save(target)
    edit_mask.save(output/"accessory_mask.png")
    audit.update(source_run=50527358330,source_artifact=17325955914,source_sha256=SOURCE_HASH,
                 protected_mask_sha256=sha(mask),reference_sha256=REFERENCE_HASH,output_sha256=sha(target),
                 plan=PLAN,quality_gate=candidate_gate(out),
                 before_reference_metrics=compare_reference(reference,source),
                 after_reference_metrics=compare_reference(reference,out),
                 local_gold_evidence=region_color_evidence(source,out,edit_mask,"gold"),
                 note="Local generated jewelry correction; protected eyes and alpha must remain unchanged; no art/training approval.")
    (output/"review.json").write_text(json.dumps(audit,indent=2))
    if not audit["changed_pixels"]: raise RuntimeError("No visible change produced")
    print(json.dumps({k:audit[k] for k in ("changed_pixels","outside_mask_changed_pixels","protected_mask_changed_pixels","alpha_unchanged")}))

if __name__=="__main__":main()
