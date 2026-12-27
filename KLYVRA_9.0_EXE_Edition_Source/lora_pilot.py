"""Prompt-only independent original-art candidate for a future reviewed style LoRA.

No identity/control/reference input is allowed. Generated pixels are not
automatically a caption match, an independent licensed work, or training-approved.
"""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image
from cpu_preflight import probe
from graphics_benchmark import run_manifest,candidate_gate
from lora_review import training_candidate

ROOT=Path(__file__).resolve().parent

def pilot_manifest(dtype="bfloat16", *, framing_v2=False):
    spec= {"purpose":"art_candidate","profiles":[{"id":"original_style_pilot",
        "config":{"family":"sdxl","cpu_dtype":dtype,"model_variant":"fp16",
                  "scheduler":"dpmpp_2m_karras"}}],
        "cases":[{"id":"human_cartographer","seeds":[137],
          "prompt":"Adult human woman, short chestnut bob, hazel eyes, teal high-collar cartographer coat, brass buckles, leather gloves, brown belt and map pouch, dark trousers, ankle boots, crisp ink contours, two-tone cel shading",
          "options":{"size":[512,768],"steps":22,"guidance_scale":6.5,"single_character":True,
                     "negative_detail":"staff, cape, scenery, map in background, extra character, cropped feet, cropped head"},
          "matte":True,"layout":True}]}
    if framing_v2:
        case=spec["cases"][0]
        spec["profiles"][0]["id"]="original_style_pilot_v2"
        case["prompt"]=("Isolated full-body game sprite on solid white, adult human woman, chestnut bob, "
                        "teal closed high-collar coat, fine brass fasteners, leather gloves, belt pouch, "
                        "dark trousers, boots, intricate crisp ink lines, two-tone cel shading")
        case["options"]["negative_detail"]=("architecture, arches, buildings, geometric background, grid, map, scenery, horizon, "
                                             "floor, ground shadow, cast shadow, extra person, cropped feet, cropped head")
    return spec

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def review(folder,rows):
    folder=Path(folder).resolve()
    records=[]
    for row in rows:
        item={"sample_id":f'pilot_{row["case"]}_{row["seed"]}',
              "role":"pending_generated_original","proposed_source_family":"klyvra_cartographer_design",
              "requested_prompt":row["prompt"],"caption_pending":True,
              "rights_confirmed":False,"approved_for_training":False,"approved_for_game":False,
              "reviewer":None,"status":"rejected"}
        try:
            if row.get("asset_sha256")!={} or any(k in row.get("requested_options",{}) for k in ("reference","mask","identity","control")):
                raise ValueError("Original pilot must have no image conditioning")
            if row.get("error") or not row.get("matte"):
                raise ValueError("Generation or matting incomplete")
            actual=row.get("actual") or {}
            scales=actual.get("adapter_scales") or {}
            if (actual.get("family")!="sdxl" or actual.get("mode")!="text" or
                not actual.get("denoising_trace") or actual.get("composition_draft") or
                not all(k in scales for k in ("control","identity","lora")) or
                any(scales[k] is not None for k in ("control","identity","lora"))):
                raise ValueError("Missing independent text-only SDXL evidence")
            if row.get("quality_gate") and row["quality_gate"].get("status")!="needs_review":
                raise ValueError("Recorded quality gate rejected candidate")
            if row.get("requested_options",{}).get("single_character"):
                # Honor the full recorded QC and derivation chain, not merely
                # the alpha silhouette recheck below.
                training_candidate(folder,row)
            raw=(folder/row["image"]).resolve()
            matte=(folder/row["matte"]["image"]).resolve()
            if not raw.is_relative_to(folder) or not matte.is_relative_to(folder):
                raise ValueError("Artifact path outside folder")
            if sha(raw)!=row["image_sha256"] or sha(raw)!=row["matte"]["source_sha256"] or sha(matte)!=row["matte"]["candidate_sha256"]:
                raise ValueError("Artifact hash mismatch")
            with Image.open(matte) as im:
                gate=candidate_gate(im)
                item.update(status=gate["status"],file=matte.name,source_sha256=sha(raw),
                            prepared_sha256=sha(matte),size=list(im.size),quality_gate=gate,
                            actual=row.get("actual"))
        except (KeyError,ValueError,OSError) as exc:
            item["reason"]=str(exc)
        records.append(item)
    return {"candidate_count":len(records),"eligible_training_count":0,"ready_for_training":False,
            "records":records,"note":"New prompt-only generated art, not reference derivatives; requested prompt is not a verified caption. Human art and rights review required."}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output");p.add_argument("--framing-v2",action="store_true");a=p.parse_args()
    out=Path(a.output);preflight=probe()
    (ROOT/"ci-lora-pilot-preflight.json").write_text(json.dumps(preflight,indent=2))
    if preflight.get("error") or not preflight.get("native_bf16") or preflight["available_gib"]<9:
        raise RuntimeError("Original pilot requires native BF16 and 9 GiB available RAM")
    manifest=ROOT/"ci-lora-pilot-manifest.json";manifest.write_text(json.dumps(pilot_manifest(framing_v2=a.framing_v2),indent=2))
    rows=run_manifest(manifest,out,max_seconds=1500)
    audit=review(out,rows);(out/"review_queue.json").write_text(json.dumps(audit,indent=2))
    if not any(r["status"]=="needs_review" for r in audit["records"]):
        raise RuntimeError("No technically usable pilot candidate; inspect review queue")

if __name__=="__main__":main()
