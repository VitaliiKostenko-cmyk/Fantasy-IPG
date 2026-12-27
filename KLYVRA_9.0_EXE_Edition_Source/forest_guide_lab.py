"""Original geometric guide trial and fail-closed review queue for a roster design."""
import argparse
import json
from pathlib import Path
from character_profiles import profile_prompt,profile_sha256,profile_record
from composition_draft import profile_draft_strength
from lora_review import training_candidate

PROFILE="forest_elf"

def manifest(dtype="bfloat16"):
    return {"purpose":"art_candidate","profiles":[{"id":"forest_composition_guide","config":{
        "family":"sdxl","cpu_dtype":dtype,"model_variant":"fp16","scheduler":"dpmpp_2m_karras"}}],
        "cases":[{"id":"forest_elf_wide_guide","prompt":profile_prompt(PROFILE,"threequarter","neutral"),
        "seeds":[211],"options":{"profile_id":PROFILE,"sprite":True,"single_character":True,
        "size":[512,768],"steps":30,"strength":profile_draft_strength(PROFILE,True),"guidance_scale":6.,
        "view":"threequarter","pose":"neutral","draft":True,"framing_retry":True,
        "negative_detail":"portrait crop, close-up, cropped boots, cropped head, scenery, floor, architecture, "
                          "duplicate character, missing hands, extra limbs, blank face, unfinished sketch"},
        "matte":True,"layout":False}]}

def audit(result,folder):
    """A draft-conditioned candidate is for art review, never auto-added to LoRA."""
    actual=result.get("actual") or {}
    gate=result.get("quality_gate") or {}
    item={"profile_id":PROFILE,"source_family":profile_record(PROFILE)["source_family"],
          "status":"rejected","art_review_pending":True,"rights_confirmed":False,
          "approved_for_training":False,"approved_for_game":False,
          "technical_reasons":list(gate.get("reasons",[])),"training_blockers":[]}
    try:
        if (result.get("error") or actual.get("family")!="sdxl" or not actual.get("denoising_trace")
            or actual.get("character_profile")!=PROFILE
            or actual.get("character_profile_sha256")!=profile_sha256(PROFILE)):
            raise ValueError("Missing actual profile-bound SDXL evidence")
        name,digest,raw_digest=training_candidate(Path(folder).resolve(),result)
        item.update(status="needs_art_review",file=name,sha256=digest,raw_sha256=raw_digest)
    except (ValueError,KeyError,OSError,TypeError) as exc:
        item["technical_reasons"].append(str(exc))
        item["training_blockers"].append("technical_rejection_or_missing_evidence")
    if actual.get("composition_draft") or result.get("asset_sha256") or actual.get("mode")!="text":
        item["training_blockers"].append("guided_or_conditioned_candidate_not_independent_text_original")
    item["training_blockers"]+=["rights_not_confirmed","manual_art_training_review_pending"]
    item["training_manifest"]=[]
    return item

def run(output):
    from cpu_preflight import probe
    from graphics_benchmark import run_manifest
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    report=probe();(output/"preflight.json").write_text(json.dumps(report,indent=2))
    if report.get("error") and not report.get("cuda_available"):raise RuntimeError(report["error"])
    spec=manifest(report.get("selected_dtype","bfloat16"))
    (output/"manifest.json").write_text(json.dumps(spec,indent=2))
    rows=run_manifest(output/"manifest.json",output/"result",max_seconds=2100)
    if len(rows)!=1:raise RuntimeError("Expected exactly one candidate")
    item=audit(rows[0],output/"result")
    (output/"intake_audit.json").write_text(json.dumps(item,indent=2))
    actual=rows[0].get("actual") or {}
    if not rows[0].get("image") or not actual.get("denoising_trace") or not actual.get("composition_draft"):
        raise RuntimeError("No actual guided SDXL candidate")
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("output");a=parser.parse_args();run(a.output)
