"""Convert verified original-art approvals to the existing leakage-resistant LoRA planner.

This is a read-only readiness check; whole model sheets and pending reviews cannot
become training examples. Explicitly reviewed independent generated originals require
separate rights and training approval.
"""
import argparse
import hashlib
import json
from pathlib import Path
from lora_dataset import RIGHTS, plan_dataset, within, reject_known_bad_sample
from PIL import Image
from studio_sprite_qc import inspect_sprite
from sprite_matte import looks_like_filled_panel


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_profile_source(source, family, imported_sha, original_sha):
    from character_profiles import profile_record,profile_sha256,STYLE_LOCK
    if not isinstance(source,dict):raise ValueError("Missing profile reference provenance")
    key=source.get("profile_id")
    p=profile_record(key)
    if (p["source_family"]!=family or source.get("profile_sha256")!=profile_sha256(key)
        or source.get("style_lock")!=STYLE_LOCK or source.get("source_sha256")!=original_sha
        or source.get("reference_sha256")!=imported_sha or source.get("rights_inherited") is not False):
        raise ValueError("Profile reference provenance mismatch")
    for value in (original_sha,imported_sha):
        if not isinstance(value,str) or len(value)!=64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("Invalid profile reference hash")

def derivative_candidate(provenance):
    """Preserve an explicit derivative declaration even in nested import metadata."""
    if not isinstance(provenance,dict):return False
    actual=provenance.get("actual") or provenance.get("generation") or {}
    if not isinstance(actual,dict):raise ValueError("Invalid generation provenance")
    scales=actual.get("adapter_scales") or {}
    return bool(provenance.get("independent_source") is False or provenance.get("reference_used") is True
        or any(provenance.get(k) for k in ("parent_raw_sha256","parent_matte_sha256","parent_eye_sha256","source_matte_sha256","parent_profile_sha256","parent_identity_sha256"))
        or actual.get("composition_draft") is True or actual.get("mode") in ("edit","mask") or any(actual.get(k) for k in ("reference_pixel_sha256","identity_pixel_sha256","control_image_sha256","draft_pixel_sha256"))
        or any(scales.get(k) is not None for k in ("identity","control","lora")))

def readiness(records, root):
    root=Path(root).resolve()
    if not isinstance(records,list):
        raise ValueError("Review records must be a list")
    approved=[]
    results=[]
    seen=set()
    for record in records:
        key=record.get("sample_id")
        if not isinstance(key,str) or not key.strip() or key in seen:
            raise ValueError("Missing or duplicate sample_id")
        seen.add(key)
        reasons=[]
        if record.get("role")!="original_single_character":
            reasons.append("not_an_original_single_character")
        if record.get("rights_confirmed") is not True or record.get("rights") not in RIGHTS or not str(record.get("permission_note") or "").strip():
            reasons.append("training_rights_not_confirmed")
        if record.get("approved_for_training") is not True or not str(record.get("reviewer") or "").strip():
            reasons.append("art_training_review_pending")
        # A geometric variant / conditioned derivative must not be promoted
        # into an independent style source by merely copying approval fields.
        if record.get("independent_source") is False or record.get("source_family_inherited") is True or derivative_candidate(record.get("generated_candidate")):
            reasons.append("derivative_not_independent")
        if record.get("style_review_status") not in (None,"approved"):
            reasons.append("style_revision_review_pending")
        family=record.get("source_family")
        if not isinstance(family,str) or not family.strip():
            reasons.append("source_family_missing")
        sample=None
        try:
            image=within(root,record["file"])
            caption_path=within(root,record["caption_file"])
            if sha(image)!=record.get("prepared_sha256") or sha(caption_path)!=record.get("caption_sha256"):
                raise ValueError("Prepared image or caption changed since review")
            with Image.open(image) as im:
                if list(im.size)!=record.get("size") or min(im.size)<128:
                    raise ValueError("Prepared image dimensions mismatch")
                rgba=im.convert("RGBA")
                reject_known_bad_sample(record.get("import_sha256") or sha(image),hashlib.sha256(str(rgba.size).encode()+rgba.tobytes()).hexdigest())
                qc=inspect_sprite(im)
                if not qc["passed"] or looks_like_filled_panel(im.convert("RGBA").getchannel("A")):
                    raise ValueError("Prepared sprite fails current technical QC: "+", ".join(qc["issues"]))
            caption=caption_path.read_text(encoding="utf-8").strip()
            if not caption:
                raise ValueError("Caption empty")
            sample={"file":record["file"],"caption":caption,"group":family,
                    "source_family":family,"rights":record.get("rights"),
                    "permission_note":record.get("permission_note"),"approved_for_training":True,
                    "source_sha256":record.get("prepared_sha256"),"reviewer":record.get("reviewer"),
                    "provenance":{"original_source_sha256":record.get("original_source_sha256"),
                                  "sample_id":key}}
            preprocess=record.get("source_preprocess")
            if preprocess:
                if (not isinstance(preprocess,dict) or preprocess.get("method")!="transparent_margin_only"
                    or preprocess.get("source_sha256")!=record.get("import_sha256")
                    or preprocess.get("new_size")!=record.get("size")):
                    raise ValueError("Original margin preparation provenance mismatch")
                pad=preprocess.get("pad_pixels");size=preprocess.get("original_size")
                if type(pad) is not int or pad<1 or not isinstance(size,list) or len(size)!=2 or any(type(n) is not int or n<1 for n in size):
                    raise ValueError("Invalid original margin preparation")
                if [size[0]+2*pad,size[1]+2*pad]!=record["size"]:
                    raise ValueError("Original margin dimensions mismatch")
                restored=rgba.crop((pad,pad,pad+size[0],pad+size[1]))
                if hashlib.sha256(str(restored.size).encode()+restored.tobytes()).hexdigest()!=preprocess.get("original_pixel_sha256"):
                    raise ValueError("Original pixels changed during margin preparation")
                reject_known_bad_sample(preprocess["source_sha256"],preprocess["original_pixel_sha256"])
                sample["provenance"]["source_preprocess"]=preprocess
            profile_ref=record.get("profile_reference")
            if profile_ref is not None:
                validate_profile_source(profile_ref,family,record.get("import_sha256"),record.get("original_source_sha256"))
                sample["provenance"]["profile_reference"]=profile_ref
            generated=record.get("generated_candidate")
            if generated is not None:
                if not isinstance(generated,dict) or generated.get("raw_sha256")!=record.get("original_source_sha256") or generated.get("candidate_sha256")!=record.get("import_sha256"):
                    raise ValueError("Generated candidate provenance mismatch")
                sample["provenance"]["generated_candidate"]=generated
            source_hash=record.get("original_source_sha256")
            if not isinstance(source_hash,str) or len(source_hash)!=64 or any(c not in "0123456789abcdef" for c in source_hash):
                raise ValueError("Original source hash missing or invalid")
            reject_known_bad_sample(source_hash,"")
            if record.get("style_review_status") is not None:sample["style_review_status"]=record["style_review_status"]
        except (KeyError, OSError, TypeError, ValueError) as exc:
            reasons.append("invalid_staged_asset: "+str(exc))
        if not reasons and sample is not None:
            approved.append(sample)
        results.append({"sample_id":key,"eligible":not reasons,"blockers":reasons})
    # A source cannot count as independent even if a staging record was
    # duplicated under a different family. Hold both conflicting rows.
    families_by_source={}
    for sample in approved:
        original=sample["provenance"]["original_source_sha256"]
        families_by_source.setdefault(original,set()).add(sample["group"])
    conflicting={key for key,val in families_by_source.items() if len(val)>1}
    if conflicting:
        held={a["provenance"]["sample_id"] for a in approved
              if a["provenance"]["original_source_sha256"] in conflicting}
        approved=[a for a in approved if a["provenance"]["sample_id"] not in held]
        for row in results:
            if row["sample_id"] in held:
                row["eligible"]=False
                row["blockers"].append("original_source_family_conflict")
    groups={x["group"] for x in approved}
    blockers=["original_source_family_conflict"] if conflicting else []
    if len(approved)<2:
        blockers.append("at_least_two_approved_samples_required")
    if len(groups)<2:
        blockers.append("at_least_two_independent_source_families_required")
    # Never emit a trainable manifest if deduplication or split checks fail.
    if not blockers:
        try:
            plan_dataset(approved,root)
        except ValueError as exc:
            blockers.append(str(exc))
    # Show what is still missing for each canonical design; a held or duplicate
    # example must never be represented as a new independent training family.
    from character_profiles import profile_ids,profile_record,PROFILE_LABELS
    roster=[]
    for key in profile_ids():
        family=profile_record(key)["source_family"]
        staged=sum(r.get("source_family")==family for r in records)
        accepted=sum(r["source_family"]==family for r in approved)
        roster.append({"profile_id":key,"label":PROFILE_LABELS[key],"source_family":family,
                       "staged":staged,"eligible":accepted,
                       "status":"eligible_reference" if accepted else "pending_review" if staged else "independent_original_needed"})
    return {"roster_reference_coverage":roster,
            "roster_eligible_families":sum(bool(r["eligible"]) for r in roster),
            "roster_missing_profiles":[r["profile_id"] for r in roster if not r["eligible"]],
            "full_roster_coverage":all(r["eligible"] for r in roster),"sample_count":len(records),"eligible_sample_count":len(approved),
            "independent_source_family_count":len(groups),"ready_for_training":not blockers,
            "blockers":blockers,"reviews":results,
            "training_manifest":approved if not blockers else [],
            "note":"Original-art review only; no files uploaded or training performed."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("records");p.add_argument("output")
    a=p.parse_args()
    path=Path(a.records).resolve()
    report=readiness(json.loads(path.read_text(encoding="utf-8")),path.parent)
    Path(a.output).write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
