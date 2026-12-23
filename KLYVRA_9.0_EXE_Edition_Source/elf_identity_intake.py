"""Prepare a local identity-study intake, never a trainable LoRA dataset.

One costume approval is not a style dataset. Distinct poses must be separate
original works, reviewed explicitly, and held-out view evaluation must precede
any promoted adapter. This pack must not be published.
"""
import argparse
import json
from pathlib import Path
from shutil import copyfile
from elf_lab import verified_local, sha

PLANNED_VIEWS = [
    ("front_neutral", "front view, relaxed standing, both hands and boots visible"),
    ("threequarter_neutral", "three-quarter view, relaxed standing, both hands and boots visible"),
    ("profile_neutral", "side profile, relaxed standing, full costume silhouette"),
    ("rear_neutral", "rear view, relaxed standing, cape and boot structure visible"),
    ("threequarter_walk", "three-quarter walking stance, natural arm swing"),
    ("front_ready", "front view, ready stance with bent elbows"),
    ("seated", "relaxed seated pose, natural knee and arm articulation"),
    ("heldout_threequarter", "new three-quarter stance, separate original for evaluation only"),
]
def stage(reviews, sample_id, output):
    source, prompt, scope = verified_local(reviews,sample_id)
    review_path=Path(reviews).resolve()
    record=next(r for r in json.loads(review_path.read_text(encoding="utf-8")) if r["sample_id"]==sample_id)
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    dest=output/"approved_costume_anchor.png"
    copyfile(source,dest)
    caption=output/"approved_costume_anchor.txt"
    copyfile(review_path.parent/record["caption_file"],caption)
    if sha(dest)!=record["prepared_sha256"] or sha(caption)!=record["caption_sha256"]:
        raise RuntimeError("Intake copy failed hash verification")
    data={"kind":"identity_reference_intake","character":"klyvra_dark_elf",
          "scope":scope,"private_local_only":True,"training_ready":False,
          "training_performed":False,"approved_source_count":1,
          "source_family":record["source_family"],"source_sample_id":sample_id,
          "source_sha256":sha(dest),"caption_sha256":sha(caption),
          "approval_scope":record["permission_note"],
          "training_manifest":[],"heldout_manifest":[],
          "planned_views":[{"id":i,"description":p,"status":"not_generated_not_approved"} for i,p in PLANNED_VIEWS],
          "blockers":["only_one_exact_costume_anchor",
                      "independent_approved_same_identity_views_missing",
                      "heldout_original_view_missing",
                      "identity_trainer_has_not_been_validated"],
          "note":"Do not count padded/cropped/rotated or derived images as independent approvals; do not train from this folder."}
    (output/"intake.json").write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    (output/"HOLD_TRAINING.txt").write_text("Not a trainable dataset. One exact approved source. No weights produced.\n",encoding="utf-8")
    return data

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reviews");p.add_argument("sample_id");p.add_argument("output");a=p.parse_args()
    print(json.dumps(stage(a.reviews,a.sample_id,a.output),indent=2))
if __name__=="__main__":
    main()
