"""Explicit intake for original artwork outside the SDXL benchmark.
No archive scanning, automatic rights claims, or training.
"""
import argparse
import json
from pathlib import Path
from local_engine import STYLE_ID, open_image
from lora_dataset import RIGHTS, within, plan_dataset
from lora_review import ART_DIMENSIONS, digest
from sprite_quality import RUBRIC, inspect_sprite, review
from sprite_matte import looks_like_filled_panel, significant_components


def draft(root, files, output):
    root=Path(root).resolve()
    output=Path(output).resolve()
    if output.parent!=root or not files:
        raise ValueError("Provide selected images and a new review file in their root")
    entries=[];seen=set()
    for name in files:
        image=within(root,name)
        if image.suffix.lower() not in {".png",".jpg",".jpeg",".webp"}:
            raise ValueError("Only static artwork images are allowed")
        sha=digest(image)
        if sha in seen:raise ValueError("Duplicate image bytes")
        seen.add(sha)
        im=open_image(image)
        entries.append({"file":str(image.relative_to(root)),"sha256":sha,
                        "decision":"pending","rights":None,"permission_note":"",
                        "provenance":"","reviewer":"","group":"","caption":"",
                        "scores":dict.fromkeys(RUBRIC,None),
                        "art_scores":dict.fromkeys(ART_DIMENSIONS,None),
                        "technical":inspect_sprite(im),"style_profile":STYLE_ID})
    with output.open("x",encoding="utf-8") as f:json.dump(entries,f,ensure_ascii=False,indent=2)
    return entries


def approve(review_path,output):
    path=Path(review_path).resolve();root=path.parent
    output=Path(output).resolve()
    if output.parent!=root:raise ValueError("Use a new manifest beside the review")
    entries=json.loads(path.read_text(encoding="utf-8"))
    manifest=[];seen=set()
    for row in entries:
        if row.get("decision")=="rejected":continue
        if row.get("decision")!="approved":raise ValueError("Explicit approval required")
        file=within(root,row["file"]);sha=digest(file)
        if sha!=row.get("sha256") or sha in seen:raise ValueError("Changed or duplicate image")
        seen.add(sha)
        if row.get("style_profile")!=STYLE_ID or row.get("rights") not in RIGHTS or any(
            not isinstance(row.get(k),str) or not row[k].strip()
            for k in ("permission_note","provenance","reviewer","group","caption")):
            raise ValueError("Document origin, usage rights, reviewer, group and caption")
        im=open_image(file)
        alpha=im.getchannel("A")
        if inspect_sprite(im)["warnings"] or looks_like_filled_panel(alpha) or significant_components(alpha)!=1:
            raise ValueError("Original sprite needs an isolated, unclipped subject")
        if not review(row["scores"])["accepted"]:raise ValueError("Visual rubric not passed")
        art=row["art_scores"]
        if set(art)!=set(ART_DIMENSIONS) or any(type(v) is not int or not 3<=v<=5 for v in art.values()) or min(art["face"],art["proportions"],art["originality"])<4:
            raise ValueError("Art-direction rubric not passed")
        manifest.append({k:row[k] for k in ("file","rights","permission_note","provenance","reviewer","group","caption","scores","art_scores","style_profile")}|{"source_sha256":sha})
    plan_dataset(manifest,root)
    with output.open("x",encoding="utf-8") as f:json.dump(manifest,f,ensure_ascii=False,indent=2)
    return manifest


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    d=sub.add_parser("draft");d.add_argument("root");d.add_argument("output");d.add_argument("files",nargs="+")
    a=sub.add_parser("approve");a.add_argument("review");a.add_argument("output")
    args=parser.parse_args()
    rows=draft(args.root,args.files,args.output) if args.command=="draft" else approve(args.review,args.output)
    print(json.dumps({"count":len(rows),"stage":args.command}))
