"""Validate an authorized prepared dataset and emit a reproducible SDXL LoRA launch plan.
No automatic download, training, or remote upload.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

MODEL="stabilityai/stable-diffusion-xl-base-1.0"


def make_plan(dataset, trainer, output, *, rank=16, steps=1000, seed=42, precision="fp16"):
    dataset=Path(dataset).resolve()
    trainer=Path(trainer).resolve()
    output=Path(output).resolve()
    if not trainer.is_file() or trainer.name!="train_text_to_image_lora_sdxl.py":
        raise ValueError("Provide the reviewed Diffusers v0.32.2 SDXL LoRA trainer")
    if rank not in (4,8,16,32) or type(steps) is not int or not 1<=steps<=10000 or precision not in ("fp16","bf16","no"):
        raise ValueError("Invalid training options")
    if output.exists() or output.is_relative_to(dataset):
        raise ValueError("Use a new output folder outside the dataset")
    audit=json.loads((dataset/"dataset_audit.json").read_text(encoding="utf-8"))
    if audit.get("canvas_mode","square")!="square":
        raise ValueError("Portrait dataset requires KLYVRA local SDXL trainer; prepare square mode for this external trainer.")
    resolution=audit["resolution"]
    if resolution not in (512,768,1024):
        raise ValueError("Invalid prepared resolution")
    groups={}
    seen=set()
    from local_engine import open_image
    from lora_dataset import RIGHTS
    for split in ("train","validation"):
        rows=[json.loads(line) for line in (dataset/split/"metadata.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        entries=[r for r in audit["entries"] if r["split"]==split]
        index={r["file"]:r for r in entries}
        if len({r["file_name"] for r in rows}) != len(rows) or not rows or len(rows)!=len(entries) or len(index)!=len(entries) or len(rows)!=audit["counts"][split]:
            raise ValueError("Dataset audit and caption rows mismatch")
        groups[split]=set()
        for row in rows:
            file=row["file_name"]
            if Path(file).name!=file or file not in index or not row["text"].strip():
                raise ValueError("Unsafe or missing caption row")
            ent=index[file]
            if ent["rights"] not in RIGHTS or not ent["permission_note"].strip():
                raise ValueError("Missing training permission")
            if hashlib.sha256(row["text"].encode("utf-8")).hexdigest()!=ent.get("caption_sha256"):
                raise ValueError("Caption differs from dataset audit; rebuild dataset")
            groups[split].add(ent["group"])
            if ent["pixel_sha256"] in seen: raise ValueError("Duplicate sample")
            seen.add(ent["pixel_sha256"])
            p=(dataset/split/file).resolve()
            if not p.is_relative_to(dataset/split) or open_image(p).size!=(resolution,resolution):
                raise ValueError("Image missing or not aligned to dataset resolution")
            if hashlib.sha256(p.read_bytes()).hexdigest()!=ent.get("prepared_sha256"):
                raise ValueError("Prepared image differs from dataset audit; rebuild dataset")
    if groups["train"] & groups["validation"]: raise ValueError("Group leakage between train and validation")
    cmd=[sys.executable,"-m","accelerate.commands.launch","--num_processes","1",
         str(trainer),"--pretrained_model_name_or_path",MODEL,
         "--train_data_dir",str(dataset/"train"),"--output_dir",str(output),
         "--resolution",str(resolution),"--rank",str(rank),"--max_train_steps",str(steps),
         "--seed",str(seed),"--mixed_precision",precision,"--train_batch_size","1",
         "--gradient_accumulation_steps","4","--gradient_checkpointing",
         "--learning_rate","1e-4","--checkpointing_steps","250","--report_to","none"]
    return {"model":MODEL,"trainer":str(trainer),"args":cmd,
            "dataset_counts":audit["counts"],"validation_dir":str(dataset/"validation"),
            "warning":"Review trainer version and rights. GPU training not performed. Validate on held-out designs."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset");p.add_argument("trainer");p.add_argument("output")
    p.add_argument("--rank",type=int,default=16);p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--precision",choices=("fp16","bf16","no"),default="fp16")
    a=p.parse_args();print(json.dumps(make_plan(a.dataset,a.trainer,a.output,rank=a.rank,steps=a.steps,precision=a.precision),indent=2))
