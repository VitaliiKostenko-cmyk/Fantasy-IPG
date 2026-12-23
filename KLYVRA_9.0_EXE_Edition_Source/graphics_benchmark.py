"""Run and compare local model candidates, recording actual settings and errors."""
import argparse
import hashlib
from dataclasses import asdict
import json
from pathlib import Path
import re
import traceback
from time import perf_counter
from math import isfinite
from datetime import datetime, timezone
from PIL import Image, ImageDraw, ImageOps
from local_engine import EngineConfig, LocalEngine, open_image, flatten
from sprite_quality import inspect_sprite, compare_pixels, RUBRIC
from reference_metrics import compare_reference
from sprite_matte import save_candidate
from studio_sprite_qc import inspect_sprite as studio_inspect_sprite
from sprite_layout import save_layout
from sprite_composition import raw_edge_evidence

ASSET_KEYS = ("reference", "mask", "control", "identity")


def identifier(value):
    if not isinstance(value,str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,40}",value):
        raise ValueError("Invalid identifier")
    return value


def contact_sheet(results, folder):
    selected = [r for r in results if r.get("image")]
    if not selected:
        return
    cols = min(4, len(selected))
    rows = (len(selected)+cols-1)//cols
    sheet = Image.new("RGB", (cols*256,rows*300),"#e4e4e4")
    draw = ImageDraw.Draw(sheet)
    for i,r in enumerate(selected):
        x,y = i%cols*256,i//cols*300
        img = ImageOps.contain(flatten(open_image(folder/r["image"])),(248,260))
        sheet.paste(img,(x+(256-img.width)//2,y))
        draw.text((x+4,y+262), f'{r["profile"][:16]} / {r["case"][:16]}', fill="black")
        draw.text((x+4,y+278), f'seed {r["seed"]} | {r["seconds"]:.2f}s',fill="black")
    sheet.save(folder/"comparison.png")


def candidate_gate(image):
    """Conservative alpha geometry screen; never substitutes for human review."""
    alpha = image.convert("RGBA").getchannel("A")
    mask = alpha.resize((128, 192), Image.Resampling.NEAREST).point(lambda v: 255 if v >= 128 else 0)
    w, h = mask.size
    remaining = {(x, y) for y in range(h) for x in range(w) if mask.getpixel((x, y))}
    total = len(remaining)
    reasons = []
    if not 0.12 <= total / (w*h) <= 0.85:
        reasons.append("foreground_coverage")
    components = []
    while remaining:
        start = remaining.pop()
        stack = [start]
        count = 0
        while stack:
            x, y = stack.pop()
            count += 1
            for p in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
                if p in remaining:
                    remaining.remove(p)
                    stack.append(p)
        components.append(count)
    significant = sum(c >= max(32, total*0.12) for c in components)
    if significant != 1:
        reasons.append("multiple_or_missing_large_components")
    bounds = mask.getbbox()
    exact_bounds = alpha.point(lambda v: 255 if v >= 128 else 0).getbbox()
    if exact_bounds and (exact_bounds[0] == 0 or exact_bounds[1] == 0 or exact_bounds[2] == image.width or exact_bounds[3] == image.height) or (bounds and (bounds[0] <= 1 or bounds[1] <= 1 or bounds[2] >= w-1 or bounds[3] >= h-1)):
        reasons.append("foreground_touches_border")
    return {"status": "rejected" if reasons else "needs_review",
            "reasons": reasons, "large_components": significant,
            "foreground_fraction": round(total/(w*h),4),
            "approved_for_training": False, "approved_for_game": False}


class BenchmarkDeadline(TimeoutError):
    """Soft generation budget exceeded; keep earlier complete candidates."""


def run_manifest(manifest_path, output, factory=LocalEngine, status=print, *, max_seconds=None):
    if max_seconds is not None and (type(max_seconds) not in (int,float) or not isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("max_seconds must be a positive finite number")
    deadline = perf_counter() + max_seconds if max_seconds is not None else None
    path = Path(manifest_path).resolve()
    spec = json.loads(path.read_text(encoding="utf-8"))
    purpose=spec.get("purpose","art_candidate")
    if purpose not in ("smoke","art_candidate"):
        raise ValueError("Unknown benchmark purpose")
    profiles, cases = spec["profiles"], spec["cases"]
    reuse_scales = spec.get("reuse_scales", False)
    if type(reuse_scales) is not bool:
        raise ValueError("reuse_scales must be a boolean")
    if not 1 <= len(profiles) <= 12 or not 1 <= len(cases) <= 40:
        raise ValueError("Invalid benchmark size")
    prepared = []
    seen = set()
    for case in cases:
        name = identifier(case["id"])
        if name in seen: raise ValueError("Duplicate case")
        seen.add(name)
        options = dict(case.get("options",{}))
        if not set(options)<=set(ASSET_KEYS+("strength","size","steps","sprite","preserve_alpha","guidance_scale","single_character","negative_detail","framing_retry","view","pose","draft","profile_id")):
            raise ValueError("Unsupported generation option")
        for key in ASSET_KEYS:
            if key in options:
                asset = (path.parent/options[key]).resolve()
                if not asset.is_relative_to(path.parent) or not asset.is_file():
                    raise ValueError("Asset must exist within manifest folder")
                options[key] = str(asset)
        seeds = case.get("seeds",[42])
        if not 1<=len(seeds)<=12 or len(set(seeds))!=len(seeds) or any(type(s) is not int or not 0<=s<2**63 for s in seeds):
            raise ValueError("Invalid seeds")
        matte=case.get("matte",False)
        if type(matte) is not bool:raise ValueError("matte must be a boolean")
        layout=case.get("layout",False)
        if type(layout) is not bool or (layout and not matte):
            raise ValueError("layout must be a boolean and requires matte")
        head_repair=case.get("head_repair",False)
        if type(head_repair) is not bool or (head_repair and (not matte or not options.get("draft") or any(k in options for k in ASSET_KEYS))):
            raise ValueError("head_repair requires an unreferenced draft and matte")
        asset_hashes = {key: hashlib.sha256(Path(options[key]).read_bytes()).hexdigest() for key in ASSET_KEYS if key in options}
        prepared.append((name,case["prompt"],seeds,options,matte,layout,asset_hashes,head_repair))
    configs = []
    seen = set()
    for profile in profiles:
        name = identifier(profile["id"])
        if name in seen: raise ValueError("Duplicate profile")
        seen.add(name)
        configs.append((name,EngineConfig(**profile.get("config",{}))))
    folder = Path(output)
    folder.mkdir(parents=True,exist_ok=False)
    results = []
    def checkpoint():
        tmp=folder/"results.tmp"
        tmp.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
        tmp.replace(folder/"results.json")
    def progress_record(state, **details):
        tmp=folder/"progress.tmp"
        tmp.write_text(json.dumps({"state":state,"updated_utc":datetime.now(timezone.utc).isoformat(),
                                   **details},ensure_ascii=False,indent=2),encoding="utf-8")
        tmp.replace(folder/"progress.json")
    checkpoint()
    progress_record("starting")
    engine = None
    try:
        for profile,cfg in configs:
            if engine is None or not reuse_scales or not getattr(engine, "reconfigure_scales", lambda _: False)(cfg):
                if engine is not None:
                    engine.close()
                engine = factory(cfg)
            for case,prompt,seeds,opts,matte,layout,asset_hashes,head_repair in prepared:
                for seed in seeds:
                    start=perf_counter()
                    row={"profile":profile,"case":case,"seed":seed,"purpose":purpose,"prompt":prompt,"config":asdict(cfg),
                         "requested_options":{k:Path(v).name if k in ASSET_KEYS else v for k,v in opts.items()},
                         "asset_sha256":asset_hashes,
                         "review":{k:None for k in RUBRIC},
                         "requested_postprocess":{"matte":matte,"layout":layout,**({"head_repair":True} if head_repair else {})}}
                    def report(message):
                        if deadline is not None and perf_counter() >= deadline:
                            raise BenchmarkDeadline("Soft benchmark deadline; earlier candidates retained")
                        progress_record("generating",profile=profile,case=case,seed=seed,
                                        message=str(message),seconds=round(perf_counter()-start,3))
                        status(message)
                    expired=False
                    try:
                        report("Starting candidate")
                        im=engine.render(prompt,report,seed=seed,**opts)
                        row["seconds"]=round(perf_counter()-start,3)
                        row["actual"]=engine.last_run
                        row["diagnostics"]=engine.diagnostics()
                        row["technical"]=inspect_sprite(im)
                        if opts.get("reference"):
                            row["registered_pixels"]=compare_pixels(opts["reference"],im,opts.get("mask"))
                        name=f"{profile}_{case}_{seed}.png"
                        im.save(folder/name)
                        row["image"]=name
                        row["image_sha256"]=hashlib.sha256((folder/name).read_bytes()).hexdigest()
                        if matte:
                            raw_edges=raw_edge_evidence(im) if opts.get("single_character") else {}
                            if opts.get("single_character"):
                                row["raw_edge_evidence"]=raw_edges
                            try:
                                matte_name=Path(name).stem+"_matte.png"
                                draft_pose=opts.get("pose") if opts.get("draft") and not cfg.lora and not any(k in opts for k in ASSET_KEYS) else None
                                row["matte"]=save_candidate(folder/name,folder/matte_name,draft_pose=draft_pose,profile_check=bool(opts.get("profile_id")),profile_id=opts.get("profile_id"))
                                row["matte"]["image"]=matte_name
                                if opts.get("single_character"):
                                    with Image.open(folder/matte_name) as candidate:
                                        row["quality_gate"]=candidate_gate(candidate)
                                        row["studio_qc"]=studio_inspect_sprite(candidate)
                                        if opts.get("draft"):
                                            from studio_sprite_qc import apply_draft_detail_gate
                                            apply_draft_detail_gate(candidate,row["studio_qc"])
                                            from studio_sprite_qc import apply_floor_residue_gate
                                            apply_floor_residue_gate(candidate,row["studio_qc"],pose=opts.get("pose"))
                                        if opts.get("profile_id"):
                                            from studio_sprite_qc import apply_profile_floor_gate
                                            apply_profile_floor_gate(candidate,row["studio_qc"],profile_id=opts["profile_id"],pose=opts.get("pose"))
                                        row["studio_qc"]["raw_edge_evidence"]=raw_edges
                                        stability=row["matte"].get("profile_matte_stability")
                                        if stability is not None:
                                            row["studio_qc"]["profile_matte_stability"]=stability
                                            if stability["possible_upper_matte_loss"]:
                                                row["studio_qc"]["issues"].append("possible_upper_matte_loss")
                                                row["studio_qc"]["passed"]=False
                                        if row["matte"].get("enclosed_gap_qc_issue"):
                                            row["studio_qc"]["issues"].append("possible_enclosed_background")
                                            row["studio_qc"]["passed"]=False
                                        if raw_edges:
                                            row["studio_qc"]["issues"].append("raw_frame_contact")
                                            row["studio_qc"]["passed"]=False
                                        if not row["studio_qc"]["passed"]:
                                            row["quality_gate"]["status"]="rejected"
                                            row["quality_gate"]["reasons"]=list(dict.fromkeys(
                                                row["quality_gate"]["reasons"]+row["studio_qc"]["issues"]))
                                        if opts.get("profile_id"):
                                            from profile_review import guide_advice
                                            row["profile_guide_advice"]=guide_advice(candidate,opts["profile_id"],opts.get("view"),opts.get("pose"))
                                        if opts.get("identity"):
                                            row["reference_metrics"] = compare_reference(opts["identity"], candidate)
                            except (ValueError,OSError) as exc:
                                row["matte_error"]=str(exc)
                                if opts.get("single_character"):
                                    row["quality_gate"]={"status":"rejected","reasons":["matte_failed"]+(["raw_frame_contact"] if raw_edges else []),
                                                         "approved_for_training":False,"approved_for_game":False}
                            if head_repair and "studio_qc" in row:
                                from head_detail_repair import repairable,repair_head
                                if repairable(row["studio_qc"]) and set(row["quality_gate"]["reasons"])=={"draft_low_head_detail"}:
                                    try:
                                        source=open_image(folder/matte_name)
                                        repaired,repair_qc,mask,audit=repair_head(engine,source,row["studio_qc"],prompt,
                                            seed=(seed+1000003)%2**63,status=report)
                                        row["head_repair"]=audit
                                        if audit["applied"]:
                                            repaired_name=Path(name).stem+"_head_repair.png"
                                            mask_name=Path(name).stem+"_head_repair_mask.png"
                                            repaired.save(folder/repaired_name)
                                            mask.save(folder/mask_name)
                                            row["head_repair"].update(image=repaired_name,mask=mask_name,
                                                image_sha256=hashlib.sha256((folder/repaired_name).read_bytes()).hexdigest(),
                                                studio_qc=repair_qc,quality_gate=candidate_gate(repaired))
                                    except BenchmarkDeadline:raise
                                    except (ValueError,RuntimeError,OSError) as exc:
                                        row["head_repair"]={"attempted":True,"applied":False,"error":str(exc)}
                                else:
                                    row["head_repair"]={"attempted":False,"reason":"not_isolated_upper_detail_failure"}
                            if layout and "matte" in row and row.get("quality_gate", {}).get("status") != "rejected":
                                try:
                                    layout_name=Path(name).stem+"_layout.png"
                                    row["layout"]=save_layout(folder/matte_name,folder/layout_name)
                                    row["layout"]["image"]=layout_name
                                except (ValueError,OSError) as exc:
                                    row["layout_error"]=str(exc)
                    except Exception as exc:
                        expired=isinstance(exc,BenchmarkDeadline)
                        row["seconds"]=round(perf_counter()-start,3)
                        row["error"]=f"{type(exc).__name__}: {exc}"
                        row["traceback"]=traceback.format_exc(limit=12)
                    results.append(row)
                    checkpoint()
                    if expired:
                        contact_sheet(results,folder)
                        progress_record("deadline_exceeded",success=sum("image" in r for r in results),
                                        errors=sum("error" in r for r in results))
                        return results
    finally:
        if engine is not None:
            engine.close()
    contact_sheet(results,folder)
    progress_record("completed",success=sum("image" in r for r in results),
                    errors=sum("error" in r for r in results))
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest");p.add_argument("output")
    a=p.parse_args()
    rows=run_manifest(a.manifest,a.output)
    print(json.dumps({"success":sum("image" in r for r in rows),"errors":sum("error" in r for r in rows)}))
    raise SystemExit(any("error" in r for r in rows))

