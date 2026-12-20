"""Run one comparable, bounded CPU preview without modifying the full-quality manifest."""
import argparse
import json
from pathlib import Path
from PIL import Image
from cpu_preflight import probe
from graphics_benchmark import run_manifest
from reference_review import inspect_results
from reference_stability import report as stability_report

ROOT = Path(__file__).resolve().parent
PROFILES = ("baseline", "identity", "geometry", "variation")

def preview_manifest(profile, *, refined=False):
    spec = json.loads((ROOT / "benchmark_reference_profiles.json").read_text(encoding="utf-8"))
    selected = tuple(profile.split(","))
    spec["profiles"] = [p for p in spec["profiles"] if p["id"] in selected]
    if len(spec["profiles"]) != len(selected):
        raise ValueError("Unknown or duplicate profile")
    for p in spec["profiles"]:
        p["config"].update(cpu_dtype="bfloat16", model_variant="fp16")
    spec["reuse_scales"] = len(selected) > 1
    for case in spec["cases"]:
        case["options"].update(size=[512, 768], steps=18)
        if refined:
            # Observed omissions in run 50519759209: red eyes, jewelry, long gloves
            # and the ornamental purple costume. Keep the prompt short for CLIP.
            case["prompt"] = ("Adult dark elf woman, red eyes, silver ponytail, gold braid and earrings, "
                              "purple high-collar jacket, gold embroidery, long gloves, split skirt, "
                              "dark leggings, purple boots, cel shading")
            case["options"]["steps"] = 18
    return spec

def quality_manifest():
    """One selected profile, two distinct seeds, identical model/settings.
    This is a bounded intermediate-resolution trial, not the final 1024x1536 output.
    """
    spec = preview_manifest("geometry", refined=True)
    spec["profiles"][0]["config"].update(ip_scale=.90, control_scale=.95)
    case = spec["cases"][0]
    case["seeds"] = [137, 42]
    case["prompt"] = ("Adult dark brown skinned elf, red eyes, detailed silver ponytail, gold braid, earrings, "
                      "closed dark purple high collar jacket, small gold embroidery, purple gloves, "
                      "split purple skirt, dark leggings, purple boots, two tone cel shading")
    case["options"].update(size=[640,960], steps=24,
        negative_detail="pink skin, magenta skin, golden breastplate, yellow boots, white chest panel, long trailing ribbons")
    return spec

def plus_manifest():
    # Keep resolution, seeds, prompts and scales identical to quality_manifest.
    # Only the IP-Adapter variant and its embedding cache change.
    spec = quality_manifest()
    spec["profiles"][0]["id"] = "geometry_plus"
    spec["profiles"][0]["config"].update(ip_variant="plus", cache_identity_embeddings=True)
    return spec

def base_recovery_manifest(seed=42):
    """Single matched Base seed after the earlier two-seed runner failed."""
    if type(seed) is not int or seed not in (42,137):
        raise ValueError("Recovery seed must match the native Plus benchmark")
    spec=quality_manifest()
    spec["profiles"][0]["id"]="geometry_base_recovery"
    spec["cases"][0]["seeds"]=[seed]
    return spec


def detail_manifest():
    """One matched Plus seed: isolate revised description from adapter/model changes."""
    spec = plus_manifest()
    spec["profiles"][0]["id"] = "geometry_plus_detail"
    case = spec["cases"][0]
    case["seeds"] = [42]
    # Observed in run 50523857254: eyes rendered nearly black, braid and
    # earrings omitted, angular details in place of floral gold embroidery.
    # Put these priorities before other features in both CLIP encoders.
    case["prompt"] = ("Adult elf woman, warm brown skin, open crimson eyes, gold braided headband, "
                      "gold drop earrings, silver ponytail, closed purple jacket, floral gold embroidery, "
                      "fingerless gloves, split skirt, dark leggings, violet boots, crisp cel shading")
    case["options"]["negative_detail"] = ("black irises, closed eyes, pink skin, golden breastplate, "
                                          "malformed fingers, noisy outlines, trailing ribbons")
    return spec


def cached_manifest(variant):
    if variant not in ("base","plus"):
        raise ValueError("Choose Base or Plus")
    spec = plus_manifest() if variant == "plus" else quality_manifest()
    spec["profiles"][0]["config"].update(cache_identity_embeddings=True,cache_text_embeddings=True)
    return spec


def verify_assets():
    with Image.open(ROOT / "reference_assets/approved.png") as im:
        if im.mode != "RGBA" or im.size != (1024, 1536):
            raise ValueError("Invalid approved reference")
        b = im.getchannel("A").getbbox()
        if not b or min(b[0], b[1], im.width-b[2], im.height-b[3]) < 96:
            raise ValueError("Reference lacks an adequate transparent margin")
    with Image.open(ROOT / "reference_assets/approved_edges.png") as im:
        if im.size != (1024, 1536) or not im.getbbox() or im.getpixel((0,0)) != (0,0,0):
            raise ValueError("Invalid Canny control map")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", choices=(*PROFILES, "baseline,identity", "geometry,variation"))
    p.add_argument("--refined", action="store_true")
    p.add_argument("--quality", action="store_true")
    p.add_argument("--plus", action="store_true")
    p.add_argument("--detail", action="store_true", help="Matched single-seed Plus detail correction trial")
    p.add_argument("--base-recovery", action="store_true", help="One matched Base seed per runner")
    p.add_argument("--recovery-seed", type=int, choices=(42,137), default=None)
    p.add_argument("--cache-text", action="store_true", help="Explicit experimental cache for both text and reference")
    p.add_argument("--soft-budget-seconds", type=float, default=None, help="Keep completed candidates before CI timeout")
    args = p.parse_args()
    if args.recovery_seed is not None and not args.base_recovery:
        p.error("--recovery-seed requires --base-recovery")
    if args.base_recovery and (not args.quality or args.plus or args.detail or args.cache_text):
        p.error("--base-recovery requires only --quality")
    if args.detail and (not args.plus or args.cache_text):
        p.error("--detail requires --plus and excludes --cache-text for controlled comparison")
    if args.cache_text and not (args.quality or args.plus):
        p.error("--cache-text requires --quality or --plus")
    verify_assets()
    report = probe()
    (ROOT / "ci-reference-preflight.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)
    if report.get("error") or not report.get("native_bf16") or report["available_gib"] < 12:
        raise RuntimeError("Combined SDXL adapters require native BF16 and at least 12 GiB available RAM for this CPU trial")
    if (args.quality or args.plus) and args.profile != "geometry":
        raise ValueError("Quality mode uses the reviewed geometry profile")
    spec = plus_manifest() if args.plus else quality_manifest() if args.quality else preview_manifest(args.profile, refined=args.refined)
    if args.base_recovery:
        spec = base_recovery_manifest(args.recovery_seed or 42)
    if args.detail:
        spec = detail_manifest()
    if args.cache_text:
        spec = cached_manifest("plus" if args.plus else "base")
    manifest = ROOT / "ci-reference-manifest.json"
    manifest.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    rows = run_manifest(manifest, ROOT / "ci-reference", max_seconds=args.soft_budget_seconds)
    expected = len(spec["profiles"]) * sum(len(case.get("seeds", [42])) for case in spec["cases"])
    # Publish review and stability evidence even for partial runs, before failing CI.
    audit = inspect_results(ROOT / "reference_assets/approved.png", [ROOT / "ci-reference/results.json"])
    (ROOT / "ci-reference/review_queue.json").write_text(json.dumps(audit, indent=2))
    stability = stability_report(ROOT / "reference_assets/approved.png", ROOT / "ci-reference/results.json")
    (ROOT / "ci-reference/stability.json").write_text(json.dumps(stability, indent=2))
    if len(rows) != expected or any("error" in row or "image" not in row for row in rows):
        raise RuntimeError("Reference inference did not complete; preserved completed candidates in results.json")
    configs = {p["id"]: p["config"] for p in spec["profiles"]}
    for row in rows:
        scales = row["actual"]["adapter_scales"]
        cfg = configs[row["profile"]]
        if scales["identity"] != cfg["ip_scale"] or scales["control"] != cfg["control_scale"]:
            raise RuntimeError("Reported conditioning scales do not match the requested profile")
    if args.plus:
        if any(r["actual"]["ip_variant"] != "plus" for r in rows):
            raise RuntimeError("Plus variant was not observed")
        if len(rows) > 1 and not rows[1]["actual"]["timing"]["identity_embeddings_reused"]:
            raise RuntimeError("Warm image-embedding cache was not observed")
    if args.cache_text:
        for name in ("text_embeddings_reused","identity_embeddings_reused"):
            if rows[0]["actual"]["timing"][name] is not False or rows[1]["actual"]["timing"][name] is not True:
                raise RuntimeError(f"Expected cold/warm cache observation: {name}")
    if len(rows) > 1 and not all(row["actual"]["timing"]["pipeline_reused"] for row in rows[1:]):
        raise RuntimeError("Compatible second profile unexpectedly reloaded its pipeline")


if __name__ == "__main__":
    main()
