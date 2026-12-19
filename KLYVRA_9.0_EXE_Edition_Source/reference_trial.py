"""Run one comparable, bounded CPU preview without modifying the full-quality manifest."""
import argparse
import json
from pathlib import Path
from PIL import Image
from cpu_preflight import probe
from graphics_benchmark import run_manifest

ROOT = Path(__file__).resolve().parent
PROFILES = ("baseline", "identity", "geometry", "variation")

def preview_manifest(profile):
    spec = json.loads((ROOT / "benchmark_reference_profiles.json").read_text(encoding="utf-8"))
    spec["profiles"] = [p for p in spec["profiles"] if p["id"] == profile]
    if len(spec["profiles"]) != 1:
        raise ValueError("Unknown or duplicate profile")
    spec["profiles"][0]["config"].update(cpu_dtype="bfloat16", model_variant="fp16")
    for case in spec["cases"]:
        case["options"].update(size=[512, 768], steps=18)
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
    p.add_argument("profile", choices=PROFILES)
    args = p.parse_args()
    verify_assets()
    report = probe()
    (ROOT / "ci-reference-preflight.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)
    if report.get("error") or not report.get("native_bf16") or report["available_gib"] < 12:
        raise RuntimeError("Combined SDXL adapters require native BF16 and at least 12 GiB available RAM for this CPU trial")
    spec = preview_manifest(args.profile)
    manifest = ROOT / "ci-reference-manifest.json"
    manifest.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    rows = run_manifest(manifest, ROOT / "ci-reference")
    if len(rows) != 1 or "error" in rows[0] or "image" not in rows[0]:
        raise RuntimeError("Reference inference did not complete; inspect results.json")
    scales = rows[0]["actual"]["adapter_scales"]
    cfg = spec["profiles"][0]["config"]
    if scales["identity"] != cfg["ip_scale"] or scales["control"] != cfg["control_scale"]:
        raise RuntimeError("Reported conditioning scales do not match the requested profile")

if __name__ == "__main__":
    main()
