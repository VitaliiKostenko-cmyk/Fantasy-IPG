"""Bounded CPU health check for the pretrained SDXL CI smoke.

Estimates only: passing this check does not guarantee all of SDXL fits in RAM.
"""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter


def choose_dtype(available_gib, native_bf16):
    # Conservative free-memory budgets for full SDXL, not a model specification.
    if native_bf16 and available_gib >= 9:
        return "bfloat16"
    if available_gib >= 15:
        return "float32"
    raise RuntimeError("SDXL CPU smoke needs native BF16 and ~9 GiB available RAM, or ~15 GiB for FP32; use a GPU runner")


def available_ram():
    import psutil
    avail=psutil.virtual_memory().available
    try:
        limit=Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if limit!="max":
            current=int(Path("/sys/fs/cgroup/memory.current").read_text())
            avail=min(avail,max(0,int(limit)-current))
    except (OSError,ValueError):
        pass
    return avail/2**30


def probe():
    import torch
    try:
        flags=Path("/proc/cpuinfo").read_text().lower().split()
    except OSError:
        flags=[]
    native=any(x in flags for x in ("avx512_bf16","amx_bf16","bf16"))
    report={"available_gib":round(available_ram(),2),"native_bf16":native,
            "torch":torch.__version__, "threads":torch.get_num_threads(),
            "cores":os.cpu_count(),"cuda_available":torch.cuda.is_available()}
    try:
        dtype=choose_dtype(report["available_gib"],native)
        report["selected_dtype"]=dtype
        with torch.inference_mode():
            a=torch.randn((512,512),dtype=getattr(torch,dtype))
            start=perf_counter()
            for _ in range(3):
                b=a@a
            elapsed=perf_counter()-start
        report["matmul_seconds"]=round(elapsed,4)
        if not torch.isfinite(b).all() or elapsed>10:
            raise RuntimeError("CPU matrix probe failed or is too slow; SDXL smoke not started")
    except Exception as exc:
        report["error"]=str(exc)
    return report


def select_case(spec, profile_id):
    if not profile_id:
        return spec
    matches=[case for case in spec["cases"] if case.get("options",{}).get("profile_id")==profile_id]
    if len(matches)!=1:
        raise ValueError("Expected exactly one roster case: "+profile_id)
    return dict(spec,cases=matches)


def prepare_smoke(source, manifest, report_path, profile_id=None):
    report=probe()
    Path(report_path).write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report),flush=True)
    if "error" in report:
        raise RuntimeError(report["error"])
    spec=select_case(json.loads(Path(source).read_text(encoding="utf-8")),profile_id)
    for profile in spec["profiles"]:
        profile["config"]["cpu_dtype"]=report["selected_dtype"]
    Path(manifest).write_text(json.dumps(spec,indent=2),encoding="utf-8")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source");p.add_argument("manifest");p.add_argument("report")
    p.add_argument("--profile-id")
    a=p.parse_args()
    prepare_smoke(a.source,a.manifest,a.report,a.profile_id)
