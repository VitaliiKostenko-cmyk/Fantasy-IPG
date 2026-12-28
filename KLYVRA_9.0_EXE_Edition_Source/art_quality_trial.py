"""Pretrained original art A/B; no reference, no training, no quality claim."""
import argparse
import json
from pathlib import Path
from cpu_preflight import probe
from local_engine import EngineConfig, LocalEngine
from art_options import ArtOptions
from art_studio import render_art

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True)
    root=Path(p.parse_args().output)
    root.mkdir(parents=True,exist_ok=True)
    report=probe()
    (root/"preflight.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
    if report.get("error"):
        raise RuntimeError(report["error"])
    engine=LocalEngine(EngineConfig(family="sdxl",model="cagliostrolab/animagine-xl-3.1",
        cpu_dtype=report["selected_dtype"],scheduler="euler_ancestral"))
    try:
        folder,info=render_art(engine,
            "original adult fantasy town guard woman, practical indigo and ochre medieval tunic, fitted trousers, leather boots, short cape, auburn braided hair, full body, relaxed balanced stance, expressive mature face, clean confident linework, flat two-tone cel shading, hand-painted 2D roleplaying game illustration, neutral plain backdrop",
            None,"image",root,lambda s:print(s,flush=True),
            options=ArtOptions((640,960),"png","detail",757,"anime"))
        print(json.dumps({"folder":str(folder),"refinement":info["refinement"]["status"],"art_review":"pending"}),flush=True)
        if info["refinement"]["status"]!="complete":
            raise RuntimeError("Detail pass incomplete; first result retained")
    finally:
        engine.release()

if __name__=="__main__":main()
