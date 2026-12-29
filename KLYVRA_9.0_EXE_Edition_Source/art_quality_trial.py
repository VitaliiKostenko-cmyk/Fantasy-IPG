"""Pretrained original art dialog test; actual SDXL outputs, no quality claim."""
import argparse
import json
from pathlib import Path
import queue
import shutil
import threading
from cpu_preflight import probe
from local_engine import EngineConfig, LocalEngine
from natural_art import ArtSession, route_message
from studio_assets import SpriteLibrary, digest
from simple import SimpleApp

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True)
    p.add_argument("--text-only",action="store_true")
    args=p.parse_args()
    root=Path(args.output).resolve()
    root.mkdir(parents=True,exist_ok=True)
    report=probe()
    (root/"preflight.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
    if report.get("error"):
        raise RuntimeError(report["error"])
    engine=LocalEngine(EngineConfig(family="sdxl",model="cagliostrolab/animagine-xl-3.1",
        cpu_dtype=report["selected_dtype"],scheduler="euler_ancestral"))
    app=SimpleApp.__new__(SimpleApp)
    app.output=root/"outputs";app.output.mkdir()
    app.art_session=ArtSession(root/"context.json",app.output)
    app.library=SpriteLibrary(app.output,root/"sprites.json",None)
    app.stop=threading.Event();app.q=queue.Queue();app.engine=engine
    app.trial_lora_base=None;app.get_engine=lambda *args:engine

    def send(message):
        context=app.art_session.load()
        action,args=route_message(message,False,context["kind"] if context else None)
        if action!="natural_art":raise RuntimeError("Unexpected route: "+action)
        text,path=app.perform(action,args,[],lambda s:print(s,flush=True))
        print(text,flush=True)
        if not path or not path.is_file():raise RuntimeError("Missing actual output")
        return app.art_session.checked()

    try:
        first=send("Draw an anime illustration of an original adult fantasy town guard woman in a practical indigo and ochre medieval uniform, full figure, short cape, auburn braided hair, leather boots, relaxed stance, mature expressive face, clean 2D linework, flat cel shading, plain background, visible boots, generous margins, 640x960 balanced seed 757")
        shutil.copy2(first["path"],root/"01_original.png")
        first_report=json.loads((first["path"].parent/"report.json").read_text())
        (root/"01_generation.json").write_text(json.dumps(first_report,indent=2))
        if args.text_only:
            assert first_report["generation"]["mode"]=="text" and first_report["generation"]["denoising_trace"]
            (root/"summary.json").write_text(json.dumps({"status":"complete","first":first["sha256"],
                "art_review":"pending","mode":"pretrained SDXL text"},indent=2))
            return
        second=send("Change the short cape to forest green, whole image, preserve the medieval uniform, braided auburn hair and clean cel shading, seed 757")
        shutil.copy2(second["path"],root/"02_context_edit.png")
        second_report=json.loads((second["path"].parent/"report.json").read_text())
        (root/"02_generation.json").write_text(json.dumps(second_report,indent=2))
        assert second["recipe"]["reference"]["sha256"]==first["sha256"]
        assert digest(first["path"])==first["sha256"]
        assert first_report["generation"]["mode"]=="text"
        assert second_report["generation"]["mode"]=="edit"
        assert second_report["generation"]["denoising_trace"]
        assert first_report["generation"]["denoising_trace"]
        assert first["sha256"]!=second["sha256"]
        assert send("undo")["sha256"]==first["sha256"]
        assert send("redo")["sha256"]==second["sha256"]
        summary={"status":"complete","first":first["sha256"],"edit":second["sha256"],
                 "art_review":"pending","mode":"pretrained SDXL text and img2img","strength":second["recipe"]["strength"]}
        (root/"summary.json").write_text(json.dumps(summary,indent=2))
        print(json.dumps(summary),flush=True)
    finally:
        engine.release()

if __name__=="__main__":main()
