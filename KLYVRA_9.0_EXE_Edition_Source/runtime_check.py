"""Runtime checks without downloading models or modifying the game."""
import os, shutil, json, importlib.util
from pathlib import Path

def launch_chromium(playwright):
    explicit=os.environ.get('KLYVRA_CHROMIUM')
    if explicit: return playwright.chromium.launch(executable_path=explicit)
    if Path(playwright.chromium.executable_path).is_file(): return playwright.chromium.launch()
    system=shutil.which('chromium') or shutil.which('chromium-browser')
    if system: return playwright.chromium.launch(executable_path=system)
    raise RuntimeError('Chromium missing: restart KLYVRA.exe')

def diagnose(*, art_only=False):
    from ollama_setup import find_ollama
    from quality_agent import hardware
    result={'ollama':str(find_ollama() or ''),'hardware':hardware()}
    if not art_only:
        result['node']=shutil.which('node')
        try:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as p:
                b=launch_chromium(p); b.close()
            result['browser']='ok'
        except Exception as e: result['browser']=str(e)
    result['modules']={m:importlib.util.find_spec(m) is not None for m in ('torch','diffusers','cv2','rembg','tkinter')}
    try:
        from local_engine import LocalEngine,EngineConfig,cpu_memory_budget
        cfg=EngineConfig.from_env()
        result['diffusion']={'family':cfg.family,'gpu':LocalEngine(cfg).diagnostics(),
                             'cpu_ram_estimate_gib':cpu_memory_budget(cfg),
                             'note':'Estimates only; no model weights loaded.'}
    except Exception as e:result['diffusion']={'error':str(e)}
    return result

if __name__=='__main__':
    print(json.dumps(diagnose(),ensure_ascii=False,indent=2))
    from autonomous import browser_check
    from developer_engine import DeveloperEngine
    dev=DeveloperEngine(Path(__file__).parent/'game')
    for n in dev.files():
        if n.endswith('.html'):
            p=dev.path(n); dev.validate(p,p.read_text(encoding='utf-8')); print(browser_check(p))
