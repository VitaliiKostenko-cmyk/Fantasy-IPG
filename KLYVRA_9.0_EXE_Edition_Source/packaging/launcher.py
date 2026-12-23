"""Frozen Windows entry point; AI stays in its independently repairable venv."""
import ctypes
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(sys.executable if getattr(sys, 'frozen', False) else __file__).resolve().parent
    if '--self-test' in sys.argv:
        required = ('START_WINDOWS.ps1','simple.py','studio_assets.py','studio_dialog.py','game_projects.py','studio_refine.py','character_art.py','character_profiles.py','pose_guides.py','composition_draft.py','head_detail_repair.py','ground_shadow_repair.py','enclosed_gap_repair.py','wardrobe_layers.py','studio_lora.py','studio_train.py','studio_lora_compare.py','studio_gpu.py','reference_assets/approved.png','reference_assets/approved_edges.png','reference_assets/approved_training.json','local_engine.py','sprite_quality.py','studio_sprite_qc.py','sprite_composition.py','lora_dataset.py','lora_rejected_samples.json','requirements.txt','game/Fantasy_IPG_2_Alpha_004.html','node.exe')
        return 0 if all((root / name).is_file() for name in required) else 2
    script = root / 'START_WINDOWS.ps1'
    try:
        powershell = Path(os.environ['SystemRoot']) / 'System32/WindowsPowerShell/v1.0/powershell.exe'
        code = subprocess.call([str(powershell), '-NoProfile', '-STA', '-ExecutionPolicy', 'Bypass', '-File', str(script)], cwd=root, creationflags=subprocess.CREATE_NEW_CONSOLE)
        if code:
            ctypes.windll.user32.MessageBoxW(None, 'Setup failed. See the console and install.log in the selected runtime folder.', 'KLYVRA', 16)
        return code
    except Exception as exc:
        ctypes.windll.user32.MessageBoxW(None, str(exc), 'KLYVRA', 16)
        return 1

if __name__ == '__main__':
    sys.exit(main())
