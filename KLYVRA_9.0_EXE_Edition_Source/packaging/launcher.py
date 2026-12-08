"""Frozen Windows entry point; AI stays in its independently repairable venv."""
import ctypes
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(sys.executable if getattr(sys, 'frozen', False) else __file__).resolve().parent
    if '--self-test' in sys.argv:
        return 0 if (root / 'START_WINDOWS.ps1').is_file() else 2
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
