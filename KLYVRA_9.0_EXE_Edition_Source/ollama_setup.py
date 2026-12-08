"""Start an existing local Ollama installation, without shell commands."""
import os, shutil, subprocess, time
from pathlib import Path

def find_ollama():
    explicit = os.environ.get('KLYVRA_OLLAMA')
    if explicit and Path(explicit).is_file(): return explicit
    found = shutil.which('ollama')
    if found: return found
    for root in (os.environ.get('LOCALAPPDATA'), os.environ.get('ProgramFiles')):
        if root:
            for relative in ('Programs/Ollama/ollama.exe', 'Ollama/ollama.exe'):
                p = Path(root)/relative
                if p.is_file(): return str(p)
    return None

def ensure_server(request, status):
    try: return request('/api/tags', timeout=3)
    except OSError: pass
    exe = find_ollama()
    if not exe: raise RuntimeError('Ollama не знайдено. Закрий KLYVRA та запусти KLYVRA.exe для автоматичного встановлення.')
    status('Автоматично запускаю Ollama…')
    env = dict(os.environ, OLLAMA_HOST='127.0.0.1:11434')
    subprocess.Popen([exe, 'serve'], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    for _ in range(30):
        try: return request('/api/tags', timeout=2)
        except OSError: time.sleep(1)
    raise RuntimeError('Ollama не відповідає після автоматичного запуску. Перевір журнал KLYVRA.')
