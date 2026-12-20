import json, shutil
from pathlib import Path
from uuid import uuid4

class MemoryStore:
    def __init__(self, path=None):
        self.path = Path(path) if path else Path.home()/'KLYVRA-data'/'dialog.json'
    def load(self):
        try:
            data=json.loads(self.path.read_text(encoding='utf-8'))
            if not isinstance(data,list): return []
            return [m for m in data if isinstance(m,dict) and m.get('role') in ('user','assistant') and isinstance(m.get('content'),str)][-100:]
        except (OSError,ValueError): return []
    def save(self, messages):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        if self.path.exists():
            try:
                previous=json.loads(self.path.read_text(encoding='utf-8'))
                if not isinstance(previous,list): raise ValueError('Invalid memory')
            except (ValueError,UnicodeError):
                # Keep corrupt data available for recovery instead of overwriting it silently.
                shutil.copy2(self.path,self.path.with_name(self.path.name+'.corrupt-'+uuid4().hex))
        tmp=self.path.with_name(self.path.name+'.'+uuid4().hex+'.tmp')
        try:
            tmp.write_text(json.dumps(messages[-100:],ensure_ascii=False),encoding='utf-8')
            tmp.replace(self.path)
        finally:
            tmp.unlink(missing_ok=True)
    def clear(self):
        self.path.unlink(missing_ok=True)
