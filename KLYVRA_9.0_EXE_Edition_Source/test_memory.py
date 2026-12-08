import unittest,tempfile
from pathlib import Path
from memory_store import MemoryStore
from chat_engine import ChatEngine
from unittest.mock import patch
class MemoryTests(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            s=MemoryStore(Path(d)/'dialog.json'); m=[{'role':'user','content':'Привіт'}]; s.save(m); self.assertEqual(s.load(),m); s.clear(); self.assertEqual(s.load(),[])
    def test_corrupt(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'dialog.json'; p.write_text('{'); self.assertEqual(MemoryStore(p).load(),[])
    def test_limit(self):
        with tempfile.TemporaryDirectory() as d:
            s=MemoryStore(Path(d)/'dialog.json'); s.save([{'role':'user','content':str(i)} for i in range(120)]); self.assertEqual(len(s.load()),100)
    def test_chat_persistence(self):
        with tempfile.TemporaryDirectory() as d:
            s=MemoryStore(Path(d)/'dialog.json'); c=ChatEngine(s)
            with patch('chat_engine.request',side_effect=[{'models':[{'name':'qwen2.5:1.5b'}]},{'message':{'content':'Вітаю'}}]):
                self.assertEqual(c.chat('Привіт',lambda x:None),'Вітаю')
            self.assertEqual(ChatEngine(s).history[-1]['content'],'Вітаю')
