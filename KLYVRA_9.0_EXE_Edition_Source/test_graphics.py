import unittest,tempfile,shutil
from pathlib import Path
from PIL import Image
from graphics_engine import GraphicsEngine
class GraphicsTests(unittest.TestCase):
    def test_install(self):
        with tempfile.TemporaryDirectory() as d:
            g=GraphicsEngine(d); shutil.copy2(Path(__file__).parent/'game'/g.game.name,g.game)
            old=g.game.read_bytes(); p=Path(d)/'sprite.png'; im=Image.new('RGBA',(20,30),(0,0,0,0)); im.putpixel((5,5),(255,0,0,255)); im.save(p)
            backup=g.install(p); self.assertEqual(backup.read_bytes(),old); self.assertNotEqual(g.game.read_bytes(),old); self.assertIn('function clothing',g.game.read_text(encoding='utf-8'))
    def test_opaque_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'opaque.png'; Image.new('RGB',(10,10)).save(p)
            with self.assertRaises(ValueError):GraphicsEngine(d).install(p)
