import unittest,tempfile,shutil,re,subprocess
from pathlib import Path
from PIL import Image
from layers import cut,install_layers,SIZE
class LayersTest(unittest.TestCase):
 def test_cut(self):
  im=Image.new('RGBA',(2,2),(1,2,3,128)); self.assertEqual(cut(im,Image.new('L',(2,2),128)).getpixel((0,0))[3],64)
 def test_mismatch(self):
  with self.assertRaises(ValueError):cut(Image.new('RGBA',(2,2)),Image.new('L',(1,1)))
 def test_install(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d); game=p/'game.html'; shutil.copyfile(next(Path('game').glob('*.html')),game); original=game.read_bytes(); im=Image.new('RGBA',SIZE); im.putpixel((10,10),(1,2,3,255)); im.save(p/'a.png'); backup=install_layers(game,p/'a.png',{'belt':p/'a.png'}); self.assertEqual(backup.read_bytes(),original); install_layers(game,p/'a.png',{'belt':p/'a.png'}); s=game.read_text(); self.assertEqual(s.count('id="layer-belt"'),1); self.assertEqual(s.count('id="klyvra-layer-controls"'),1)
   for i,js in enumerate(re.findall(r'<script[^>]*>(.*?)</script>',s,re.S)):
    f=p/f'{i}.js'; f.write_text(js); subprocess.run(['node','--check',str(f)],check=True)
 def test_reject(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'a.png'; Image.new('RGBA',(10,10)).save(p)
   with self.assertRaises(ValueError):install_layers('missing',p,{'belt':p})
