"""Windows desktop smoke test: real Tk message submission, preview and persistence."""
import os,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
from chat_engine import ChatEngine
from memory_store import MemoryStore
from test_studio_assets import create

@unittest.skipUnless(os.getenv('KLYVRA_DESKTOP_SMOKE')=='1','Desktop opt-in')
class DesktopSmoke(unittest.TestCase):
    def test_message_and_preview(self):
        import tkinter as tk
        from simple import SimpleApp
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            chat=ChatEngine(MemoryStore(root/'dialog.json'))
            with patch('simple.ChatEngine',return_value=chat),patch('simple.ROOT',root),patch('simple.DATA',root/'data'),patch.dict(os.environ,{'KLYVRA_GRAPHICS_OUTPUT':str(root/'output')}):
                win=tk.Tk();win.withdraw()
                try:
                    app=SimpleApp(win)
                    row=app.library.record(create(app.library.output),'Desktop fixture')
                    def send(message):
                        app.entry.insert('1.0',message);app.submit()
                        deadline=time.monotonic()+8
                        while app.busy and time.monotonic()<deadline:
                            win.update();time.sleep(.02)
                        win.update()
                        self.assertFalse(app.busy,'Message worker did not complete')
                    send('Допомога')
                    self.assertIn('Виправ маскою',app.dialog.get('1.0','end'))
                    send('Покажи спрайт '+row['id'][:12])
                    self.assertEqual(len(app.previews),1)
                    self.assertIn(row['id'][:12],app.dialog.get('1.0','end'))
                    self.assertEqual(ChatEngine(MemoryStore(root/'dialog.json')).history[-2]['content'],'Покажи спрайт '+row['id'][:12])
                    self.assertIsNone(app.engine,'Preview must not load a model')
                    send('Затверджую спрайт '+row['id'][:12])
                    send('Створи анімацію спокою 8 FPS: '+row['id'][:12])
                    self.assertEqual(len(app.previews),2)
                    self.assertIsNotNone(app.animation_timer)
                    self.assertIsNone(app.engine,'Animation assembly must not load diffusion')
                    send('Експортуй спрайт '+row['id'][:12]+': 123x187 WebP')
                    from PIL import Image
                    exports=list((app.output/'exports').glob('*/export.webp'))
                    self.assertEqual(len(exports),1)
                    with Image.open(exports[0]) as exported:
                        self.assertEqual(exported.size,(123,187))
                    self.assertIsNone(app.engine,'Raster export must not load diffusion')
                    send('Список проєктів')
                    self.assertIn('лише з графікою',app.dialog.get('1.0','end'))
                    self.assertFalse((root/'data'/'Projects').exists())
                finally:win.destroy()
