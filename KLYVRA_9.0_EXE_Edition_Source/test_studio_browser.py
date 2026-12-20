"""Optional real Chromium integration regression, no AI weights needed."""
import os, shutil, tempfile, unittest
from pathlib import Path
from autonomous import browser_check
from graphics_engine import GraphicsEngine
from studio_assets import SpriteLibrary, digest
from test_studio_assets import create

@unittest.skipUnless(os.environ.get('KLYVRA_BROWSER_SMOKE')=='1','Chromium opt-in')
class StudioBrowserIntegration(unittest.TestCase):
    def test_install_and_restore_game(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            shutil.copytree(Path(__file__).parent/'game',root/'game')
            graphics=GraphicsEngine(root/'game')
            library=SpriteLibrary(root/'output',root/'review.json',graphics)
            before=digest(graphics.game)
            candidate=library.record(create(library.output),'Synthetic test fixture')
            library.review(candidate['id'],True)
            entry=library.install(candidate['id'],browser_check)
            self.assertNotEqual(before,entry['game_after'])
            self.assertEqual(digest(graphics.game),entry['game_after'])
            library.restore()
            self.assertEqual(digest(graphics.game),before)
            browser_check(graphics.game)
