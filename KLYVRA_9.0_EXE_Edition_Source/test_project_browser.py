"""Opt-in real Chromium checks (CI installs Chromium explicitly)."""
import os
import tempfile
import unittest
from pathlib import Path
from game_projects import Projects
from autonomous import browser_check

@unittest.skipUnless(os.getenv('KLYVRA_REQUIRE_GAME_BROWSER')=='1','Browser CI required')
class ProjectBrowserTests(unittest.TestCase):
    def test_both_genres(self):
        with tempfile.TemporaryDirectory() as d:
            projects=Projects(Path(d))
            for genre in ('shopkeeper','adventure'):
                with self.subTest(genre=genre):
                    row,game=projects.create(genre,'Play test')
                    self.assertEqual(browser_check(game/'index.html',genre),'Browser load passed')
