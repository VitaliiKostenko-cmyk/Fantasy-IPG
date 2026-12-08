import unittest
from local_engine import generation_settings
class SettingsTests(unittest.TestCase):
    def test_cpu(self): self.assertEqual(generation_settings(0,'портрет')['width'],512)
    def test_portrait(self): self.assertEqual(generation_settings(8,'портрет')['height'],768)
    def test_landscape(self): self.assertEqual(generation_settings(6,'пейзаж')['width'],768)
    def test_low_memory(self): self.assertEqual(generation_settings(4,'пейзаж')['width'],512)
if __name__=='__main__': unittest.main()
