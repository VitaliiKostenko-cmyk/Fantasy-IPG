import unittest
from PIL import Image, ImageChops
from costume_detail_lab import source, compose, BOX, detail_mask

class CostumeDetailTests(unittest.TestCase):
    def test_control_and_exact_alpha(self):
        im=source()
        crop=im.crop(BOX)
        rendered=Image.new("RGB", crop.size, "#edba91")
        result,mask,metrics=compose(im,rendered)
        self.assertEqual(result.getchannel("A").tobytes(),im.getchannel("A").tobytes())
        self.assertGreater(metrics["changed_rgb_pixels"],100)
        self.assertTrue(metrics["unchanged_outside_mask"])
        self.assertEqual(mask.crop((0,0,BOX[0],im.height)).getbbox(),None)
        self.assertEqual(mask.crop((BOX[2],0,im.width,im.height)).getbbox(),None)
        self.assertEqual(ImageChops.multiply(detail_mask(crop),crop.getchannel("A").point(lambda v:255 if v<245 else 0)).getbbox(),None)
    def test_no_evidence_on_noop_or_wrong_dimensions(self):
        im=source()
        with self.assertRaises(RuntimeError):compose(im,im.crop(BOX))
        with self.assertRaises(ValueError):compose(im, Image.new("RGB",(64,64)))

    def test_unloaded_engine_release_does_not_load_torch(self):
        from local_engine import LocalEngine, EngineConfig
        engine=LocalEngine(EngineConfig())
        from unittest.mock import Mock
        engine.torch=Mock(side_effect=AssertionError("unexpected torch initialization"))
        engine.release()
        engine.torch.assert_not_called()
        self.assertIsNone(engine._torch)
