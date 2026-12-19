"""Test actual prepared assets and conditioning plumbing, not artistic quality."""
import unittest
from PIL import Image
from local_engine import identity_canvas
from graphics_benchmark import candidate_gate
from reference_trial import PROFILES, preview_manifest, verify_assets, base_recovery_manifest, plus_manifest
from test_graphics_generation import Factory, engine

class ReferenceTrial(unittest.TestCase):
    def test_prepared_assets(self):
        verify_assets()
    def test_comparable_profiles(self):
        specs = [preview_manifest(p) for p in PROFILES]
        self.assertEqual(len({(s["profiles"][0]["config"]["ip_scale"],s["profiles"][0]["config"]["control_scale"]) for s in specs}),4)
        self.assertTrue(all(s["cases"] == specs[0]["cases"] for s in specs))
        self.assertEqual(specs[0]["cases"][0]["options"]["size"],[512,768])
    def test_split_base_is_matched_and_bounded(self):
        plus=plus_manifest()
        for seed in (42,137):
            spec=base_recovery_manifest(seed)
            self.assertEqual(spec['cases'][0]['seeds'],[seed])
            expected=dict(plus['cases'][0],seeds=[seed])
            self.assertEqual(spec['cases'][0],expected)
            for key in ('ip_scale','control_scale','scheduler','cpu_dtype','model_variant'):
                self.assertEqual(spec['profiles'][0]['config'][key],plus['profiles'][0]['config'][key])
        with self.assertRaises(ValueError):
            base_recovery_manifest(999)
    def test_identity_padding(self):
        im = Image.new("RGB",(20,40),"red")
        out = identity_canvas(im)
        self.assertEqual(out.size,(40,40))
        self.assertEqual(out.getpixel((20,0)),(255,0,0))
        self.assertEqual(out.getpixel((0,20)),(255,255,255))
    def test_control_padding_and_scales(self):
        f=Factory()
        e=engine(f,ip_scale=.85,control_scale=.95)
        e.render("adult elf",identity=Image.new("RGB",(20,40)),control=Image.new("RGB",(20,40),"white"),size=(64,64),steps=2)
        self.assertEqual(f.calls[-1]["image"].getpixel((0,0)),(0,0,0))
        self.assertEqual(f.calls[-1]["controlnet_conditioning_scale"],.95)
        self.assertEqual(e.last_run["adapter_scales"]["identity"],.85)
        self.assertEqual(e.last_run["adapter_scales"]["control"],.95)
    def test_cropped_and_multiple_rejected(self):
        im=Image.new("RGBA",(128,192))
        im.paste((255,0,0,255),(24,0,104,160))
        self.assertIn("foreground_touches_border",candidate_gate(im)["reasons"])
        im=Image.new("RGBA",(128,192))
        im.paste((255,0,0,255),(12,15,45,175))
        im.paste((255,0,0,255),(80,15,115,175))
        self.assertIn("multiple_or_missing_large_components",candidate_gate(im)["reasons"])
        im=Image.new("RGBA",(128,192))
        im.paste((255,0,0,255),(24,15,104,175))
        result=candidate_gate(im)
        self.assertEqual(result["status"],"needs_review")
        self.assertFalse(result["approved_for_training"])

if __name__ == "__main__":
    unittest.main()
