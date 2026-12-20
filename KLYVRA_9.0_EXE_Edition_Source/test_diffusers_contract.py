"""Optional runtime API check; no weights or GPU required."""
import importlib.util
import inspect
import os
import unittest

from local_engine import IP_WEIGHTS, MODELS

REQUIRED = os.environ.get("KLYVRA_REQUIRE_DIFFUSERS") == "1"


class DiffusersContract(unittest.TestCase):
    def test_pipeline_api(self):
        if not importlib.util.find_spec("diffusers"):
            if REQUIRED:
                self.fail("Required Diffusers not installed")
            self.skipTest("Diffusers not installed")
        import diffusers
        self.assertEqual(diffusers.__version__, "0.32.2")
        for family in MODELS:
            prefix = "StableDiffusionXL" if family == "sdxl" else "StableDiffusion"
            for controlled in (False, True):
                for mode, suffix in (("text","Pipeline"),("edit","Img2ImgPipeline"),("mask","InpaintPipeline")):
                    with self.subTest(family=family, controlled=controlled, mode=mode):
                        cls = getattr(diffusers, prefix + ("ControlNet" if controlled else "") + suffix)
                        params = inspect.signature(cls.__call__).parameters
                        for name in ("prompt", "negative_prompt", "generator", "callback_on_step_end", "ip_adapter_image"):
                            self.assertIn(name, params)
                        if mode != "edit" or controlled:
                            self.assertIn("height", params)
                            self.assertIn("width", params)
                        if controlled:
                            self.assertIn("controlnet_conditioning_scale", params)
                            self.assertIn("image" if mode == "text" else "control_image", params)
                        if mode == "mask":
                            self.assertIn("mask_image", params)
                        for method in ("load_lora_weights","set_adapters","load_ip_adapter","set_ip_adapter_scale",
                                       "enable_model_cpu_offload","enable_sequential_cpu_offload",
                                       "enable_vae_slicing","enable_vae_tiling"):
                            self.assertTrue(callable(getattr(cls, method, None)), method)
                        if family == "sdxl" and mode == "text":
                            self.assertIn("ip_adapter_image_embeds", params)
                            self.assertTrue({"prompt_embeds","negative_prompt_embeds","pooled_prompt_embeds","negative_pooled_prompt_embeds"} <= set(params))
                            prompt_params = inspect.signature(cls.encode_prompt).parameters
                            self.assertTrue({"prompt","prompt_2","negative_prompt","negative_prompt_2","device","num_images_per_prompt","do_classifier_free_guidance"} <= set(prompt_params))
                            embed_params = inspect.signature(cls.prepare_ip_adapter_image_embeds).parameters
                            self.assertTrue({"ip_adapter_image","ip_adapter_image_embeds","device","num_images_per_prompt","do_classifier_free_guidance"} <= set(embed_params))
        for subfolder, weight in IP_WEIGHTS.values():
            self.assertTrue(subfolder and weight.endswith(".safetensors"))


if __name__ == "__main__":
    unittest.main()

