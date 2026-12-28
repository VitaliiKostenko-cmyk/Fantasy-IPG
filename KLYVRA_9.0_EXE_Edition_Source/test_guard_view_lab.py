import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from PIL import Image
from local_engine import EngineConfig
from guard_view_lab import *
from test_original_design_lab import Tokenizer
from test_native_design_lab import picture,exact_mask

class GuardLabTests(unittest.TestCase):
    def test_matched_profile_conditions_and_token_budget(self):
        a,b=TRIALS["guard-text-profile"],TRIALS["guard-ip-profile"]
        self.assertEqual({k:v for k,v in a.items() if k!="ip"},{k:v for k,v in b.items() if k!="ip"})
        p=SimpleNamespace(tokenizer=Tokenizer(),tokenizer_2=Tokenizer())
        self.assertEqual(conditioning(p,"guard-text-profile"),conditioning(p,"guard-ip-profile"))
        p.tokenizer_2.model_max_length=8
        with self.assertRaises(ValueError):conditioning(p,"guard-ip-profile")

    def test_configuration_rejects_wrong_source_mode_scheduler_and_adapter(self):
        spec=TRIALS["guard-ip-profile"]
        args=("guard-ip-profile",spec["prompt"],None,picture(),spec["size"],spec["steps"],spec["seed"],.35,CFG)
        validate_request(EngineConfig(model=ANIME,scheduler=SCHEDULER,ip_scale=SCALE),*args)
        with self.assertRaises(ValueError):validate_request(EngineConfig(model=ANIME,scheduler=SCHEDULER),*args)
        with self.assertRaises(ValueError):validate_request(EngineConfig(model=ANIME,scheduler="default",ip_scale=SCALE),*args)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);picture().save(p/"raw.png");picture().save(p/"candidate.png")
            with self.assertRaisesRegex(ValueError,"hash"):load_parent(p)

    def test_actual_source_evidence_gate_and_release_before_segment(self):
        for trial in TRIALS:
            spec=TRIALS[trial]
            class Fake:
                released=False
                def render(self,prompt,status,**kw):
                    ref,ident=kw.get("reference"),kw.get("identity")
                    self.last_run=dict(family="sdxl",model=ANIME,mode=spec["mode"],seed=spec["seed"],size=spec["size"],
                        steps=spec["steps"],denoising_trace=[{}]*(int(spec["steps"]*spec["strength"]) if spec["mode"]=="edit" else spec["steps"]),
                        scheduler=SCHEDULER,scheduler_class="EulerAncestralDiscreteScheduler",guard_trial=trial,guard_revision=REVISION,
                        conditioning=dict(conditioning(SimpleNamespace(tokenizer=Tokenizer(),tokenizer_2=Tokenizer()),trial),guidance_scale=CFG),
                        reference_pixel_sha256=pixel_sha(ref) if ref is not None else None,
                        identity_pixel_sha256=pixel_sha(ident) if ident is not None else None,
                        img2img_strength=spec.get("strength"),adapter_scales={"identity":SCALE if spec["ip"] else None},
                        ip_variant="base" if spec["ip"] else None)
                    return picture(spec["size"])
                def release(self):self.released=True
            e=Fake()
            def seg(im):
                self.assertTrue(e.released)
                return exact_mask(im)
            with tempfile.TemporaryDirectory() as td:
                parent=picture(PARENT_SIZE);r=run_trial(e,trial,td,(parent,parent.convert("RGBA")),segmenter=seg)
                self.assertFalse(r["approved_for_game"]);self.assertFalse(r["approved_for_training"])
                self.assertFalse(r["view_verified"]);self.assertFalse(r["identity_verified"])
                changed=dict(r["actual"],identity_pixel_sha256="bad")
                with self.assertRaises(RuntimeError):
                    validate_actual(changed,trial,picture(spec["size"]),parent if spec["mode"]=="edit" else None,parent.crop(IDENTITY_BOX) if spec["ip"] else None)
if __name__=="__main__":unittest.main()
