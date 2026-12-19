import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from PIL import Image

from local_engine import EngineConfig, LocalEngine
from reference_trial import quality_manifest, plus_manifest
from reference_stability import report
from lora_dataset import plan_dataset
from test_graphics_generation import Factory, FakeCuda, FakeGenerator

class EmbedFactory(Factory):
    def __init__(self):
        super().__init__()
        self.encodes=[]
    def __call__(self, *args):
        run = super().__call__(*args)
        def prepare_ip_adapter_image_embeds(**kwargs):
            self.encodes.append(kwargs)
            return [object()]
        run.prepare_ip_adapter_image_embeds=prepare_ip_adapter_image_embeds
        return run

class StabilityTests(unittest.TestCase):
    def test_plus_is_explicit_and_settings_unchanged(self):
        base, plus = quality_manifest(), plus_manifest()
        self.assertEqual(base["cases"],plus["cases"])
        self.assertEqual(plus["profiles"][0]["config"]["ip_variant"],"plus")
        self.assertTrue(plus["profiles"][0]["config"]["cache_identity_embeddings"])
        with self.assertRaises(ValueError):
            EngineConfig(family="sd15",ip_variant="plus")

    def test_cache_reuse_and_invalidation(self):
        f=EmbedFactory()
        fake=SimpleNamespace(cuda=FakeCuda(0),Generator=FakeGenerator,inference_mode=nullcontext)
        e=LocalEngine(EngineConfig(cache_identity_embeddings=True),fake,f)
        options=dict(size=(64,64),steps=2,identity=Image.new("RGB",(32,64),"purple"))
        e.render("elf",seed=1,**options)
        self.assertFalse(e.last_run["timing"]["identity_embeddings_reused"])
        e.render("elf",seed=2,**options)
        self.assertTrue(e.last_run["timing"]["identity_embeddings_reused"])
        self.assertEqual(len(f.encodes),1)
        self.assertNotIn("ip_adapter_image",f.calls[-1])
        self.assertIs(f.calls[0]["ip_adapter_image_embeds"],f.calls[1]["ip_adapter_image_embeds"])
        e.render("elf",seed=3,guidance_scale=1,**options)
        self.assertEqual(len(f.encodes),2)
        self.assertFalse(f.encodes[-1]["do_classifier_free_guidance"])
        options["identity"]=Image.new("RGB",(32,64),"red")
        e.render("elf",seed=4,**options)
        self.assertEqual(len(f.encodes),3)
        e.close()
        e.render("elf",seed=5,**options)
        self.assertEqual(len(f.encodes),4)

    def test_seed_pair_conditioning_and_hashes(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            a=Image.new("RGBA",(64,96)); a.paste("purple",(16,8,48,88))
            b=a.copy(); b.paste("gold",(18,20,30,40))
            ref=root/"ref.png"; a.save(ref)
            h=hashlib.sha256(ref.read_bytes()).hexdigest()
            rows=[]
            for i,im in enumerate((a,b)):
                p=root/("s%d.png"%i); im.save(p)
                digest=hashlib.sha256(p.read_bytes()).hexdigest()
                actual={"family":"sdxl","model":"test","size":[64,96],"steps":2,"device":"cpu","dtype":"float32",
                        "mode":"text","scheduler":"default","scheduler_class":"test","adapter_scales":{"identity":.85},
                        "conditioning":{"prompt":"elf"},"style_profile":"test","single_character":True,
                        "timing":{"pipeline_reused":bool(i),"load_seconds":10 if i==0 else 0,"inference_seconds":5}}
                rows.append({"profile":"geometry","case":"elf","seed":i+1,"purpose":"art_candidate",
                             "actual":actual,"asset_sha256":{"identity":h},"image":p.name,"image_sha256":digest,
                             "matte":{"image":p.name,"source_sha256":digest,"candidate_sha256":digest}})
            p=root/"results.json"; p.write_text(json.dumps(rows))
            r=report(ref,p)
            self.assertEqual(r["same_settings_distinct_seed_pairs"],1)
            self.assertEqual(r["same_settings_timing"][0]["load_seconds_saved"],10)
            self.assertFalse(r["pairwise_reports"][0]["identical_candidate_bytes"])
            rows[1]["actual"]["conditioning"]["prompt"]="different"
            p.write_text(json.dumps(rows)); self.assertEqual(report(ref,p)["same_settings_distinct_seed_pairs"],0)
            rows[1]["asset_sha256"]["identity"]="bad";p.write_text(json.dumps(rows))
            self.assertEqual(report(ref,p)["usable_count"],1)

    def test_unapproved_lora_candidate_cannot_enter_dataset(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); Image.new("RGB",(128,192),"purple").save(root/"a.png")
            row={"file":"a.png","rights":"owned","permission_note":"test","group":"a","caption":"elf",
                 "approved_for_training":False}
            with self.assertRaisesRegex(ValueError,"not authorized"):
                plan_dataset([row,row],root)

if __name__=="__main__":
    unittest.main()
