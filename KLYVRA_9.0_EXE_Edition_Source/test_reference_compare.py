import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from PIL import Image
from reference_compare import compare, compare_detail
from reference_review import inspect_results
from reference_trial import quality_manifest, plus_manifest
from local_engine import EngineConfig
from dataclasses import asdict

class ReferenceCompareTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.ref = self.root/"approved.png"
        self.control = self.root/"approved_edges.png"
        self.im = Image.new("RGBA",(640,960))
        self.im.paste("purple",(220,80,420,880))
        self.im.save(self.ref)
        Image.new("RGB",(640,960),"black").save(self.control)
        self.paths = {}
        for variant, spec in (("base",quality_manifest()),("plus",plus_manifest())):
            folder=self.root/variant; folder.mkdir()
            rows=[]
            for index,seed in enumerate((137,42)):
                path=folder/f"{seed}.png"; self.im.save(path)
                cfg=asdict(EngineConfig(**spec["profiles"][0]["config"]))
                c=spec["cases"][0]
                actual={"seed":seed,"family":"sdxl","model":"test","size":[640,960],"steps":24,
                        "device":"cpu","dtype":"bfloat16","mode":"text","scheduler":"dpmpp_2m_karras",
                        "scheduler_class":"Test","adapter_scales":{"identity":.9,"control":.95,"lora":None},
                        "conditioning":{"prompt":"elf"},"style_profile":"test","single_character":True,
                        "attempts":1,"recovery":None,"ip_variant":variant,
                        "timing":{"pipeline_reused":bool(index),"load_seconds":0 if index else 10,
                                  "inference_seconds":7, "identity_embeddings_reused":variant=="plus" and bool(index)}}
                digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
                sha=digest(path)
                rows.append(dict(profile=variant,case=c["id"],seed=seed,purpose="art_candidate",
                                 prompt=c["prompt"],config=cfg,requested_options={**c["options"],"identity":"approved.png","control":"approved_edges.png"},
                                 requested_postprocess={"matte":True,"layout":True},
                                 asset_sha256={"identity":digest(self.ref),"control":digest(self.control)},
                                 actual=actual,image=path.name,image_sha256=sha,
                                 matte={"image":path.name,"source_sha256":sha,"candidate_sha256":sha}))
            p=folder/"results.json";p.write_text(json.dumps(rows));self.paths[variant]=p

    def run_compare(self):
        return compare(self.ref,self.control,self.paths["base"],self.paths["plus"])

    def modify(self,variant,fn):
        p=self.paths[variant];r=json.loads(p.read_text());fn(r);p.write_text(json.dumps(r))

    def test_matched_seeds_and_legacy_base(self):
        def remove(rows):
            for row in rows:
                row["actual"].pop("ip_variant")
                row["config"].pop("ip_variant")
                row["config"].pop("cache_identity_embeddings")
        self.modify("base",remove)
        report=self.run_compare()
        self.assertEqual(report["matched_seed_count"],2)
        self.assertEqual(report["base_stability"]["same_settings_timing"][0]["load_seconds_saved"],10)
        self.assertFalse(report["pairs"][0]["approved_for_training"])

    def test_settings_mismatch(self):
        self.modify("plus",lambda r:r[0]["actual"]["conditioning"].update(prompt="other"))
        with self.assertRaisesRegex(ValueError,"Uncontrolled settings"):
            self.run_compare()

    def test_legacy_checkout_provenance_explicit_only(self):
        self.modify("base",lambda rows:[r.pop("asset_sha256") for r in rows])
        with self.assertRaisesRegex(ValueError,"asset hashes"):
            self.run_compare()
        proof={"base_commit":"base","plus_commit":"plus","base_run_id":1,"plus_run_id":2,"assets":{}}
        for k,p in (("identity",self.ref),("control",self.control)):
            data=p.read_bytes()
            proof["assets"][k]={"path":p.name,"sha256":hashlib.sha256(data).hexdigest(),
                                "git_blob_sha":hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()}
        r=compare(self.ref,self.control,self.paths["base"],self.paths["plus"],legacy_base_provenance=proof)
        self.assertEqual(r["pairs"][0]["base_asset_evidence"],"operator_verified_checkout_assets_no_runtime_hashes")
        proof["assets"]["control"]["git_blob_sha"]="wrong"
        with self.assertRaisesRegex(ValueError,"Legacy checkout provenance"):
            compare(self.ref,self.control,self.paths["base"],self.paths["plus"],legacy_base_provenance=proof)

    def test_missing_control_hash(self):
        self.modify("plus",lambda r:r[0]["asset_sha256"].pop("control"))
        with self.assertRaisesRegex(ValueError,"asset hashes"):
            self.run_compare()

    def test_missing_seed(self):
        self.modify("plus",lambda r:r.pop())
        with self.assertRaisesRegex(ValueError,"same cases and seeds"):
            self.run_compare()

    def test_upscaled_preview_not_native(self):
        self.modify("base",lambda r:r[0]["actual"].update(size=[512,768]))
        with self.assertRaisesRegex(ValueError,"Not native"):
            self.run_compare()

    def test_layout_provenance_and_tamper(self):
        p = self.paths["base"]
        row = json.loads(p.read_text())[0]
        path = p.parent/"layout.png"
        # Verify that a 640x960 canvas has a separate reported native size.
        self.im.save(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.modify("base", lambda r:r[0].update(layout={"image":path.name,
                  "size":[640,960],"candidate_sha256":digest,
                  "source_sha256":row["matte"]["candidate_sha256"]}))
        item=inspect_results(self.ref,[p])["candidates"][0]
        self.assertTrue(item["verified_layout"]["resampled_layout"])
        self.assertEqual(item["verified_layout"]["canvas_size"],[640,960])
        with path.open("ab") as f: f.write(b"tampered")
        item=inspect_results(self.ref,[p])["candidates"][0]
        self.assertIn("Layout hash",item["layout_error"])
        self.assertNotIn("verified_layout",item)
        self.assertEqual(item["status"],"needs_review")

    def test_prompt_detail_comparison(self):
        original=self.paths["plus"]
        folder=self.root/"detail"; folder.mkdir()
        rows=json.loads(original.read_text())
        row=rows[1]
        for file in {row["image"],row["matte"]["image"]}:
            (folder/file).write_bytes((original.parent/file).read_bytes())
        row["prompt"]="red eyes"
        row["requested_options"]["negative_detail"]="closed eyes"
        row["actual"]["conditioning"]["prompt"]="red eyes"
        p=folder/"results.json";p.write_text(json.dumps([row]))
        audit=compare_detail(self.ref,self.control,original,p)
        self.assertEqual(audit["matched_seed_count"],1)
        self.assertFalse(audit["pairs"][0]["approved_for_training"])
        row["actual"]["steps"]=12;p.write_text(json.dumps([row]))
        with self.assertRaisesRegex(ValueError,"Uncontrolled non-prompt"):
            compare_detail(self.ref,self.control,original,p)

    def test_partial_base_recovery_and_tampered_candidate(self):
        p=self.paths["base"]
        self.modify("base", lambda rows:rows.pop(0))
        with self.assertRaisesRegex(ValueError,"same cases and seeds"):
            self.run_compare()
        audit=compare(self.ref,self.control,p,self.paths["plus"],allow_partial=True)
        self.assertEqual(audit["matched_seed_count"],1)
        self.assertFalse(audit["coverage"]["complete"])
        self.assertEqual(audit["coverage"]["plus_only"],[["reference_comparison",137]])
        # An explicit partial flag is never a way to bypass artifact verification.
        self.modify("base",lambda rows:rows[0]["matte"].update(candidate_sha256="invalid"))
        with self.assertRaisesRegex(ValueError,"Unusable"):
            compare(self.ref,self.control,p,self.paths["plus"],allow_partial=True)

    def test_wrong_variant(self):
        self.modify("plus",lambda r:r[0]["actual"].update(ip_variant="base"))
        with self.assertRaisesRegex(ValueError,"Wrong adapter"):
            self.run_compare()

if __name__=="__main__":
    unittest.main()
