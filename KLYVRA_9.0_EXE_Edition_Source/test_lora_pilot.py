import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
from lora_pilot import pilot_manifest,review

class PilotTests(unittest.TestCase):
    def test_manifest_has_no_reference(self):
        spec=pilot_manifest()
        for c in spec["cases"]:
            self.assertTrue(c["options"]["single_character"])
            self.assertFalse(set(c["options"])&{"reference","mask","identity","control"})
            self.assertTrue(c["matte"])

    def test_framing_v2_keeps_controlled_settings_and_no_reference(self):
        original=pilot_manifest(); revised=pilot_manifest(framing_v2=True)
        case=revised['cases'][0]; old=original['cases'][0]
        self.assertEqual(case['seeds'],old['seeds'])
        self.assertEqual(revised['profiles'][0]['config'],original['profiles'][0]['config'])
        self.assertIn('solid white',case['prompt'])
        self.assertIn('architecture',case['options']['negative_detail'])
        self.assertNotIn('cartographer',case['prompt'])
        self.assertEqual({k:v for k,v in case['options'].items() if k!='negative_detail'},
                         {k:v for k,v in old['options'].items() if k!='negative_detail'})
        self.assertFalse(set(case['options'])&{'reference','mask','identity','control'})
    def test_review_is_pending_and_verifies_assets(self):
        with TemporaryDirectory() as t:
            root=Path(t)
            raw=root/"raw.png";matte=root/"matte.png"
            im=Image.new("RGBA",(128,192))
            im.paste("purple",(30,10,98,182));im.save(raw);im.save(matte)
            h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
            row={"case":"human_cartographer","seed":137,"prompt":"test","asset_sha256":{},
                 "requested_options":{},"image":raw.name,"image_sha256":h(raw),
                 "actual":{"family":"sdxl","mode":"text","composition_draft":False,
                           "denoising_trace":[{"step":1}],"adapter_scales":{"control":None,"identity":None,"lora":None}},
                 "matte":{"image":matte.name,"source_sha256":h(raw),"candidate_sha256":h(matte)}}
            r=review(root,[row])
            self.assertEqual(r["records"][0]["status"],"needs_review")
            self.assertFalse(r["records"][0]["approved_for_training"])
            self.assertEqual(r["eligible_training_count"],0)
            row["quality_gate"]={"status":"rejected","reasons":["raw_frame_contact"]}
            self.assertEqual(review(root,[row])["records"][0]["status"],"rejected")
            row.pop("quality_gate")
            row["actual"]["composition_draft"]=True
            self.assertEqual(review(root,[row])["records"][0]["status"],"rejected")
            row["actual"]["composition_draft"]=False
            row["asset_sha256"]={"identity":"bad"}
            self.assertEqual(review(root,[row])["records"][0]["status"],"rejected")
            row["asset_sha256"]={}
            row["matte"]["candidate_sha256"]="bad"
            self.assertEqual(review(root,[row])["records"][0]["status"],"rejected")

if __name__=="__main__":unittest.main()
