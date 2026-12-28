import unittest,tempfile
from pathlib import Path
from PIL import Image,ImageDraw
from guard_anchor_lab import repaired_guide,load_source,FRAME
from guard_view_lab import ANCHOR_TRIALS
class AnchorTests(unittest.TestCase):
    def test_guide_is_bounded(self):
        im=Image.new('RGB',FRAME,(247,205,243));d=ImageDraw.Draw(im)
        d.rectangle((110,610,220,945),fill=(80,32,149))
        # Same colour outside boot region: cannot get repainted.
        d.rectangle((120,100,220,200),fill=(80,32,149))
        d.rectangle((230,920,380,940),fill=(210,190,215))
        # Stay within expected selection area.
        d.rectangle((110,845,220,945),fill=(247,205,243))
        result,selection,info=repaired_guide(im)
        self.assertEqual(result.size,FRAME);self.assertEqual(selection.getpixel((180,150)),0)
        self.assertEqual(selection.getpixel((180,750)),255)
        self.assertTrue(info['outside_boot_unchanged_before_fit']);self.assertGreater(info['ground_guide_pixels'],0)
    def test_hash_gate(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);Image.new('RGB',FRAME).save(p/'raw.png');Image.new('RGB',(768,768)).save(p/'identity_full.png')
            with self.assertRaisesRegex(ValueError,'exact'):load_source(p)
    def test_ab_only_ip(self):
        a,b=(ANCHOR_TRIALS[k] for k in ("guard-anchor-edit","guard-anchor-ip"))
        for k in a:
            if k!='ip':self.assertEqual(a[k],b[k])
        self.assertFalse(a['ip']);self.assertTrue(b['ip'])

    def test_detail_trial_is_explicit(self):
        spec=ANCHOR_TRIALS["guard-anchor-detail"]
        self.assertEqual(spec["size"],FRAME)
        self.assertGreater(spec["steps"],ANCHOR_TRIALS["guard-anchor-edit"]["steps"])
        self.assertGreater(spec["strength"],ANCHOR_TRIALS["guard-anchor-edit"]["strength"])
        self.assertIn("expressive face",spec["prompt"])
        self.assertFalse(spec["ip"])
