"""Original spatial conditioning and aspect-correct LoRA training preparation."""
import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image,ImageChops,ImageDraw
from composition_draft import make_draft,DRAFT_VIEWS,DRAFT_POSES,DRAFT_REVISION
from local_engine import LocalEngine,EngineConfig
from studio_dialog import parse
from test_graphics_generation import engine,Factory
from test_sdxl import sample
from test_studio_106 import clipped
from lora_dataset import dataset_canvas,prepare
from studio_train import checked_dataset
from studio_lora import TrainingStudio

class DraftTests(unittest.TestCase):
    def test_all_original_drafts_have_safe_margin(self):
        hashes=set()
        for view in DRAFT_VIEWS:
            for pose in DRAFT_POSES:
                im=make_draft((640,960),view,pose)
                b=ImageChops.difference(im,Image.new("RGB",im.size,"white")).getbbox()
                self.assertGreaterEqual(min(b[0],b[1],640-b[2],960-b[3]),64)
                hashes.add(hashlib.sha256(im.tobytes()).hexdigest())
        self.assertEqual(len(hashes),6)
    def test_render_actual_draft_dimensions_and_hash(self):
        f=Factory();e=engine(f)
        im=e.render("original clothed courier",draft=True,view="front",pose="alert",
                    size=(384,576),steps=30,strength=.78,single_character=True,seed=42)
        self.assertEqual(im.size,(384,576))
        self.assertEqual(f.builds[-1][:3],("edit",False,False))
        self.assertNotIn("width",f.calls[-1]);self.assertNotIn("height",f.calls[-1])
        sketch=f.calls[-1]["image"]
        self.assertEqual(sketch.tobytes(),make_draft((384,576),"front","alert").tobytes())
        self.assertEqual(e.last_run["draft_pixel_sha256"],hashlib.sha256(sketch.tobytes()).hexdigest())
        self.assertEqual(e.last_run["draft_revision"],DRAFT_REVISION)
        self.assertEqual(e.last_run["img2img_strength"],.78)
    def test_invalid_draft_modes_and_locked_reference(self):
        f=Factory();e=engine(f)
        for opts in ({"view":"back","pose":"neutral"},{"view":"front","pose":"neutral","control":sample()},
                     {"view":"front","pose":"neutral","reference":sample()},{"view":"front","pose":"neutral","size":(640,384)}):
            with self.assertRaises(ValueError):e.render("courier",draft=True,single_character=True,**opts)
        self.assertFalse(f.calls)
    def test_directed_retry_uses_draft_but_never_external_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            e=LocalEngine(EngineConfig(),output=tmp)
            with patch.object(e,"render",side_effect=[clipped(),sample()]) as render:
                e.generate_checked("original clothed courier",view="threequarter",pose="neutral",seed=9)
            self.assertFalse(render.call_args_list[0].kwargs["draft"])
            retry=render.call_args_list[1].kwargs
            self.assertTrue(retry["draft"]);self.assertEqual(retry["steps"],30)
            self.assertIsNone(retry["reference"])
            with patch.object(e,"render",side_effect=[clipped(),sample()]) as render:
                e.generate_checked("original clothed courier",view="front",pose="neutral",reference=sample(),seed=9)
            self.assertTrue(all(not x.kwargs["draft"] for x in render.call_args_list))
    def test_dialog(self):
        self.assertEqual(parse("Згенеруй ракурс три-чверті поза стоячи ескіз: мандрівниця"),
                         ("draft_sprite",("threequarter","neutral","мандрівниця")))
        self.assertEqual(parse("Згенеруй ракурс спереду поза бойова OpenPose: лицар")[0],"directed_sprite")

class PortraitTraining(unittest.TestCase):
    def test_portrait_preparation_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);studio=TrainingStudio(root/"lora",Path(__file__).parent/"reference_assets");studio.seed()
            src=root/"other.png";sample().save(src)
            row=studio.stage(src,"independent_fixture","original clothed fantasy traveler")
            studio.review(row["sample_id"],"owned","fixture rights only")
            folder,audit=studio.prepare(768)
            self.assertEqual(audit["canvas_mode"],"portrait");self.assertEqual(audit["canvas"],[640,896])
            self.assertLessEqual(640*896,768*768)
            self.assertEqual(checked_dataset(folder)[0],768)
            for p in folder.glob("*/*.png"):
                with Image.open(p) as im:
                    self.assertEqual(im.size,(640,896))
                    box=ImageChops.difference(im.convert("RGB"),Image.new("RGB",im.size,"white")).getbbox()
                    self.assertGreater(min(box[0],box[1],640-box[2],896-box[3]),20)
            audit["canvas"]=[768,768];(folder/"dataset_audit.json").write_text(json.dumps(audit))
            with self.assertRaisesRegex(ValueError,"canvas"):checked_dataset(folder)
    def test_legacy_square_and_budget(self):
        for r in (512,768,1024):
            w,h=dataset_canvas(r,"portrait")
            self.assertLess(w,h);self.assertLessEqual(w*h,r*r)
            self.assertEqual(dataset_canvas(r), (r,r))
        with self.assertRaises(ValueError):dataset_canvas(768,"invalid")

if __name__=="__main__":unittest.main()
