import hashlib,json,tempfile,unittest
from pathlib import Path
from PIL import Image,ImageDraw
from head_detail_repair import repair_head,repairable,patch_selection
from studio_sprite_qc import apply_draft_detail_gate,inspect_sprite
from local_engine import LocalEngine,EngineConfig,GenerationCancelled
from test_studio_1010 import figure
from unittest.mock import patch
from studio_lora import TrainingStudio

class FakeRepair:
    last_run={"mode":"edit","device":"test"}
    def __init__(self,noop=False):self.noop=noop;self.calls=[]
    def render(self,prompt,status,**opts):
        self.calls.append((prompt,opts))
        crop=opts["reference"]
        if self.noop:return crop.copy()
        out=Image.new("RGBA",crop.size)
        d=ImageDraw.Draw(out)
        for y in range(0,crop.height,3):
            for x in range(0,crop.width,3):
                d.rectangle((x,y,x+2,y+2),fill=((x*19+y*3)%256,(y*31+x*3)%256,(x*7+y*29)%256,255))
        return out

class HeadRepair(unittest.TestCase):
    def setUp(self):
        self.im=figure()
        self.qc=apply_draft_detail_gate(self.im,inspect_sprite(self.im))
        self.assertTrue(repairable(self.qc))
    def test_geometry_and_acceptance(self):
        e=FakeRepair()
        out,qc,mask,audit=repair_head(e,self.im,self.qc,"adult traveler, warm brown skin, amber eyes",seed=19)
        self.assertTrue(audit["applied"]);self.assertTrue(qc["passed"])
        self.assertEqual(out.getchannel("A").tobytes(),self.im.getchannel("A").tobytes())
        self.assertEqual(audit["outside_mask_changed_pixels"],0)
        self.assertTrue(all(a==b for a,b,m in zip(self.im.getdata(),out.getdata(),mask.getdata()) if not m))
        self.assertLess(mask.getbbox()[3],self.qc["bbox"][1]+.26*(self.qc["bbox"][3]-self.qc["bbox"][1]))
        self.assertEqual(e.calls[0][1]["size"],(512,512))
        self.assertNotIn("control",e.calls[0][1]);self.assertNotIn("identity",e.calls[0][1])
        self.assertFalse(audit["approved_for_training"])
    def test_no_change_preserves_original(self):
        out,qc,mask,audit=repair_head(FakeRepair(True),self.im,self.qc,"adult traveler",seed=19)
        self.assertFalse(audit["applied"]);self.assertFalse(qc["passed"])
        self.assertEqual(out.tobytes(),self.im.tobytes())
    def test_other_defects_ineligible(self):
        other=dict(self.qc,issues=self.qc["issues"]+["clipped_or_no_margin"])
        self.assertFalse(repairable(other))
        with self.assertRaises(ValueError):patch_selection(self.im,other)
    def test_cancel(self):
        with self.assertRaises(GenerationCancelled):
            repair_head(FakeRepair(),self.im,self.qc,"adult traveler",seed=19,stop=lambda:True)
    def test_original_margin_padding_is_exact_and_clipping_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);studio=TrainingStudio(root/'lora')
            src=Image.new("RGBA",(300,450));draw=ImageDraw.Draw(src)
            draw.ellipse((110,1,190,85),fill="#e1a578")
            draw.rectangle((95,80,205,285),fill="#394b70")
            draw.rectangle((100,285,146,448),fill="#492c3a")
            draw.rectangle((154,285,200,448),fill="#492c3a")
            p=root/'complete.png';src.save(p)
            self.assertEqual(inspect_sprite(src)["issues"],["clipped_or_no_margin"])
            row=studio.stage(p,"original-one","original complete traveler")
            self.assertFalse(row["approved_for_training"])
            prep=row["source_preprocess"];pad=prep["pad_pixels"]
            out=Image.open(studio.root/row["file"]).convert("RGBA")
            self.assertEqual(out.crop((pad,pad,pad+src.width,pad+src.height)).tobytes(),src.tobytes())
            studio.review(row["sample_id"],"owned","Synthetic test only")
            self.assertEqual(studio.status()["eligible_sample_count"],1)
            draw=ImageDraw.Draw(src);draw.rectangle((110,0,190,2),fill="#e1a578")
            p=root/'clipped.png';src.save(p)
            with self.assertRaises(ValueError):studio.stage(p,"other","clipped traveler")
    def test_optional_approved_bundle(self):
        import shutil
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);refs=root/'refs';refs.mkdir()
            base=Path(__file__).parent/'reference_assets'
            for name in ("approved.png","approved_training.json"):shutil.copy2(base/name,refs/name)
            from test_sdxl import sample
            src=refs/'second.png';sample().save(src)
            sha=hashlib.sha256(src.read_bytes()).hexdigest()
            rec={"file":"second.png","sha256":sha,"original_source_sha256":sha,
                 "role":"original_single_character","source_family":"synthetic_independent",
                 "caption":"original fixture","approved_for_training":True,
                 "rights":"owned","permission_note":"fixture only","reviewer":"test"}
            (refs/'approved_additional_training.json').write_text(json.dumps({"schema":1,"references":[rec]}))
            studio=TrainingStudio(root/'lora',refs)
            self.assertEqual(len(studio.seed_all()),2)
            self.assertTrue(studio.status()["ready_for_training"])
            self.assertEqual(len(studio.seed_all()),2)
            self.assertEqual(len(studio.load()),2)
            src.write_bytes(src.read_bytes()+b'tamper')
            with self.assertRaises(ValueError):studio.seed_all()
    def test_checked_persists_original_and_mask(self):
        from head_detail_repair import repair_head as real_repair
        with tempfile.TemporaryDirectory() as t:
            e=LocalEngine(EngineConfig(),output=t)
            e.last_run={"composition_draft":True,"mode":"edit"}
            # First render is the draft; repair uses a controlled local fixture.
            fake=FakeRepair()
            with patch.object(e,"render",side_effect=lambda *a,**k:fake.render(*a,**k) if "size" in k else self.im),patch.object(e,"matte_candidate",return_value=(self.im,"existing_alpha",self.qc,[])):
                path=e.generate_checked("adult traveler",draft=True,view="front",pose="neutral",seed=19,candidates=1)
            report=json.loads(path.with_suffix(".json").read_text())
            self.assertTrue(report["auto_head_repair"]["applied"])
            self.assertTrue(report["generation"]["composition_draft"])
            self.assertTrue(path.with_suffix(".raw.png").exists())
            self.assertTrue(path.with_suffix(".repair_mask.png").exists())
            self.assertTrue(path.with_suffix(".before_repair.png").exists())

class FantasyProportions(unittest.TestCase):
    def test_compact_adult_guide(self):
        from pose_guides import joints,HEAD_TOP,HEAD_HEIGHT,bone_lengths,POSES
        p=joints("neutral")
        ratio=(max(p[f"{side}_ankle"][1] for side in ("r","l"))+.39-HEAD_TOP)/HEAD_HEIGHT
        self.assertGreaterEqual(ratio,6.0)
        self.assertLessEqual(ratio,6.5)
        self.assertTrue(all(bone_lengths(joints(pose))==bone_lengths(p) for pose in POSES))
    def test_fantasy_draft_prompt(self):
        from local_engine import bounded_prompts
        from test_studio_1010 import Tok
        from types import SimpleNamespace
        r=bounded_prompts(SimpleNamespace(tokenizer=Tok(),tokenizer_2=Tok()),
                          "adult ranger, auburn hair, closed teal tunic",True,True,view="front",pose="neutral",draft=True)
        self.assertIn("medieval fantasy",r["prompt"])
        self.assertIn("shorter legs",r["prompt"])
        self.assertIn("fantasy RPG",r["prompt_2"])
        self.assertIn("elongated legs",r["negative_prompt"])
    def test_ground_shadow_flag_does_not_modify_picture(self):
        im=figure(detail=True)
        draw=ImageDraw.Draw(im)
        draw.rectangle((100,393,200,401), fill="#b2b0ae")
        baseline=im.tobytes()
        qc=apply_draft_detail_gate(im,inspect_sprite(im))
        self.assertIn("possible_ground_shadow",qc["issues"])
        self.assertFalse(qc["passed"])
        self.assertEqual(im.tobytes(),baseline)

if __name__=="__main__":unittest.main()
