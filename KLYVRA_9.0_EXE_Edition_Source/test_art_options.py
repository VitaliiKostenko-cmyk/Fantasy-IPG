import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image,ImageDraw
from art_options import ArtOptions,parse_options,plan_canvas,native_canvas,check_export_memory,save_export,canvas_image
from art_studio import render_art,export_sprite
from studio_dialog import parse_art
from studio_assets import SpriteLibrary
from test_studio_assets import create

class Engine:
    def __init__(self,fail=False):
        self.calls=[];self.last_run={};self.fail=fail;self.released=False
    def diagnostics(self):return {"free_gib":8}
    def render(self,prompt,status,**kw):
        self.calls.append(kw)
        if self.fail and len(self.calls)==2:raise RuntimeError("out of memory")
        size=kw.get("size",(512,768))
        self.last_run={"size":list(size),"seed":kw.get("seed") if kw.get("seed") is not None else 42}
        out=Image.new("RGB",size,"white")
        ImageDraw.Draw(out).rectangle((size[0]//4,size[1]//4,size[0]//2,3*size[1]//4),fill="navy")
        return out
    def release(self):self.released=True

class ArtOptionsTests(unittest.TestCase):
    def setUp(self):
        self.d=tempfile.TemporaryDirectory();self.addCleanup(self.d.cleanup);self.root=Path(self.d.name)
    def test_commands(self):
        action,args=parse_art("Згенеруй зображення 1919×1081 WebP деталізація seed 42: оригінальний ліс")
        self.assertEqual(action,"image");self.assertEqual(args[1],ArtOptions((1919,1081),"webp","detail",42))
        self.assertEqual(parse_art("Згенеруй спрайт 1200x1800 PNG anime: стражниця в обладунку")[0],"sprite_format")
        self.assertEqual(parse_art("Експортуй спрайт abcdef: 3840x2160 TIFF")[0],"sprite_export")
        for text in ("0x512 png","512x512 png jpeg","500x500 seed -1","500x500 unknown"):
            with self.assertRaises(ValueError):parse_options(text)
    def test_native_and_export_separation(self):
        for size in ((3840,2160),(1080,1920),(777,777),(6000,450),(450,6000),(1,1)):
            native=plan_canvas(Engine(),ArtOptions(size),detail_pass=True)
            self.assertTrue(all(64<=x<=1536 and x%64==0 for x in native))
            self.assertLessEqual(native[0]*native[1],930_000)
        with self.assertRaises(ValueError):check_export_memory((100000,100000),available_gib=2)
        check_export_memory((3840,2160),available_gib=2)
    def test_formats_exact_and_alpha(self):
        im=Image.new("RGBA",(80,100));ImageDraw.Draw(im).rectangle((20,20,59,79),fill="navy")
        for fmt in ("png","webp","jpeg","tiff","bmp"):
            p,report=save_export(im,self.root,ArtOptions((302,177),fmt),alpha=True)
            with Image.open(p) as stored:
                self.assertEqual(stored.size,(302,177))
                self.assertEqual(stored.format,report["format"])
                if fmt in ("png","webp","tiff"):
                    self.assertEqual(stored.convert("RGBA").getchannel("A").getextrema(),(0,255))
                    self.assertTrue(report["alpha_preserved"])
                else:
                    self.assertTrue(report["alpha_flattened"])
                    self.assertEqual(stored.convert("RGB").getpixel((0,0)),(255,255,255))
        self.assertEqual(canvas_image(im,(1,2000),alpha=True).size,(1,2000))
    def test_two_stage_quality_real_contract(self):
        eng=Engine();opts=ArtOptions((1919,1081),"webp","detail",123)
        folder,report=render_art(eng,"original forest",None,"image",self.root,options=opts)
        self.assertEqual(len(eng.calls),2)
        self.assertEqual(eng.calls[0]["steps"],38)
        self.assertEqual(eng.calls[0]["seed"],123)
        self.assertEqual(eng.calls[1]["seed"],123)
        self.assertEqual(eng.calls[1]["strength"],.30)
        self.assertEqual(report["refinement"]["status"],"complete")
        self.assertTrue((folder/"first_pass.png").is_file())
        self.assertEqual(report["export"]["size"],[1919,1081])
        self.assertTrue(report["export"]["resampled"])
    def test_reference_output_exact_and_hash(self):
        ref=self.root/"ref.png";Image.new("RGB",(333,444),"white").save(ref)
        eng=Engine();opts=ArtOptions((1200,600),"jpeg","balanced",15)
        folder,report=render_art(eng,"original landscape",ref,"image",self.root/"out",options=opts)
        self.assertEqual(eng.calls[0]["reference"].size,eng.calls[0]["size"])
        self.assertEqual(len(eng.calls),1)
        self.assertEqual(report["export"]["size"],[1200,600])
        self.assertTrue(report["reference_sha256"])
    def test_fallback_recorded(self):
        eng=Engine(fail=True)
        folder,report=render_art(eng,"original forest",None,"image",self.root,options=ArtOptions((901,603)))
        self.assertTrue(eng.released);self.assertEqual(report["refinement"]["status"],"fallback")
        self.assertTrue((folder/"image.png").is_file())
        self.assertTrue((folder/report["export"]["file"]).is_file())
    def test_sprite_export_does_not_change_candidate(self):
        lib=SpriteLibrary(self.root/"sprites",self.root/"reviews.json",None)
        r=lib.record(create(lib.output),"original sprite")
        folder,report=export_sprite(lib,r["id"],ArtOptions((433,280),"webp"),self.root/"exports")
        self.assertEqual(report["source_status"],"review")
        self.assertEqual(lib.get(r["id"])[0]["sha256"],r["sha256"])
        with Image.open(folder/report["file"]) as im:self.assertEqual(im.size,(433,280))
    def test_bad_export_keeps_native(self):
        eng=Engine()
        with patch("art_options.save_export",side_effect=MemoryError("RAM")):
            folder,report=render_art(eng,"original forest",None,"image",self.root,options=ArtOptions((333,444),"png","balanced"))
        self.assertTrue((folder/"image.png").is_file());self.assertIn("export_error",report)


class CheckpointChoiceTests(unittest.TestCase):
    def test_automatic_and_custom_checkpoint(self):
        from simple import SimpleApp
        from local_engine import EngineConfig
        import os
        class EngineStub:
            def __init__(self,config,output=None):self.config=config;self.released=0
            def release(self):self.released+=1
        app=SimpleApp.__new__(SimpleApp)
        app.engine=None;app.trial_weight_sha=None;app.output=None
        with patch.dict(os.environ,{},clear=True),patch("simple.LocalEngine",EngineStub):
            engine=app.get_engine("sprite")
            self.assertEqual(engine.config.model,"cagliostrolab/animagine-xl-3.1")
            self.assertEqual(engine.config.scheduler,"euler_ancestral")
            self.assertEqual(app.get_engine("image").config.model,EngineConfig.from_env().model)
            self.assertEqual(engine.config.scheduler,"dpmpp_2m_karras")
            self.assertEqual(app.get_engine("image","anime").config.model,"cagliostrolab/animagine-xl-3.1")
            from dataclasses import replace
            with tempfile.TemporaryDirectory() as tmp:
                weights=Path(tmp)/"test.safetensors";weights.touch()
                engine.config=replace(engine.config,lora=str(weights))
                self.assertEqual(app.get_engine("image").config.model,"cagliostrolab/animagine-xl-3.1")
                with self.assertRaises(ValueError):app.get_engine("image","general")
            app.engine=None
            with patch.dict(os.environ,{"KLYVRA_GRAPHICS_MODEL":"custom/checkpoint"}):
                self.assertEqual(app.get_engine("sprite").config.model,"custom/checkpoint")
                with self.assertRaises(ValueError):app.get_engine("image","general")


class SpriteDetailTests(unittest.TestCase):
    def test_guard_rejects_drift_and_accepts_stable_silhouette(self):
        from art_options import refine_sprite_detail
        first=Image.new("RGBA",(128,128))
        ImageDraw.Draw(first).rectangle((32,10,92,117),fill="navy")
        class SpriteEngine(Engine):
            def __init__(self,drift):super().__init__();self.drift=drift
            def matte_candidate(self,im):
                result=Image.new("RGBA",first.size)
                offset=16 if self.drift else 0
                ImageDraw.Draw(result).rectangle((32+offset,10,92+offset,117),fill="blue")
                return result,"test",{"passed":True,"issues":[]},[]
        for drift in (False,True):
            engine=SpriteEngine(drift)
            result,audit=refine_sprite_detail(engine,"original guard",first,first,lambda _:None,lambda:False,42)
            self.assertEqual(audit["status"],"rejected" if drift else "complete")
            self.assertEqual(result is None,drift)
            self.assertEqual(engine.calls[0]["strength"],.25)

class ArtV9MemoryTests(unittest.TestCase):
    def test_native_canvas_tight_gpu_budget(self):
        class Gpu:
            def __init__(self,free,total):self.free=free;self.total=total
            def diagnostics(self):return {'device':'cuda','free_gib':self.free,'total_gib':self.total}
        options=ArtOptions((1800,2700),'png','detail')
        for free,total,cap in [(0,8,400000),(3,4,400000),(2,8,550000),(5,6,550000)]:
            w,h=plan_canvas(Gpu(free,total),options,detail_pass=True)
            self.assertLessEqual(w*h,cap)
            self.assertEqual(options.size,(1800,2700))
