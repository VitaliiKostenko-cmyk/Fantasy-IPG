"""Free-form router and real raster/desktop integration using an injected diffusion engine."""
import json
import queue
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image,ImageDraw
from natural_art import ArtRequest, ArtSession, route_message, infer_request, compose_edit, edit_strength
from art_options import ArtOptions
from studio_assets import SpriteLibrary,digest
from test_studio_assets import create

def route(text,kind=None,refs=0):
    action,args=route_message(text,bool(refs),kind,refs)
    return args[0] if action=="natural_art" else action

class NaturalRouterTests(unittest.TestCase):
    def test_create_without_commands(self):
        for message,kind in [
            ("Казковий ліс на світанку","image"),("Хочу срібний меч із сапфіром","equipment"),
            ("Намалюй мені дорослу ельфійку в костюмі","sprite"),
            ("Мені потрібен портрет ельфійки в плащі","image"),
            ("Створи локацію середньовічної таверни","image"),
            ("Зроби 2D-модель персонажа в обладунку","sprite"),
            ("Can you draw a mountain landscape?","image"),
        ]:
            with self.subTest(message=message):
                req=route(message);self.assertEqual((req.intent,req.kind),("new",kind))
        self.assertEqual(route("Хочу срібний меч із сапфіром").prompt,"срібний меч із сапфіром")
    def test_parameters_in_sentence(self):
        req=route("Намалюй горизонтальне місто на світанку у форматі WebP 1919x1081")
        self.assertEqual(req.options().size,(1919,1081));self.assertEqual(req.options().format,"webp")
        self.assertNotIn("1919",req.prompt);self.assertNotIn("WebP",req.prompt)
        self.assertEqual(route("Пейзаж у 4K").options().size,(3840,2160))
        self.assertEqual(route("Вертикальний портрет 9:16").options().size,(576,1024))
        with self.assertRaises(ValueError):route("Ліс 0x100")
    def test_context_and_reference_precedence(self):
        for message in ("Зроби плащ синім","Зроби її в іншій позі","Виправ анатомію","Додай золотий візерунок","Нехай її плащ буде синім"):
            self.assertEqual(route(message,"sprite").intent,"edit",message)
        self.assertEqual(route("Зміни обличчя","sprite",1).kind,"image")
        self.assertEqual(route("Зміни обличчя").intent,"missing_target")
        self.assertEqual(route("Ще раз","image").intent,"repeat")
        self.assertEqual(route("Покажи останнє зображення","image").intent,"show")
        self.assertEqual(route("Збережи у WebP 1920x1080","image").intent,"export")
        self.assertEqual(route("Прибери фон","image").intent,"matte")
        self.assertEqual(route("Зроби анімацію ходьби","sprite").intent,"motion")
        self.assertEqual(route("Зроби анімацію з цих кадрів",refs=2).intent,"animation")
        self.assertEqual(route("Оживи її","sprite").intent,"idle")
        self.assertEqual(route("Затверджую цей спрайт","sprite").intent,"approve")
    def test_no_unrelated_side_effect(self):
        for message in ("Як працює генерація?","Дякую","Чи можеш генерувати зображення?","Чи можеш згенерувати?"):
            self.assertEqual(route(message,"sprite"),"chat",message)
        for message in ("Створи гру Shopkeeper: Назва","Список проєктів","Виправ код","Розроби економіку"):
            self.assertEqual(route(message,"sprite"),"art_only",message)
        self.assertEqual(route("Навчи LoRA"),"lora_train")
        self.assertEqual(route("Додай референси LoRA guard: опис",refs=1),"lora_batch")
        self.assertEqual(route("Ось мій референс",refs=1).intent,"ask")
    def test_semantic_fallback_allowlist(self):
        req=ArtRequest("infer","image","синій плащ")
        def mocked(result):
            from chat_engine import MODEL
            def request(path,data=None,timeout=0):
                if path=="/api/tags":return {"models":[{"name":MODEL}]}
                self.assertEqual(data["format"],"json")
                self.assertEqual(data["options"]["num_gpu"],0)
                return {"message":{"content":json.dumps(result)}}
            return request
        chosen=infer_request(req,"sprite",False,request_fn=mocked({"intent":"edit","kind":"image"}))
        self.assertEqual((chosen.intent,chosen.kind,chosen.prompt),("edit","sprite",req.prompt))
        self.assertEqual(infer_request(req,"sprite",False,request_fn=mocked({"intent":"train","kind":"image"})).intent,"new")
        self.assertEqual(infer_request(req,"sprite",False,request_fn=lambda *a,**k:{"models":[]}).intent,"new")

class NaturalPipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        from simple import SimpleApp
        self.app=SimpleApp.__new__(SimpleApp)
        self.app.output=self.root/"out";self.app.output.mkdir()
        self.app.library=SpriteLibrary(self.app.output,self.root/"sprite.json",None)
        self.app.art_session=ArtSession(self.root/"context.json",self.app.output)
        self.app.stop=threading.Event();self.app.q=queue.Queue()
        self.app.trial_lora_base=None;self.app.engine=None
        self.calls=[]
        class Engine:
            last_run={}
            def render(engine,prompt,status,**kwargs):
                self.calls.append((prompt,kwargs))
                im=Image.new("RGB",kwargs.get("size",(128,128)),"white")
                ImageDraw.Draw(im).ellipse((im.width//4,im.height//4,im.width*3//4,im.height*3//4),fill="navy")
                engine.last_run={"seed":4,"model":"stub"}
                return im
            def diagnostics(engine):return {"free_gib":8}
        engine=Engine()
        self.app.get_engine=lambda *a:engine
        translation=patch("simple.translate_prompt",side_effect=lambda p,*a:p)
        translation.start();self.addCleanup(translation.stop)
    def submit(self,text,refs=()):
        ctx=self.app.art_session.load()
        action,args=route_message(text,bool(refs),ctx["kind"] if ctx else None,len(refs))
        return self.app.perform(action,args,list(refs),lambda _:None)
    def test_new_edit_retry_reopen_export_no_model(self):
        _,first=self.submit("Казковий ліс 320x240 чернетка")
        self.assertTrue(first.is_file());self.assertEqual(len(self.calls),1)
        original=self.app.art_session.checked();original_hash=digest(original["path"])
        # Simulate a restart, loading the active result rather than selecting an unrelated sprite.
        self.app.art_session=ArtSession(self.root/"context.json",self.app.output)
        _,second=self.submit("Додай сонячне світло")
        self.assertNotEqual(first,second);self.assertEqual(len(self.calls),2)
        self.assertIsNotNone(self.calls[-1][1]["reference"])
        self.assertIn("сонячне",self.calls[-1][0]);self.assertEqual(digest(original["path"]),original_hash)
        _,third=self.submit("Ще раз");self.assertNotEqual(second,third);self.assertEqual(len(self.calls),3)
        _,export=self.submit("Збережи у WebP 123x187")
        self.assertEqual(len(self.calls),3)
        self.assertEqual(self.calls[1][1]["reference"],self.calls[2][1]["reference"])
        with Image.open(export) as im:self.assertEqual((im.size,im.format),((123,187),"WEBP"))
        self.assertEqual(self.app.art_session.checked()["spec"].size,(123,187))
        _,preview=self.submit("Покажи останнє зображення");self.assertEqual(preview,self.app.art_session.checked()["path"])
    def test_masked_palette_dialog_retries_immutable_inputs(self):
        source=self.root/"source.png";mask=self.root/"mask.png"
        Image.new("RGBA",(64,96),"orange").save(source)
        im=Image.new("L",(64,96),0);ImageDraw.Draw(im).rectangle((20,20,39,39),fill=255);im.save(mask)
        _,first=self.submit("Перефарбуй плащ у #386746 за маскою",[source,mask])
        row=self.app.art_session.checked()
        self.assertEqual(row["recipe"]["mode"],"local_edit")
        original_ptr=row["recipe"]["reference"];mask_ptr=row["recipe"]["mask"]
        self.assertEqual(len(self.calls),0)
        source.unlink();mask.unlink()
        _,second=self.submit("Ще раз")
        self.assertNotEqual(first,second)
        self.assertEqual(digest(first),digest(second))
        self.assertEqual(self.app.art_session.checked()["recipe"]["reference"],original_ptr)
        self.assertEqual(self.app.art_session.checked()["recipe"]["mask"]["sha256"],mask_ptr["sha256"])
        self.assertEqual(len(self.calls),0)
        _,undo=self.submit("undo");self.assertEqual(undo,first)
    def test_auto_mask_roundtrip_and_ambiguous_reference(self):
        from test_art_region import fixture
        ref=self.root/"cape.png";fixture().save(ref)
        _,first=self.submit("Change the short cape to forest green",[ref])
        self.assertTrue(first.is_file());self.assertEqual(len(self.calls),0)
        row=self.app.art_session.checked();recipe=row["recipe"]
        self.assertEqual(recipe["selection"]["target"],"cape")
        self.assertEqual(recipe["color"],"#386746")
        ref.unlink()
        _,second=self.submit("Ще раз")
        self.assertEqual(digest(first),digest(second));self.assertEqual(len(self.calls),0)
        bad=self.root/"blank.png";Image.new("RGB",(240,400),"white").save(bad)
        text,path=self.submit("Change the short cape to forest green",[bad])
        self.assertIsNone(path);self.assertIn("Нічого не змінено",text)
        self.assertEqual(self.app.art_session.checked()["path"],second)
    def test_attachment_is_target_not_previous_picture(self):
        self.submit("Ліс 320x240 чернетка")
        ref=self.root/"ref.png";Image.new("RGB",(64,96),"red").save(ref)
        _,second=self.submit("Зміни колір на синій",[ref])
        stored=self.app.art_session.resolve_pointer(self.app.art_session.checked()["recipe"]["reference"])
        self.assertNotEqual(stored,ref)
        with Image.open(stored) as im:self.assertEqual(im.convert("RGB").getpixel((0,0)),(255,0,0))
        ref.unlink()
        self.submit("Ще раз")
        self.assertEqual(self.app.art_session.resolve_pointer(self.app.art_session.checked()["recipe"]["reference"]),stored)
        self.assertTrue(second.is_file())
    def test_sprite_followup_tracks_correct_registered_parent(self):
        p=create(self.app.output);row=self.app.library.record(p,"original figure")
        self.app.remember_sprite(row,p)
        # Same visual context even if another candidate appears in the library.
        self.app.library.record(create(self.app.output),"unrelated")
        with patch.object(self.app,"generate",return_value=("done",p)) as gen:
            self.submit("Зроби плащ синім")
            self.assertEqual(gen.call_args.kwargs["parent"],row["id"])
            self.assertEqual(gen.call_args.kwargs["reference"],p.resolve())
            self.assertEqual(gen.call_args.kwargs["identity"],p.resolve())
        self.submit("Затверджую цей спрайт")
        self.assertEqual(self.app.library.get(row["id"])[0]["status"],"approved")
    def test_changed_context_stops_before_generation(self):
        self.submit("Ліс 320x240 чернетка")
        source=self.app.art_session.checked()["path"]
        Image.new("RGB",(64,64),"red").save(source)
        with self.assertRaises(ValueError):self.submit("Додай дерево")
        self.assertEqual(len(self.calls),1)
    def test_background_removal_preserves_original(self):
        self.submit("Щит 320x320 чернетка")
        row=self.app.art_session.checked();sha=digest(row["path"])
        _,result=self.submit("Прибери фон")
        with Image.open(result) as im:self.assertEqual(im.getchannel("A").getextrema(),(0,255))
        self.assertEqual(digest(row["path"]),sha)
        self.assertEqual(len(self.calls),1)

    def test_history_select_undo_repeat_original_text(self):
        _,first=self.submit("Казковий ліс 320x240 чернетка")
        _,variant=self.submit("Ще раз")
        self.assertIsNone(self.calls[-1][1]["reference"])
        self.assertNotEqual(first,variant)
        self.assertEqual(self.submit("Назад")[1],self.app.art_session.versions()[0][1]["path"])
        self.assertIn("Казковий",self.submit("Покажи варіанти")[0])
        self.assertEqual(self.submit("Вперед")[1],self.app.art_session.checked()["path"])
        self.submit("Покажи варіант 1")
        self.submit("Додай сонячне світло")
        self.assertEqual(len(self.app.art_session.versions()),3)
        self.assertEqual(self.app.art_session.resolve_pointer(self.app.art_session.checked()["recipe"]["reference"]),self.app.art_session.versions()[0][1]["path"])
    def test_roles_and_scope(self):
        ref=self.root/"ref.png";Image.new("RGB",(128,192),"red").save(ref)
        other=self.root/"other.png";Image.new("RGB",(128,192),"blue").save(other)
        msg,result=self.submit("Намалюй портрет", [ref,other])
        self.assertIsNone(result);self.assertIn("ролі",msg);self.assertEqual(len(self.calls),0)
        self.submit("Намалюй портрет за стилем референсу 128x192 чернетка",[ref])
        self.assertIsNone(self.calls[-1][1]["reference"])
        self.assertIsNotNone(self.calls[-1][1]["identity"])
        self.submit("Намалюй портрет. Перше — композиція, друге — зовнішність 128x192 чернетка",[ref,other])
        self.assertIsNotNone(self.calls[-1][1]["reference"]);self.assertIsNotNone(self.calls[-1][1]["identity"])
        self.submit("Трохи зміни освітлення");self.assertEqual(self.calls[-1][1]["strength"],.24)
        self.submit("Зміни ракурс");self.assertEqual(self.calls[-1][1]["strength"],.62)
    def test_history_migration_and_tampered_source(self):
        self.submit("Ліс 320x240 чернетка")
        original=self.app.art_session.checked()
        legacy={k:v for k,v in original.items() if k not in ("path","spec","recipe")};legacy["version"]=1
        self.app.art_session.state.write_text(json.dumps(legacy),encoding="utf-8")
        self.assertEqual(self.app.art_session.checked()["path"],original["path"])
        self.submit("Додай дерево")
        self.assertEqual(len(self.app.art_session.versions()),2)
        Image.new("RGB",(64,64),"white").save(original["path"])
        with self.assertRaises(ValueError):self.submit("Ще раз")
        with self.assertRaises(ValueError):self.submit("Назад")

class EditComposerTests(unittest.TestCase):
    def test_merge_validation(self):
        from chat_engine import MODEL
        def model(result):
            def invoke(path,data=None,timeout=0):
                if path=="/api/tags":return {"models":[{"name":MODEL}]}
                self.assertEqual(data["options"]["num_gpu"],0)
                self.assertIn("red cape",data["messages"][1]["content"])
                return {"message":{"content":json.dumps(result)}}
            return invoke
        self.assertEqual(compose_edit("blue cape","guard, red cape",request_fn=model({"prompt":"blue cape, guard"})),"blue cape, guard")
        self.assertIn("blue cape",compose_edit("blue cape","guard, red cape",request_fn=model({"command":"bad"})))
        self.assertEqual(edit_strength("Зміни ракурс"),.62)
        self.assertEqual(edit_strength("Трохи покращ обличчя"),.24)
        self.assertEqual(route("Плащ має бути синім","sprite").intent,"edit")

class LocalRouteTests(unittest.TestCase):
    def test_region_and_mask_routes(self):
        for message in ('Зміни тканину на зелену в області 2,3,40,50','Change cloth to green in region 2,3,40,50'):
            action,(req,)=route_message(message,True,'image',1)
            self.assertEqual(action,'natural_art');self.assertEqual(req.intent,'local_edit')
            self.assertEqual(req.region,(2,3,40,50))
        action,(req,)=route_message('Перефарбуй плащ у #386746 за маскою',True,'image',2)
        self.assertEqual(req.intent,'local_edit');self.assertTrue(req.masked)
        self.assertEqual(req.color,'#386746')
    def test_unsafe_global_recolor_requests_selection(self):
        req=route("Change the short cape to forest green, preserve uniform, seed 757","image")
        self.assertEqual(req.intent,"auto_local_edit");self.assertEqual(req.target,"cape")
        self.assertEqual(req.color,"#386746")
        self.assertEqual(route("Change the short cape to forest green, whole image","image").intent,"edit")
    def test_named_detail_routes_and_material_not_palette(self):
        req=route("Change hair to black","image")
        self.assertEqual((req.intent,req.target,req.color),("auto_local_edit","hair","#25262a"))
        req=route("Change the cape to green velvet","image")
        self.assertEqual((req.intent,req.target,req.color),("auto_local_edit","cape",None))
    def test_machine_parameters_not_in_conditioning(self):
        from natural_art import clean_visual_prompt
        self.assertEqual(clean_visual_prompt('green cape, seed 757'),'green cape')
        self.assertEqual(clean_visual_prompt('full figure 640x960 balanced seed 757'),'full figure')
