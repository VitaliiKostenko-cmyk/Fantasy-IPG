import json,tempfile,unittest
from pathlib import Path
from PIL import Image,ImageDraw
from art_studio import render_art,export_animation,approved_frame
from studio_dialog import parse_art
from studio_assets import SpriteLibrary,digest
from studio_lora import TrainingStudio
from test_studio_assets import create

class ArtStudioTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
    def frame(self,n,size=(64,96),opaque=False):
        p=self.root/(str(n)+'.png')
        im=Image.new('RGBA',size,'white' if opaque else (0,0,0,0))
        ImageDraw.Draw(im).rectangle((15+n,15,35+n,75),fill='purple')
        im.save(p);return p
    def test_art_routes_exclude_project_operations(self):
        for command in ('Створи гру Shopkeeper: Назва','Список проєктів','Вибери проєкт legacy',
                        'Встанови спрайт aabbcc','Віднови спрайт','Продовжуй','Розроби економіку','Стан розробки'):
            self.assertEqual(parse_art(command)[0],'art_only',command)
        for command,expected in (
            ('Згенеруй зображення: сад','image'),('Намалюй фон лісу','image'),
            ('Згенеруй екіпірування: плащ','equipment'),('Згенеруй ельфійку в костюмі','generate'),
            ('Збери анімацію 8 FPS','animation'),('Створи анімацію спокою 8 FPS: aabbcc','idle'),
            ('Додай референси LoRA guard: костюм','lora_batch')):
            self.assertEqual(parse_art(command)[0],expected)
    def test_frame_sequence_exact_pixels_and_transparency(self):
        paths=[self.frame(0),self.frame(1),self.frame(2)]
        folder=export_animation(paths,8,self.root/'animations')
        report=json.loads((folder/'animation.json').read_text())
        self.assertEqual(report['frame_count'],3)
        self.assertEqual(report['duration_ms'],125)
        with Image.open(folder/'spritesheet.png') as sheet, Image.open(folder/'animation.png') as anim:
            self.assertEqual(anim.n_frames,3)
            for row,p in zip(report['frames'],paths):
                x,y,w,h=row['rect'];anim.seek(row['index'])
                with Image.open(p) as expected:
                    self.assertEqual(sheet.crop((x,y,x+w,y+h)).tobytes(),expected.tobytes())
                    self.assertEqual(anim.convert('RGBA').tobytes(),expected.tobytes())
                    self.assertEqual(anim.info['duration'],125)
        self.assertEqual(report['animation_sha256'],digest(folder/'animation.png'))
    def test_idle_is_translation_not_new_art(self):
        p=self.frame(0)
        folder=export_animation([p],8,self.root/'animations',idle=True)
        report=json.loads((folder/'animation.json').read_text())
        self.assertEqual(report['mode'],'idle_translation')
        with Image.open(folder/'animation.png') as im:
            self.assertEqual(im.n_frames,8)
            boxes=[]
            for i in range(im.n_frames):
                im.seek(i); boxes.append(im.convert('RGBA').getbbox())
            self.assertEqual(len({b[3] for b in boxes}),5)
    def test_repeat_frames_preserve_length(self):
        p=self.frame(0);q=self.frame(1)
        folder=export_animation([p,p,q],10,self.root/'animations')
        with Image.open(folder/'animation.png') as im:
            self.assertEqual(sum((im.seek(i),im.info['duration'])[1] for i in range(im.n_frames)),300)
    def test_reject_incompatible_or_tampered_frames(self):
        first=self.frame(0);other=self.frame(1,(80,96));opaque=self.frame(2,opaque=True)
        for pair in ((first,other),(first,opaque)):
            with self.assertRaises(ValueError):export_animation(pair,8,self.root/'anim')
        with self.assertRaises(ValueError):export_animation([first,first],8,self.root/'anim',expected_hashes=['0'*64]*2)
        with self.assertRaises(ValueError):export_animation([first],0,self.root/'anim',idle=True)
    def test_cancel_before_publishing(self):
        p=self.frame(0)
        with self.assertRaises(RuntimeError):export_animation([p],8,self.root/'anim',idle=True,stop=lambda:True)
        self.assertFalse((self.root/'anim').exists())
    def test_approved_only_animation_ids(self):
        lib=SpriteLibrary(self.root/'output',self.root/'state.json',None)
        row=lib.record(create(lib.output),'original fixture')
        with self.assertRaises(ValueError):approved_frame(lib,row['id'])
        lib.review(row['id'],True)
        p,h,_=approved_frame(lib,row['id']);self.assertEqual(digest(p),h)
    def test_equipment_and_background_contract(self):
        class Engine:
            last_run={'seed':4}
            def render(self,prompt,status,**opts):
                self.prompt=prompt;self.opts=opts
                im=Image.new('RGB',(128,128),'white')
                ImageDraw.Draw(im).rectangle((30,15,70,110),fill='#8050af')
                return im
        engine=Engine()
        folder,info=render_art(engine,'forest',None,'image',self.root/'art')
        self.assertFalse(engine.opts['sprite'])
        self.assertFalse((folder/'equipment.png').exists())
        folder,info=render_art(engine,'shield',None,'equipment',self.root/'art')
        self.assertIn('single isolated',engine.prompt);self.assertEqual(info['matte'],'candidate')
        with Image.open(folder/'equipment.png') as im:self.assertEqual(im.getchannel('A').getextrema(),(0,255))
    def test_equipment_failed_matte_keeps_raw(self):
        class Engine:
            last_run={}
            def render(self,*a,**k):return Image.new('RGB',(64,96),'white')
        folder,report=render_art(Engine(),'shield',None,'equipment',self.root/'art')
        self.assertEqual(report['matte'],'needs_manual_repair')
        self.assertTrue((folder/'image.png').exists());self.assertFalse((folder/'equipment.png').exists())
    def test_batch_training_refs_not_approved_or_trained(self):
        from simple import SimpleApp
        import threading,queue
        studio=TrainingStudio(self.root/'training')
        refs=[create(self.root)]
        app=SimpleApp.__new__(SimpleApp);app.stop=threading.Event();app.q=queue.Queue()
        app.training_studio=lambda:studio
        text,_=app.perform('lora_batch',('family','original adult costume'),refs,lambda _:None)
        self.assertIn('Навчання не запущене',text)
        self.assertEqual(len(studio.load()),1)
        self.assertFalse(studio.load()[0]['approved_for_training'])
    def test_direct_game_dispatch_blocked(self):
        from simple import SimpleApp
        app=SimpleApp.__new__(SimpleApp)
        result,_=app.perform('project_create',('shopkeeper','game'),[],lambda _:None)
        self.assertIn('лише з графікою',result)

class BoundedArtTests(unittest.TestCase):
    def test_protected_pixels_alpha_and_retry_source(self):
        from art_studio import render_local_art
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'source.png'
            im=Image.new('RGBA',(100,120),(140,70,40,255))
            im.putpixel((25,25),(0,0,0,0));im.save(source);h=digest(source)
            class Engine:
                last_run={'mode':'mask','model':'test stub'}
                def render(self,prompt,status,**kw):
                    self.kw=kw
                    return Image.new('RGBA',kw['reference'].size,'green')
            engine=Engine()
            folder,report=render_local_art(engine,'green cloth',source,root/'out',region=(20,20,60,70))
            with Image.open(folder/'image.png') as result:
                self.assertEqual(result.getpixel((0,0)),im.getpixel((0,0)))
                self.assertEqual(result.getpixel((25,25)),im.getpixel((25,25)))
                self.assertEqual(result.getpixel((40,40)),(0,128,0,255))
                self.assertEqual(result.getchannel('A').tobytes(),im.getchannel('A').tobytes())
            self.assertEqual(report['outside_mask_changed_pixels'],0)
            self.assertEqual(digest(source),h)
            self.assertIsNotNone(engine.kw['mask'])
            self.assertEqual(engine.kw['size'],(448,512))
    def test_palette_and_invalid_mask(self):
        from art_studio import render_local_art
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'source.png'
            Image.new('RGBA',(48,48),'orange').save(source)
            folder,report=render_local_art(None,'green',source,root/'out',region=(4,5,20,30),color='#386746')
            with Image.open(folder/'image.png') as result:
                r,g,b,a=result.getpixel((10,10))
                self.assertGreater(g,r);self.assertGreater(g,b)
                self.assertEqual(result.getpixel((0,0)),(255,165,0,255))
            self.assertEqual(report['generation']['mode'],'palette')
            with self.assertRaises(ValueError):
                render_local_art(None,'green',source,root/'out',region=(4,5,60,30),color='#386746')
            with self.assertRaises(ValueError):
                render_local_art(None,'green',source,root/'out',mask=Image.new('L',(48,48)),color='#386746')
