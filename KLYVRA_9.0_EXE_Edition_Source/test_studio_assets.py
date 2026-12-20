import json, tempfile, unittest, uuid, shutil
from pathlib import Path
from unittest.mock import patch
from PIL import Image,ImageDraw
from studio_assets import SpriteLibrary, digest
from graphics_engine import GraphicsEngine
from studio_dialog import parse, translate_prompt
from studio_sprite_qc import inspect_sprite

def create(root,passed=True):
    p=root/(uuid.uuid4().hex+'.png')
    im=Image.new('RGBA',(128,192))
    if passed:
        d=ImageDraw.Draw(im);d.rectangle((35,12,92,176),fill='#8040cf');d.rectangle((35,60,92,94),fill='#e8b755')
    im.save(p)
    report=inspect_sprite(im);report['candidate_sha256']=digest(p)
    p.with_suffix('.json').write_text(json.dumps(report),encoding='utf-8')
    return p

class SpriteSession(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.game=self.root/'game';self.game.mkdir();self.graphics=GraphicsEngine(self.game)
        self.graphics.game.write_text('<body><svg id="nairis"><image href="old-image"/></svg></body>',encoding='utf-8')
        self.store=SpriteLibrary(self.root/'output',self.root/'review.json',self.graphics)
        self.before=digest(self.graphics.game)
    def tearDown(self):self.temp.cleanup()
    def record(self,passed=True):
        path=create(self.store.output,passed);return self.store.record(path,'Ельфійка')
    def test_persist_approval_and_restore(self):
        r=self.record();cid=r['id']
        recreated=SpriteLibrary(self.store.output,self.store.state,self.graphics)
        self.assertEqual(recreated.get(cid[:8])[0]['status'],'review')
        with self.assertRaises(ValueError):recreated.install(cid,lambda p:None)
        recreated.review(cid,True)
        entry=recreated.install(cid,lambda p:None)
        self.assertNotEqual(digest(self.graphics.game),self.before)
        self.assertEqual(entry['game_before'],self.before)
        self.assertFalse(recreated.get(cid)[0]['review']['training_approval'])
        recreated.restore();self.assertEqual(digest(self.graphics.game),self.before)
    def test_technical_rejection(self):
        row=self.record(False)
        self.assertEqual(row['status'],'technical_rejected')
        with self.assertRaises(ValueError): self.store.review(row['id'],True)
    def test_tampering(self):
        row=self.record();self.store.review(row['id'],True)
        path=self.store.output/row['file']; path.write_bytes(path.read_bytes()+b'tamper')
        with self.assertRaisesRegex(ValueError,'змінений'):self.store.install(row['id'],lambda p:None)
        self.assertEqual(digest(self.graphics.game),self.before)
    def test_report_tampering(self):
        row=self.record();path=self.store.output/row['file']
        path.with_suffix('.json').write_text('{}',encoding='utf-8')
        with self.assertRaises(ValueError): self.store.review(row['id'],True)
    def test_browser_failure_restores(self):
        row=self.record();self.store.review(row['id'],True)
        def fail(p):raise RuntimeError('broken browser')
        with self.assertRaisesRegex(RuntimeError,'broken browser'):self.store.install(row['id'],fail)
        self.assertEqual(digest(self.graphics.game),self.before)
        self.assertNotIn('pending_install',self.store.load())
    def test_external_changes_not_overwritten(self):
        row=self.record();self.store.review(row['id'],True)
        self.store.install(row['id'],lambda p:None)
        with self.graphics.game.open('a',encoding='utf-8') as f:f.write('external changes')
        modified=digest(self.graphics.game)
        with self.assertRaises(ValueError):self.store.restore()
        self.assertEqual(digest(self.graphics.game),modified)
    def test_vision_advisory(self):
        row=self.record()
        self.store.store_vision(row['id'],{'score':99},row['sha256'])
        self.assertTrue(self.store.get(row['id'])[0]['vision']['advisory'])
        self.assertEqual(self.store.get(row['id'])[0]['status'],'review')
    def test_cancelled_no_mutation(self):
        row=self.record(); self.store.review(row['id'],True)
        with self.assertRaises(RuntimeError):self.store.install(row['id'],lambda p:None,lambda:True)
        self.assertEqual(digest(self.graphics.game),self.before)
    def test_bad_path(self):
        p=create(self.root)
        with self.assertRaises(ValueError):self.store.record(p,'external')

class DialogCommands(unittest.TestCase):
    def test_routes(self):
        for prompt,action in [('Згенеруй ельфійку у затвердженому стилі','generate'),('Покажи спрайт','show'),('Затверджую спрайт abcdef','approve_sprite'),('Відхили спрайт: обличчя','reject_sprite'),('Встанови спрайт abcdef12','install'),('Доопрацюй спрайт abcdef: руки','refine'),('Створи гру','develop'),('Стоп','stop'),('Діагностика','diagnose'),('Стан LoRA','lora'),('Продовжуй','resume'),('Затверджую','approve')]:
            self.assertEqual(parse(prompt)[0],action,prompt)
        self.assertEqual(parse('Згенеруй ельфійку у затвердженому стилі'),('generate',('ельфійку',True)))
        self.assertEqual(parse('Виправ рукави',True),('generate',('Виправ рукави',False)))
        self.assertNotEqual(parse('Встанови спрайт')[0],'install')
    def test_translate_english(self):
        self.assertEqual(translate_prompt('adult elf in opaque coat'),'adult elf in opaque coat')
    def test_translate_mock(self):
        with patch('chat_engine.request',side_effect=[{'models':[{'name':'qwen2.5:1.5b'}]},{'message':{'content':'adult elf'}}]):
            self.assertEqual(translate_prompt('доросла ельфійка'),'adult elf')
    def test_translate_failure(self):
        with patch('ollama_setup.ensure_server',side_effect=RuntimeError('offline')):
            self.assertEqual(translate_prompt('ельфійка'),'ельфійка')

if __name__=='__main__':unittest.main()
