import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from game_projects import Projects, SHOP, ADVENTURE, starter, legacy_starter
from studio_dialog import parse
from autonomous import Autonomous

class GameProjectTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.registry=Projects(Path(self.tmp.name)/'Projects')
    def tearDown(self):
        self.tmp.cleanup()
    def test_selection_and_scope(self):
        a,pa=self.registry.create('shopkeeper','Крамниця')
        b,pb=self.registry.create('adventure','Мандрівка')
        self.assertEqual(self.registry.active(),'legacy')
        self.registry.select(a['id'])
        self.assertEqual(Projects(self.registry.root).active(),a['id'])
        self.assertEqual(len(self.registry.list()),2)
        self.assertNotEqual(pa,pb)
        da=self.registry.developer(a['id']); db=self.registry.developer(b['id'])
        self.assertNotEqual(da.goal,db.goal)
        agent=Autonomous(da,lambda ctx:{})
        agent.enqueue('Тест')
        self.assertFalse(Autonomous(db,lambda ctx:{}).data['tasks'])
        self.registry.select('legacy')
        self.assertEqual(self.registry.active(),'legacy')
        with self.assertRaises(ValueError):self.registry.select('../legacy')
    def test_new_scope_and_tool_restriction(self):
        row,root=self.registry.create('shopkeeper','Trade')
        dev=self.registry.developer(row['id'])
        seen=[]
        def choose(ctx):
            seen.append(ctx)
            return {'tool':'integrate'} if len(seen)==1 else {'tool':'inspect','done':True}
        agent=Autonomous(dev,choose,lambda p:'ok')
        agent.enqueue('test');agent.run(status=lambda s:None)
        self.assertIn('торгівлю',seen[0]['goal'])
        self.assertNotIn('integrate',seen[0]['allowed_tools'])
        self.assertIn('Tool unavailable',seen[1]['feedback'])
        self.assertEqual(agent.data['tasks'][0]['status'],'review')
    def test_routes_and_html_escape(self):
        self.assertEqual(parse('Створи гру Shopkeeper: Вітряк')[0],'project_create')
        self.assertEqual(parse('Створи гру Adventure: Ліс')[0],'project_create')
        self.assertEqual(parse('Вибери проєкт legacy')[0],'project_select')
        self.assertEqual(parse('Перевір проєкт')[0],'project_check')
        self.assertNotIn('<script>alert(1)</script>',starter('shopkeeper','<script>alert(1)</script>'))
    @unittest.skipUnless(shutil.which('node'),'Node required')
    def test_mechanics(self):
        checks=[
            (SHOP, "let s=initial(); [s]=action(s,'buy'); assert.equal(s.gold,35); assert.equal(s.stock,3); [s]=action(s,'sell'); assert.equal(s.gold,43); assert.equal(s.stock,2); for(let i=0;i<100;i++)[s]=action(s,'sell');assert.equal(s.stock,0);assert.equal(s.gold,59); [s]=action({...s,gold:0},'buy');assert.equal(s.stock,0);"),
            (ADVENTURE,"let s=initial(); [s]=action(s,'explore');[s]=action(s,'attack');assert.equal(s.hp,10);assert.equal(s.foe,3);[s]=action(s,'attack');assert.equal(s.gold,5);assert.equal(s.foe,0);[s]=action(s,'rest');assert.equal(s.hp,12); [s]=action({...s,hp:0},'explore');assert.equal(s.foe,0);")]
        for source,check in checks:
            with self.subTest(source=source[:30]):
                proc=subprocess.run(['node','-e',"const assert=require('node:assert/strict');"+source+check],capture_output=True,text=True,timeout=10)
                self.assertEqual(proc.returncode,0,proc.stderr)
        for kind in ('shopkeeper','adventure'):
            row,root=self.registry.create(kind,kind)
            dev=self.registry.developer(row['id']);entry=dev.path('index.html')
            dev.validate(entry,entry.read_text(encoding='utf-8'))

if __name__=='__main__':unittest.main()

class CostumeQualityPresetTests(unittest.TestCase):
    def test_profile_only_preset(self):
        from character_art import profile_steps
        from local_engine import EngineConfig,LocalEngine
        self.assertEqual(profile_steps('balanced'),24)
        self.assertEqual(profile_steps('balanced',True),30)
        self.assertEqual(profile_steps('detail'),36)
        self.assertEqual(profile_steps('detail',True),40)
        with self.assertRaises(ValueError):profile_steps('unknown')
        command='Згенеруй профіль klyvra_dark_elf ракурс три-чверті поза стоячи режим деталізація'
        self.assertEqual(parse(command),('profile_sprite',('klyvra_dark_elf','threequarter','neutral','detail')))
        with self.assertRaises(ValueError):LocalEngine(EngineConfig()).generate_checked('original character',profile_quality='detail')

    @unittest.skipUnless(shutil.which('node'),'Node required')
    def test_economy_and_adventure_progression(self):
        checks=[
            (SHOP,"let s=initial(); [s]=action(s,'next'); assert.equal(cost(s),6); assert.equal(price(s),9); [s]=action(s,'buy'); assert.equal(s.gold,34); [s]=action(s,'sell'); assert.equal(s.gold,43);"),
            (ADVENTURE,"let s={...initial(),gold:5,hp:7,wins:1}; [s]=action(s,'buy_potion'); assert.equal(s.gold,1);assert.equal(s.potions,1); [s]=action(s,'explore');assert.equal(s.foe,8); [s]=action(s,'heal');assert.equal(s.hp,12);assert.equal(s.potions,0);[s]=action(s,'buy_potion');assert.equal(s.gold,1);")
        ]
        for source, check in checks:
            proc=subprocess.run(['node','-e',"const assert=require('node:assert/strict');"+source+check],capture_output=True,text=True,timeout=10)
            self.assertEqual(proc.returncode,0,proc.stderr)

    @unittest.skipUnless(shutil.which('node'),'Node required')
    def test_daily_contract_and_focus(self):
        checks=[
            (SHOP,"let s=initial();[s]=action(s,'contract');assert.equal(s.gold,60);assert.equal(s.stock,0);assert.equal(s.contracts,1);[s]=action({...s,stock:2},'contract');assert.equal(s.gold,60);[s]=action(s,'next');assert.equal(s.fulfilled,0);[s]=action(s,'contract');assert.equal(s.contracts,2);let rich={...initial(),stock:10};for(let i=0;i<8;i++)[rich]=action(rich,'sell');assert.equal(rich.stock,6);assert.equal(rich.demand,0);assert(validState(rich));"),
            (ADVENTURE,"let s=initial();[s]=action(s,'explore');[s]=action(s,'power');assert.equal(s.foe,1);assert.equal(s.focus,2);assert.equal(s.hp,10);[s]=action(s,'attack');assert.equal(s.gold,5);[s]=action(s,'explore');[s]=action(s,'retreat');assert.equal(s.foe,0);assert.equal(s.gold,5);assert.equal(s.hp,9);[s]=action(s,'rest');assert.equal(s.focus,3);assert.equal(s.hp,12);assert(validState({...s,steps:2}));")]
        # exactState is normally declared by the shared page script.
        helper="function exactState(s,shape){return Object.keys(s).length===Object.keys(shape).length&&Object.keys(shape).every(k=>Number.isSafeInteger(s[k])&&s[k]>=0);}"
        for code,check in checks:
            proc=subprocess.run(['node','-e',"const assert=require('node:assert/strict');"+helper+code+check],capture_output=True,text=True,timeout=10)
            self.assertEqual(proc.returncode,0,proc.stderr)

    @unittest.skipUnless(shutil.which('node'),'Node required')
    def test_wholesale_capacity_and_guard(self):
        cases=[
            (SHOP,"let s=initial();[s]=action(s,'wholesale');assert.equal(s.gold,27);assert.equal(s.stock,5);let full={...s,stock:11};[full]=action(full,'wholesale');assert.equal(full.stock,11);[full]=action(full,'buy');assert.equal(full.stock,12);[full]=action(full,'buy');assert.equal(full.stock,12);"),
            (ADVENTURE,"let s=initial();[s]=action(s,'explore');[s]=action(s,'guard');assert.equal(s.hp,12);[s]=action(s,'power');[s]=action(s,'guard');assert.equal(s.hp,9);assert.equal(s.focus,3);assert.equal(s.foe,1);[s]=action(s,'guard');assert.equal(s.hp,9);")]
        for code,check in cases:
            p=subprocess.run(['node','-e',"const assert=require('node:assert/strict');"+code+check],capture_output=True,text=True,timeout=10)
            self.assertEqual(p.returncode,0,p.stderr)

    @unittest.skipUnless(shutil.which('node'),'Node required')
    def test_progress_upgrade_bounds(self):
        checks=[
          (SHOP,"let s=initial();[s]=action(s,'expand');assert.equal(s.warehouse,1);assert.equal(s.gold,25);[s]=action(s,'expand');assert.equal(s.warehouse,2);assert.equal(s.gold,0);[s]=action(s,'expand');assert.equal(s.warehouse,2);assert.equal(capacity(s),24);let x={...s,stock:23,gold:100};[x]=action(x,'wholesale');assert.equal(x.stock,23);[x]=action(x,'buy');assert.equal(x.stock,24);"),
          (ADVENTURE,"let s={...initial(),gold:20};[s]=action(s,'smith');assert.equal(s.rank,1);assert.equal(s.gold,12);[s]=action(s,'explore');let r=s;[s]=action(s,'smith');assert.deepEqual(s,r);[s]=action(s,'attack');assert.equal(s.foe,2);[s]=action(s,'attack');[s]=action(s,'smith');assert.equal(s.rank,2);assert.equal(s.gold,5);")]
        for code,check in checks:
            p=subprocess.run(['node','-e',"const assert=require('node:assert/strict');"+code+check],capture_output=True,text=True,timeout=10)
            self.assertEqual(p.returncode,0,p.stderr)

    @unittest.skipUnless(shutil.which('node'),'Node required')
    def test_batch_sale_and_camp(self):
        cases=[
          (SHOP,"let s={...initial(),stock:8};[s]=action(s,'sell_all');assert.equal(s.stock,4);assert.equal(s.gold,72);assert.equal(s.sold,4);assert.equal(s.demand,0);let old=s;[s]=action(s,'sell_all');assert.deepEqual(s,old);"),
          (ADVENTURE,"let s={...initial(),hp:2,focus:0,gold:5};[s]=action(s,'camp');assert.equal(s.hp,12);assert.equal(s.focus,3);assert.equal(s.gold,2);let old={...s,hp:4,foe:3,gold:10};[s]=action(old,'camp');assert.deepEqual(s,old);")]
        for code,check in cases:
            p=subprocess.run(['node','-e',"const assert=require('node:assert/strict');"+code+check],capture_output=True,text=True,timeout=10)
            self.assertEqual(p.returncode,0,p.stderr)

    @unittest.skipUnless(shutil.which('node'),'Node required')
    def test_clearance_and_heavy_attack(self):
        cases=[
          (SHOP,"let s={...initial(),stock:7,demand:0};[s]=action(s,'clearance');assert.equal(s.stock,4);assert.equal(s.gold,52);assert.equal(s.sold,3);let old={...s,demand:1};[s]=action(old,'clearance');assert.deepEqual(s,old);"),
          (ADVENTURE,"let s={...initial(),foe:8,steps:1};[s]=action(s,'heavy');assert.equal(s.foe,1);assert.equal(s.focus,1);assert.equal(s.hp,10);let old=s;[s]=action(s,'heavy');assert.deepEqual(s,old);[s]=action(s,'attack');assert.equal(s.wins,1);")]
        for code,check in cases:
            p=subprocess.run(['node','-e',"const assert=require('node:assert/strict');"+code+check],capture_output=True,text=True,timeout=10)
            self.assertEqual(p.returncode,0,p.stderr)

    @unittest.skipUnless(shutil.which('node'),'Node required')
    def test_restock_and_parry(self):
        cases=[
            (SHOP,"let s={...initial(),stock:11,gold:30};[s]=action(s,'restock');assert.equal(s.stock,12);assert.equal(s.gold,25);let old=s;[s]=action(s,'restock');assert.deepEqual(s,old);let x={...initial(),gold:6};[x]=action(x,'restock');assert.equal(x.stock,3);assert.equal(x.gold,1);"),
            (ADVENTURE,"let s=initial();[s]=action(s,'explore');[s]=action(s,'parry');assert.equal(s.foe,4);assert.equal(s.hp,12);assert.equal(s.focus,2);[s]=action(s,'parry');[s]=action(s,'parry');assert.equal(s.hp,12);assert.equal(s.focus,0);assert.equal(s.wins,1);assert.equal(s.gold,5);")]
        for code,check in cases:
            p=subprocess.run(['node','-e',"const assert=require('node:assert/strict');"+code+check],capture_output=True,text=True,timeout=10)
            self.assertEqual(p.returncode,0,p.stderr)

    @unittest.skipUnless(shutil.which('node'),'Node required')
    def test_planned_order_and_precision(self):
        cases=[
            (SHOP,"let s=initial();[s]=action(s,'plan_order');assert.equal(s.stock,6);assert.equal(s.gold,22);let old=s;[s]=action(s,'plan_order');assert.deepEqual(s,old);s={...initial(),gold:6};[s]=action(s,'plan_order');assert.equal(s.stock,3);assert.equal(s.gold,1);s={...initial(),fulfilled:1};[s]=action(s,'plan_order');assert.equal(s.stock,4);"),
            (ADVENTURE,"let s=initial();[s]=action(s,'explore');[s]=action(s,'precision');assert.equal(s.foe,2);assert.equal(s.hp,11);assert.equal(s.focus,2);[s]=action(s,'precision');assert.equal(s.foe,0);assert.equal(s.hp,11);assert.equal(s.focus,1);assert.equal(s.gold,5);let old=s;[s]=action(s,'precision');assert.deepEqual(s,old);")]
        for code,check in cases:
            p=subprocess.run(['node','-e',"const assert=require('node:assert/strict');"+code+check],capture_output=True,text=True,timeout=10)
            self.assertEqual(p.returncode,0,p.stderr)

    @unittest.skipUnless(shutil.which('node'),'Node required')
    def test_wholesale_aware_procurement_and_combat_forecast(self):
        cases=[
            (SHOP,"let s={...initial(),gold:13};assert.equal(plannedQty(s),3);assert.equal(plannedCost(s,3),13);[s]=action(s,'plan_order');assert.equal(s.gold,0);assert.equal(s.stock,5);s={...initial(),gold:2};assert.equal(plannedQty(s),0);"),
            (ADVENTURE,"let s={...initial(),foe:2,steps:1};let p=strikePreview(s,'attack');assert.deepEqual(p,{damage:2,focus:0,retaliation:0});let [n]=action(s,'attack');assert.equal(n.hp,s.hp);assert.equal(n.foe,0);assert.equal(n.wins,1);s={...initial(),foe:8,focus:0};assert.equal(strikePreview(s,'heavy'),null);assert.equal(strikePreview({...s,focus:1},'precision').retaliation,1);")]
        for code,check in cases:
            p=subprocess.run(['node','-e',"const assert=require('node:assert/strict');"+code+check],capture_output=True,text=True,timeout=10)
            self.assertEqual(p.returncode,0,p.stderr)

    @unittest.skipUnless(shutil.which('node'),'Node required')
    def test_settlement_and_safe_tactics(self):
        cases=[
            (SHOP,"let s={...initial(),stock:6};assert.deepEqual(settlement(s),{contract:2,sales:4,qty:6,revenue:52});[s]=action(s,'settle');assert.equal(s.gold,92);assert.equal(s.stock,0);assert.equal(s.demand,0);assert.equal(s.contracts,1);let old=s;[s]=action(s,'settle');assert.deepEqual(s,old);s={...initial(),stock:1};assert.equal(settlement(s).contract,0);"),
            (ADVENTURE,"let s={...initial(),foe:8,steps:1};let p=combatPlan(s);assert.equal(p.hp,12);while(s.foe>0){let old=s;[s]=action(s,'tactic');assert(s.foe<old.foe)}assert.equal(s.hp,p.hp);assert.equal(s.wins,1);s={...initial(),hp:1,foe:12,focus:0};assert.equal(combatPlan(s),null);let old=s;[s]=action(s,'tactic');assert.deepEqual(s,old);")
        ]
        for source,check in cases:
            proc=subprocess.run(['node','-e',"const assert=require('node:assert/strict');"+source+check],capture_output=True,text=True,timeout=10)
            self.assertEqual(proc.returncode,0,proc.stderr)

    @unittest.skipUnless(shutil.which('node'),'Node required')
    def test_atomic_trade_and_guard_tactics(self):
        cases=[
            (SHOP,"let s=initial(),p=tradePlan(s);assert.deepEqual(p,{buy:4,spend:18,contract:2,sales:4,qty:6,revenue:52,net:34});[s]=action(s,'trade_plan');assert.equal(s.gold,74);assert.equal(s.stock,0);assert.equal(s.demand,0);assert.equal(s.contracts,1);let old=s;[s]=action(s,'trade_plan');assert.deepEqual(s,old);"),
            (ADVENTURE,"let found=0;for(let foe=1;foe<=12;foe++)for(let hp=1;hp<=12;hp++)for(let focus=0;focus<4;focus++){let s={...initial(),foe,hp,focus,steps:1};let p=combatPlan(s);if(!p)continue;if(p.first==='guard')found++;let n=0;while(s.foe>0){const old=s;[s]=action(s,'tactic');assert(s.hp>0);assert(s.foe<old.foe||s.hp<old.hp);assert(++n<30)}assert.equal(s.hp,p.hp)}assert(found>0);")
        ]
        for code,check in cases:
            p=subprocess.run(['node','-e',"const assert=require('node:assert/strict');"+code+check],capture_output=True,text=True,timeout=10)
            self.assertEqual(p.returncode,0,p.stderr)

    @unittest.skipUnless(__import__('os').environ.get('KLYVRA_PROJECT_BROWSER')=='1','Requires real Chromium')
    def test_browser_progression(self):
        from playwright.sync_api import sync_playwright
        from game_projects import Projects,verify_game
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp, sync_playwright() as pw:
            projects=Projects(tmp)
            from runtime_check import launch_chromium
            browser=launch_chromium(pw)
            try:
                for kind in ("shopkeeper","adventure"):
                    row,root=projects.create(kind,kind)
                    (root/'index.html').write_text(legacy_starter(kind,kind,row['id']),encoding='utf-8')
                    page=browser.new_page()
                    errors=[]
                    page.on("pageerror",lambda err:errors.append(str(err)))
                    page.goto((root/"index.html").resolve().as_uri())
                    verify_game(page,kind)
                    if kind=="shopkeeper":
                        page.click("#next")
                        self.assertIn("6",page.locator("#buy").inner_text())
                        page.click("#buy")
                        self.assertIn("Монети: 34",page.locator("#stats").inner_text())
                    else:
                        page.click("#explore");page.click("#attack");page.click("#attack")
                        page.click("#buy_potion");page.click("#explore")
                        self.assertIn("Вартовий: 8",page.locator("#stats").inner_text())
                        page.click("#heal")
                        self.assertIn("Здоров’я: 12/12",page.locator("#stats").inner_text())
                        self.assertTrue(page.locator("#heal").is_disabled())
                    # Actual storage and reload; restore the exact play state.
                    snapshot=page.locator("#stats").inner_text()
                    page.click("#save")
                    self.assertEqual(page.locator("#log").inner_text(),"Збережено.")
                    page.reload()
                    page.click("#load")
                    self.assertEqual(page.locator("#stats").inner_text(),snapshot)
                    page.evaluate("()=>localStorage.setItem(SAVE_KEY, JSON.stringify({version:1,project:PROJECT_ID,state:{gold:-99}}))")
                    page.click("#load")
                    self.assertEqual(page.locator("#stats").inner_text(),snapshot)
                    self.assertIn("пошкоджене",page.locator("#log").inner_text())
                    page.click("#reset")
                    if kind=="shopkeeper":
                        page.click("#contract")
                        self.assertIn("Монети: 60 | Зілля: 0",page.locator("#stats").inner_text())
                        self.assertTrue(page.locator("#contract").is_disabled())
                        page.click("#next")
                        page.click("#buy");page.click("#buy")
                        self.assertFalse(page.locator("#contract").is_disabled())
                        page.click("#reset")
                        page.click("#wholesale")
                        self.assertIn("Монети: 27 | Зілля: 5",page.locator("#stats").inner_text())
                        legacy={"gold":30,"stock":3,"sold":1,"day":2}
                    else:
                        page.click("#explore");page.click("#power")
                        self.assertIn("Вартовий: 1",page.locator("#stats").inner_text())
                        self.assertIn("Зосередження: 2/3",page.locator("#stats").inner_text())
                        page.click("#retreat")
                        self.assertIn("Вартовий: 0",page.locator("#stats").inner_text())
                        page.click("#reset")
                        page.click("#explore")
                        self.assertTrue(page.locator("#guard").is_disabled())
                        page.click("#power")
                        page.click("#guard")
                        self.assertIn("Зосередження: 3/3",page.locator("#stats").inner_text())
                        self.assertIn("Здоров’я: 9/12",page.locator("#stats").inner_text())
                        legacy={"hp":7,"foe":0,"gold":5,"wins":1,"steps":1,"potions":1}
                    page.evaluate("s=>localStorage.setItem(SAVE_KEY,JSON.stringify({version:1,project:PROJECT_ID,state:s}))",legacy)
                    page.click("#load")
                    self.assertEqual(page.locator("#log").inner_text(),"Відновлено.")
                    if kind=="shopkeeper":self.assertIn("Монети: 30 | Зілля: 3",page.locator("#stats").inner_text())
                    else:self.assertIn("Здоров’я: 7/12",page.locator("#stats").inner_text())
                    # v2 save migration preserves old progress while new upgrade
                    # defaults remain zero; the actual browser exercises both upgrades.
                    page.evaluate("()=>localStorage.setItem(SAVE_KEY,JSON.stringify({version:2,project:PROJECT_ID,state:v2Initial()}))")
                    page.click("#load")
                    if kind=="shopkeeper":
                        page.click("#expand")
                        self.assertIn("Монети: 25",page.locator("#stats").inner_text())
                        self.assertIn("Склад: 2/18",page.locator("#stats").inner_text())
                        page.click("#expand")
                        self.assertIn("Склад: 2/24",page.locator("#stats").inner_text())
                        self.assertTrue(page.locator("#expand").is_disabled())
                    else:
                        page.evaluate("()=>localStorage.setItem(SAVE_KEY,JSON.stringify({version:2,project:PROJECT_ID,state:{...v2Initial(),gold:12}}))")
                        page.click("#load");page.click("#smith")
                        self.assertIn("Спорядження: 1/2",page.locator("#stats").inner_text())
                        page.click("#explore");page.click("#attack")
                        self.assertIn("Вартовий: 2",page.locator("#stats").inner_text())
                    page.click("#reset")
                    if kind=="shopkeeper":
                        page.click("#sell_all")
                        self.assertIn("Монети: 56 | Зілля: 0",page.locator("#stats").inner_text())
                        self.assertTrue(page.locator("#sell_all").is_disabled())
                    else:
                        page.evaluate("()=>localStorage.setItem(SAVE_KEY,JSON.stringify({version:3,project:PROJECT_ID,state:{...initial(),gold:5,hp:2,focus:1}}))")
                        page.click("#load");page.click("#camp")
                        self.assertIn("Здоров’я: 12/12 | Вартовий: 0 | Монети: 2",page.locator("#stats").inner_text())
                        self.assertTrue(page.locator("#camp").is_disabled())
                    page.click("#reset")
                    if kind=="shopkeeper":
                        page.evaluate("()=>localStorage.setItem(SAVE_KEY,JSON.stringify({version:3,project:PROJECT_ID,state:{...initial(),stock:7,demand:0}}))")
                        page.click("#load");page.click("#clearance")
                        self.assertIn("Монети: 52 | Зілля: 4",page.locator("#stats").inner_text())
                    else:
                        page.click("#explore");page.click("#heavy")
                        self.assertIn("Вартовий: 0",page.locator("#stats").inner_text())
                        self.assertIn("Зосередження: 1/3",page.locator("#stats").inner_text())
                    page.click("#reset")
                    if kind=="shopkeeper":
                        page.click("#restock")
                        self.assertIn("Монети: 30 | Зілля: 4",page.locator("#stats").inner_text())
                    else:
                        page.click("#explore");page.click("#parry")
                        self.assertIn("Здоров’я: 12/12 | Вартовий: 4",page.locator("#stats").inner_text())
                    page.click("#reset")
                    if kind=="shopkeeper":
                        page.click("#plan_order")
                        self.assertIn("Монети: 22 | Зілля: 6",page.locator("#stats").inner_text())
                        self.assertTrue(page.locator("#plan_order").is_disabled())
                    else:
                        page.click("#explore")
                        self.assertIn("−4 ворогу, −1 HP",page.locator("#precision").inner_text())
                        page.click("#precision")
                        self.assertIn("Здоров’я: 11/12 | Вартовий: 2",page.locator("#stats").inner_text())
                    page.click("#reset")
                    if kind=="shopkeeper":
                        page.click("#plan_order");page.click("#settle")
                        self.assertIn("Монети: 74 | Зілля: 0",page.locator("#stats").inner_text())
                        self.assertTrue(page.locator("#settle").is_disabled())
                    else:
                        page.click("#explore");self.assertIn("HP 12/12",page.locator("#tactic").inner_text())
                        page.click("#tactic")
                        self.assertIn("Вартовий: 0",page.locator("#stats").inner_text())
                        self.assertTrue(page.locator("#tactic").is_disabled())
                    snapshot=page.locator("#stats").inner_text()
                    page.click("#save");page.reload();page.click("#load")
                    self.assertEqual(snapshot,page.locator("#stats").inner_text())
                    self.assertEqual(errors,[])
                    page.close()
            finally:
                browser.close()
