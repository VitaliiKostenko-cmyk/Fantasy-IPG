"""Unified game contracts and actual browser progression."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from game_projects import Projects, legacy_starter, starter
from shopkeeper_world import RULES

class WorldTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('node'),'Requires Node')
    def run_js(self,body):
        code="const assert=require('node:assert/strict');const PROJECT_ID='0123456789ab';\n"+RULES+"\n"+body
        p=subprocess.run(['node','-e',code],encoding='utf-8',capture_output=True,timeout=30)
        self.assertEqual(p.returncode,0,p.stderr)

    def test_complete_shared_loop(self):
        self.run_js("""
let s=initial(); function go(a){const old=s;[s]=action(s,a);assert.notDeepEqual(s,old,a);assert(validState(s),a)}
go('trade_plan');assert.equal(s.gold,74);assert.equal(s.potion,0);
go('go_market');go('buy_potion');assert.equal(s.gold,69);
go('go_guild');go('talk_guard');go('quest_accept');go('go_market');go('go_woods');go('explore');
while(s.foe)go('tactic');
assert.equal(s.ore,1);assert.equal(s.wins,1);assert.equal(s.xp,5);
go('go_market');go('go_guild');go('quest_claim');assert.equal(s.gold,86);assert.equal(level(s),2);
assert.equal(action(s,'quest_claim')[0],s);
go('go_market');go('go_shop');go('sell_ore');assert.equal(s.gold,95);assert.equal(s.ore,0);
assert.deepEqual(decodeSave(encodeSave(s)),s);
go('next');assert.equal(s.day,2);assert.equal(s.hp,13);assert.equal(s.expeditions,0);assert.equal(s.demandOre,2);
""")

    def test_capacity_prices_permissions_and_daily_limits(self):
        self.run_js("""
let s=initial(); assert.equal(action(s,'buy_potion')[0],s);
[s]=action(s,'go_market');[s]=action(s,'talk_merchant');
assert.equal(action(s,'talk_merchant')[0],s);assert.equal(s.merchantTrust,1);
let t={...s,merchantTrust:3};assert.equal(prices(t,'potion').buy,4);
let full={...s,potion:12};assert.equal(action(full,'buy_herb')[0],full);
let poor={...s,gold:0};assert.equal(action(poor,'smith')[0],poor);
let night={...s,phase:3};assert.equal(action(night,'buy_potion')[0],night);
let g={...s,location:'guild',potion:2};[g]=action(g,'contract');assert.equal(g.gold,60);assert.equal(g.fulfilled,1);
assert.equal(action(g,'contract')[0],g);
let w={...s,location:'woods',expeditions:2,steps:2};assert.equal(action(w,'explore')[0],w);
""")

    def test_combat_locked_actions_and_rescue(self):
        self.run_js("""
let s={...initial(),location:'woods',foe:12,foeKind:'stone',steps:1,expeditions:1,hp:1,focus:0,mana:0};
assert(validState(s));for(const cmd of ['go_market','next','trade_plan','buy_potion','quest_claim','rest','wait'])assert.equal(action(s,cmd)[0],s);
assert.equal(combatPlan(s),null);
let h;[h]=action(s,'heal');assert.equal(h.potion,1);assert.equal(h.hp,6);
let n;[n]=action(s,'attack');assert.equal(n.location,'inn');assert.equal(n.hp,1);assert.equal(n.defeats,1);assert.equal(n.foe,0);assert.equal(n.gold,37);
[n]=action(n,'rest');assert.equal(n.hp,12);assert.equal(n.mana,4);
let r;[r]=action(s,'retreat');assert.equal(r.location,'market');assert.equal(r.foe,0);assert.equal(r.wins,0);
""")

    def test_migration_and_strict_saves(self):
        self.run_js("""
for(const version of [1,2,3]){
 const old={gold:30,stock:3,sold:1,day:2,...(version>=2?{demand:2,contracts:1,fulfilled:0}:{}),...(version===3?{warehouse:1}:{})};
 const s=decodeSave(JSON.stringify({version,project:PROJECT_ID,state:old}));
 assert.equal(s.potion,3);assert.equal(s.gold,30);assert.equal(s.day,2);assert.equal(s.location,'shop');assert(validState(s));
}
const invalid=[{...initial(),gold:-1},{...initial(),foo:1},{...initial(),location:'x'},{...initial(),foe:6},{...initial(),herb:50},{...initial(),quest:2},{...initial(),talkGuard:2}];
for(const state of invalid)assert.throws(()=>decodeSave(JSON.stringify({version:4,project:PROJECT_ID,state})));
assert.throws(()=>decodeSave(JSON.stringify({version:4,project:'other',state:initial()})));
assert.throws(()=>decodeSave(JSON.stringify({version:9,project:PROJECT_ID,state:initial()})));
""")

    def test_tactics_forecast_and_fuzz(self):
        self.run_js("""
for(let foe=1;foe<=16;foe+=3)for(let hp=1;hp<=12;hp+=2)for(let focus=0;focus<4;focus++)for(let mana=0;mana<=4;mana+=2){
 let s={...initial(),foe,foeKind:'stone',location:'woods',hp,focus,mana,steps:1,expeditions:1};
 const p=combatPlan(s);if(!p)continue;
 for(let k=0;s.foe;k++){assert(k<40);const old=s;[s]=action(s,'tactic');assert.notEqual(s,old);assert(validState(s));assert.equal(s.defeats,0)}
 assert.equal(s.hp,p.hp);assert.equal(s.wins,1);
}
let x=initial(),seed=19;
const actions=['trade_plan','next','wait','go_shop','go_market','go_guild','go_woods','go_inn','explore','attack','power','heavy','precision','parry','magic','guard','tactic','retreat','heal','rest','smith','expand','talk_guard','talk_merchant','talk_inn','quest_accept','quest_claim','contract','buy_potion','buy_herb','buy_ore','sell_potion','sell_herb','sell_ore'];
for(let i=0;i<5000;i++){seed=(Math.imul(seed,1664525)+1013904223)>>>0;[x]=action(x,actions[seed%actions.length]);assert(validState(x),JSON.stringify(x));assert.deepEqual(decodeSave(encodeSave(x)),x)}
""")

    def test_registry_upgrade_and_custom_protection(self):
        with tempfile.TemporaryDirectory() as t:
            p=Projects(t)
            row,root=p.create('shopkeeper','Original')
            entry=root/'index.html';self.assertIn('WORLD_SCHEMA=4',entry.read_text(encoding='utf-8'))
            self.assertFalse(p.upgrade_shopkeeper(row['id']))
            old=legacy_starter('shopkeeper',row['title'],row['id'])
            entry.write_text(old,encoding='utf-8')
            self.assertTrue(p.upgrade_shopkeeper(row['id']))
            self.assertEqual((root.parent/'index.pre-unified.html').read_text(encoding='utf-8'),old)
            self.assertIn('WORLD_SCHEMA=4',entry.read_text(encoding='utf-8'))
            entry.write_text(old+'<!-- custom -->',encoding='utf-8')
            with self.assertRaises(ValueError):p.upgrade_shopkeeper(row['id'])
            self.assertTrue(entry.read_text(encoding='utf-8').endswith('<!-- custom -->'))

    def test_approved_npc_binding_and_rollback(self):
        from test_studio_assets import create
        from studio_assets import SpriteLibrary
        from graphics_engine import GraphicsEngine
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);projects=Projects(root/'projects')
            row,game=projects.create('shopkeeper','Original')
            lib=SpriteLibrary(root/'output',root/'review.json',GraphicsEngine(root))
            path=create(lib.output)
            audit=path.with_suffix('.json')
            report=json.loads(audit.read_text(encoding='utf-8'))
            report['generation']={'character_profile':'guard','requested_pose':'neutral'}
            audit.write_text(json.dumps(report),encoding='utf-8')
            candidate=lib.record(path,'Original guard test fixture')
            entry=game/'index.html';old=entry.read_text(encoding='utf-8')
            with self.assertRaises(ValueError):projects.bind_npc(row['id'],'guard',lib,candidate['id'],lambda _:None)
            lib.review(candidate['id'],True)
            with self.assertRaises(ValueError):projects.bind_npc(row['id'],'merchant',lib,candidate['id'],lambda _:None)
            def fail(_):raise RuntimeError('Failed check')
            with self.assertRaises(RuntimeError):projects.bind_npc(row['id'],'guard',lib,candidate['id'],fail)
            self.assertEqual(entry.read_text(encoding='utf-8'),old)
            self.assertEqual(list((game/'assets').glob('*.png')),[])
            result=projects.bind_npc(row['id'],'guard',lib,candidate['id'],lambda _:None)
            self.assertEqual(result.read_bytes(),path.read_bytes())
            self.assertIn('assets/'+result.name,entry.read_text(encoding='utf-8'))
            self.assertFalse(lib.get(candidate['id'])[0]['review']['training_approval'])

    @unittest.skipUnless(os.getenv('KLYVRA_PROJECT_BROWSER')=='1','Requires real Chromium')
    def test_real_browser_and_portable_save(self):
        from playwright.sync_api import sync_playwright
        from runtime_check import launch_chromium
        from shopkeeper_world import verify_world
        with tempfile.TemporaryDirectory() as t, sync_playwright() as pw:
            row,root=Projects(t).create('shopkeeper','Original')
            browser=launch_chromium(pw)
            try:
                page=browser.new_page(accept_downloads=True)
                errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
                page.goto((root/'index.html').as_uri())
                verify_world(page)
                page.click('#go_market');page.click('#buy_potion')
                snapshot=page.evaluate('JSON.stringify(state)')
                with page.expect_download() as info:page.click('#export')
                file=Path(t)/'portable.json';info.value.save_as(file)
                page.reload();self.assertNotEqual(page.evaluate('JSON.stringify(state)'),snapshot)
                page.locator('#import').set_input_files(str(file))
                page.wait_for_function("document.getElementById('log').textContent==='Файл відновлено.'")
                self.assertEqual(page.evaluate('JSON.stringify(state)'),snapshot)
                file.write_text(json.dumps({'version':4,'project':'wrong','state':{}}),encoding='utf-8')
                page.locator('#import').set_input_files(str(file))
                page.wait_for_function("document.getElementById('log').textContent.includes('пошкоджений')")
                self.assertEqual(page.evaluate('JSON.stringify(state)'),snapshot)
                # Mobile viewport must not create horizontal document overflow.
                page.set_viewport_size({'width':390,'height':844})
                self.assertTrue(page.evaluate('document.documentElement.scrollWidth<=window.innerWidth'))
                self.assertEqual(errors,[])
            finally:browser.close()
