"""Isolated original game workspaces, with playable offline starters."""
import html
import json
import re
import shutil
from pathlib import Path
from uuid import uuid4

KINDS = {
    'shopkeeper': 'Оригінальна гра про торгівлю: закупівля, склад, продаж, економіка, баланс.',
    'adventure': 'Оригінальна пригодницька гра: дослідження, покрокові битви, нагороди, відновлення.',
}

CSS = """
:root{font:18px Georgia,serif;color:#eee8d4;background:#222e2b;color-scheme:dark}
body{margin:0 auto;max-width:840px;padding:32px 20px}h1{color:#e5c18b;font-size:2.2rem}
header{border-bottom:1px solid #8a7956;padding-bottom:14px;margin-bottom:24px}
main{background:#313f38;padding:24px;border:1px solid #6e806b;border-radius:8px}
#stats{font-weight:bold;color:#e5c18b}button{font:inherit;background:#d8bf91;color:#26352d;
border:0;border-radius:4px;padding:12px 16px;margin:6px 6px 6px 0;cursor:pointer}
button:disabled{opacity:.45;cursor:default}button:focus-visible{outline:3px solid white}
#log{min-height:3rem;line-height:1.5}footer{margin-top:20px;color:#b9c4af}
"""

SHOP = """
const initial=()=>({gold:40,stock:2,sold:0,day:1});
const cost=s=>5+(s.day-1)%3;
const price=s=>cost(s)+3;
function validState(s){
  return exactState(s,initial())&&s.day>=1;
}
function action(s,a){
  if(a==='buy'&&s.gold>=cost(s))return [{...s,gold:s.gold-cost(s),stock:s.stock+1},'Придбано зілля за '+cost(s)+' монет.'];
  if(a==='sell'&&s.stock>0)return [{...s,gold:s.gold+price(s),stock:s.stock-1,sold:s.sold+1},'Продано зілля за '+price(s)+' монет.'];
  if(a==='next')return [{...s,day:s.day+1},'Новий торговий день.'];
  if(a==='reset')return [initial(),'Новий початок.'];
  return [s,'Недостатньо монет або товару.'];
}
function render(s){
  by('stats').textContent='Монети: '+s.gold+' | Зілля: '+s.stock+' | Продано: '+s.sold+' | День: '+s.day;
  by('buy').disabled=s.gold<cost(s);by('sell').disabled=s.stock===0;
  by('buy').textContent='Купити · '+cost(s);by('sell').textContent='Продати · '+price(s);
}
"""
ADVENTURE = """
const initial=()=>({hp:12,foe:0,gold:0,wins:0,steps:0,potions:0});
function validState(s){
  return exactState(s,initial())&&s.hp<=12&&s.foe<=12&&s.wins<=s.steps;
}
function action(s,a){
  if(a==='reset')return [initial(),'Нова подорож.'];
  if(s.hp===0)return [s,'Подорож завершена. Почніть заново.'];
  if(a==='explore'&&s.foe===0)return [{...s,foe:6+Math.min(6,s.wins*2),steps:s.steps+1},'На стежці з’явився кам’яний вартовий.'];
  if(a==='attack'&&s.foe>0){
    const foe=Math.max(0,s.foe-3);
    if(foe===0)return [{...s,foe,gold:s.gold+5,wins:s.wins+1},'Перемога! Здобуто 5 монет.'];
    return [{...s,foe,hp:Math.max(0,s.hp-2)},'Удар: 3. Відповідь вартового: 2.'];
  }
  if(a==='buy_potion'&&s.foe===0&&s.gold>=4)return [{...s,gold:s.gold-4,potions:s.potions+1},'Придбано лікувальне зілля.'];
  if(a==='heal'&&s.potions>0&&s.hp<12)return [{...s,hp:Math.min(12,s.hp+5),potions:s.potions-1},'Використано зілля.'];
  if(a==='rest'&&s.foe===0)return [{...s,hp:Math.min(12,s.hp+4)},'Відновлено сили.'];
  return [s,'Ця дія зараз недоступна.'];
}
function render(s){
  by('stats').textContent='Здоров’я: '+s.hp+'/12 | Вартовий: '+s.foe+' | Монети: '+s.gold+' | Перемоги: '+s.wins+' | Зілля: '+s.potions;
  by('explore').disabled=s.foe!==0||s.hp===0;by('attack').disabled=s.foe===0||s.hp===0;
  by('rest').disabled=s.foe!==0||s.hp===0;
  by('buy_potion').disabled=s.foe!==0||s.hp===0||s.gold<4;
  by('heal').disabled=s.hp===0||s.hp===12||s.potions===0;
}
"""
COMMON = """
const by=id=>document.getElementById(id);
function exactState(s,shape){
  if(!s||typeof s!=='object'||Array.isArray(s))return false;
  const keys=Object.keys(shape);
  return Object.keys(s).length===keys.length&&keys.every(k=>Object.hasOwn(s,k)&&Number.isSafeInteger(s[k])&&s[k]>=0&&s[k]<=1000000000);
}
function encodeSave(s){if(!validState(s))throw Error('Invalid state');return JSON.stringify({version:1,project:PROJECT_ID,state:s});}
function decodeSave(raw){
  const data=JSON.parse(raw);
  if(!data||data.version!==1||data.project!==PROJECT_ID||!validState(data.state))throw Error('Invalid save');
  return data.state;
}
const SAVE_KEY='klyvra:save:v1:'+PROJECT_ID;
let state=initial();
render(state);
for(const button of document.querySelectorAll('button[data-action]')){
  button.addEventListener('click',()=>{
    const command=button.dataset.action;
    if(command==='save'||command==='load'){
      try{
        if(command==='save'){localStorage.setItem(SAVE_KEY,encodeSave(state));by('log').textContent='Збережено.';}
        else{
          const raw=localStorage.getItem(SAVE_KEY);
          if(raw===null){by('log').textContent='Збереження ще немає.';return;}
          const loaded=decodeSave(raw);state=loaded;render(state);by('log').textContent='Відновлено.';
        }
      }catch(err){by('log').textContent='Збереження недоступне або пошкоджене. Поточний прогрес не змінено.';}
      return;
    }
    const [next,msg]=action(state,command);
    state=next;render(state);by('log').textContent=msg;
  });
}
"""
def starter(kind, title, project_id=None):
    if kind not in KINDS:
        raise ValueError('Невідомий жанр')
    project_id=project_id or uuid4().hex[:12]
    if not re.fullmatch(r'[a-f0-9]{12}',project_id):raise ValueError('Невалідний ID проєкту')
    name=html.escape(title)
    if kind=='shopkeeper':
        desc='Закуповуйте зілля, продавайте його дорожче й ведіть власну крамницю.'
        buttons=[('buy','Купити · 5'),('sell','Продати · 8'),('next','Наступний день')]
        script=SHOP
    else:
        desc='Досліджуйте стежку, перемагайте кам’яних вартових і відновлюйте здоров’я.'
        buttons=[('explore','Дослідити'),('attack','Атакувати'),('rest','Відпочити'),('buy_potion','Купити зілля · 4'),('heal','Випити зілля')]
        script=ADVENTURE
    controls=''.join(f'<button id="{key}" data-action="{key}">{label}</button>' for key,label in buttons+[('save','Зберегти'),('load','Завантажити'),('reset','Почати заново')])
    return f'<!doctype html><html lang="uk"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{name}</title><style>{CSS}</style></head><body><header><h1>{name}</h1><p>{desc}</p></header><main><p id="stats" aria-live="polite"></p>{controls}<p id="log" aria-live="polite">Готово до початку.</p></main><footer>Локальний ігровий прототип KLYVRA</footer><script>const PROJECT_ID={json.dumps(project_id)};{script}{COMMON}</script></body></html>'

class Projects:
    def __init__(self, root):
        self.root=Path(root).resolve()
        self.root.mkdir(parents=True,exist_ok=True)
        self.selection=self.root/'active.json'

    def _folder(self, ident):
        if not re.fullmatch(r'[a-f0-9]{12}',ident):
            raise ValueError('Невалідний ID проєкту')
        folder=self.root/ident
        if folder.is_symlink() or not folder.resolve().is_relative_to(self.root):
            raise ValueError('Недозволений шлях проєкту')
        return folder

    def get(self, ident):
        folder=self._folder(ident)
        row=json.loads((folder/'project.json').read_text(encoding='utf-8'))
        game=folder/'game'
        if row.get('id')!=ident or row.get('kind') not in KINDS or not isinstance(row.get('title'),str) or game.is_symlink() or not (game/'index.html').is_file():
            raise ValueError('Пошкоджений проєкт')
        return row,game

    def create(self, kind, title):
        kind=kind.lower()
        title=title.strip()
        if kind not in KINDS or not 1<=len(title)<=100 or any(ord(c)<32 for c in title):
            raise ValueError('Оберіть Shopkeeper або Adventure і назву від 1 до 100 символів.')
        ident=uuid4().hex[:12]
        folder=self._folder(ident)
        folder.mkdir()
        try:
            game=folder/'game'
            game.mkdir()
            row={'id':ident,'kind':kind,'title':title}
            (folder/'project.json').write_text(json.dumps(row,ensure_ascii=False),encoding='utf-8')
            (game/'index.html').write_text(starter(kind,title,ident),encoding='utf-8')
        except Exception:
            shutil.rmtree(folder)
            raise
        return row,game

    def list(self):
        return [self.get(f.name)[0] for f in sorted(self.root.iterdir()) if f.is_dir() and re.fullmatch(r'[a-f0-9]{12}',f.name)]

    def active(self):
        if not self.selection.exists():return 'legacy'
        ident=json.loads(self.selection.read_text(encoding='utf-8'))['id']
        if ident!='legacy':self.get(ident)
        return ident

    def select(self,ident):
        if ident!='legacy':self.get(ident)
        tmp=self.root/('active-'+uuid4().hex+'.tmp')
        try:
            tmp.write_text(json.dumps({'id':ident}),encoding='utf-8')
            tmp.replace(self.selection)
        finally:
            tmp.unlink(missing_ok=True)

    def developer(self,ident):
        from developer_engine import DeveloperEngine
        row,root=self.get(ident)
        return DeveloperEngine(root,goal=KINDS[row['kind']]+' Назва: '+row['title'],
                               entry='index.html', game_kind=row['kind'])

def verify_game(page,kind):
    """Core interaction checks; not just loading a page. Fresh browser per test."""
    if kind=='shopkeeper':
        page.click('#buy'); assert 'Монети: 35 | Зілля: 3' in page.locator('#stats').inner_text()
        page.click('#sell'); assert 'Монети: 43 | Зілля: 2' in page.locator('#stats').inner_text()
        page.click('#sell'); page.click('#sell'); assert page.locator('#sell').is_disabled()
        page.click('#next'); assert 'День: 2' in page.locator('#stats').inner_text()
    elif kind=='adventure':
        assert page.locator('#attack').is_disabled()
        page.click('#explore'); page.click('#attack')
        assert 'Здоров’я: 10/12 | Вартовий: 3' in page.locator('#stats').inner_text()
        page.click('#attack'); assert 'Монети: 5 | Перемоги: 1' in page.locator('#stats').inner_text()
        page.click('#rest'); assert 'Здоров’я: 12/12' in page.locator('#stats').inner_text()
    else:
        raise ValueError('Не підтримуваний жанр')
    page.click('#reset')
    start='Монети: 40 | Зілля: 2' if kind=='shopkeeper' else 'Здоров’я: 12/12 | Вартовий: 0'
    assert start in page.locator('#stats').inner_text()
