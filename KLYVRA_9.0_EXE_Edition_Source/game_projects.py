"""Isolated original game workspaces, with playable offline starters."""
import html
import json
import re
import shutil
from pathlib import Path
from uuid import uuid4

KINDS = {
    'shopkeeper': 'Оригінальна гра про торгівлю, спільний інвентар, NPC, економіку, дослідження, бої, прогресію та збереження.',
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
const legacyInitial=()=>({gold:40,stock:2,sold:0,day:1});
const v2Initial=()=>({...legacyInitial(),demand:4,contracts:0,fulfilled:0});
const initial=()=>({...v2Initial(),warehouse:0});
const cost=s=>5+(s.day-1)%3;
const price=s=>cost(s)+3;
const capacity=s=>12+6*s.warehouse;
const expansion=s=>15+10*s.warehouse;
const wholesale=s=>3*cost(s)-2;
const plannedCost=(s,qty)=>Math.floor(qty/3)*wholesale(s)+(qty%3)*cost(s);
function plannedQty(s){
  let qty=Math.min(Math.max(0,s.demand+(s.fulfilled?0:2)-s.stock),Math.max(0,capacity(s)-s.stock));
  while(qty>0&&plannedCost(s,qty)>s.gold)qty--;
  return qty;
}
const restockQty=s=>Math.min(2,Math.max(0,capacity(s)-s.stock),Math.floor(s.gold/cost(s)));
function settlement(s){
  const contract=!s.fulfilled&&s.stock>=2?2:0;
  const sales=Math.min(s.stock-contract,s.demand);
  return {contract,sales,qty:contract+sales,revenue:(contract+sales)*price(s)+(contract?4:0)};
}
// Preview and execute the same atomic buy/settle transaction. No advance
// charge, hidden restock loop, or sale above available demand.
function tradePlan(s){
  const buy=plannedQty(s), spend=plannedCost(s,buy);
  const q=settlement({...s,stock:s.stock+buy});
  return {buy,spend,...q,net:q.revenue-spend};
}
function validState(s){
  return exactState(s,initial())&&s.day>=1&&s.demand<=4&&s.fulfilled<=1&&s.contracts<=s.day&&s.warehouse<=2&&s.stock<=capacity(s);
}
function action(s,a){
  if(a==='trade_plan'){
    const p=tradePlan(s);
    if(p.qty>0){
      return [{...s,gold:s.gold+p.net,stock:s.stock+p.buy-p.qty,sold:s.sold+p.qty,demand:s.demand-p.sales,contracts:s.contracts+(p.contract?1:0),fulfilled:p.contract?1:s.fulfilled},
      'План виконано: закупівля '+p.buy+' за '+p.spend+', збут '+p.qty+', виручка '+p.revenue+', зміна каси '+p.net+'.'];
    }
  }
  if(a==='settle'){
    const q=settlement(s);
    if(q.qty>0)return [{...s,gold:s.gold+q.revenue,stock:s.stock-q.qty,sold:s.sold+q.qty,demand:s.demand-q.sales,contracts:s.contracts+(q.contract?1:0),fulfilled:q.contract?1:s.fulfilled},'Гільдія: '+q.contract+' шт.; ринок: '+q.sales+' шт.; виручка '+q.revenue+' монет.'];
  }
  if(a==='buy' &&s.gold>=cost(s)&&s.stock<capacity(s))return [{...s,gold:s.gold-cost(s),stock:s.stock+1},'Придбано зілля за '+cost(s)+' монет.'];
  if(a==='plan_order'&&plannedQty(s)>0){const qty=plannedQty(s);return [{...s,gold:s.gold-plannedCost(s,qty),stock:s.stock+qty},'Закуплено під попит: '+qty+' шт. за '+plannedCost(s,qty)+' монет.'];}
  if(a==='restock'&&restockQty(s)>0){const qty=restockQty(s);return [{...s,gold:s.gold-qty*cost(s),stock:s.stock+qty},'Дозакуплено '+qty+' зілля.'];}
  if(a==='wholesale'&&s.gold>=wholesale(s)&&s.stock<=capacity(s)-3)return [{...s,gold:s.gold-wholesale(s),stock:s.stock+3},'Оптова партія: 3 зілля, знижка 2 монети.'];
  if(a==='expand'&&s.warehouse<2&&s.gold>=expansion(s))return [{...s,gold:s.gold-expansion(s),warehouse:s.warehouse+1},'Склад розширено на 6 місць.'];
  if(a==='sell'&&s.stock>0&&s.demand>0)return [{...s,gold:s.gold+price(s),stock:s.stock-1,sold:s.sold+1,demand:s.demand-1},'Продано зілля за '+price(s)+' монет.'];
  if(a==='sell_all'&&s.stock>0&&s.demand>0){
    const qty=Math.min(s.stock,s.demand);
    return [{...s,gold:s.gold+qty*price(s),stock:s.stock-qty,sold:s.sold+qty,demand:s.demand-qty},'Продано '+qty+' зілля за '+qty*price(s)+' монет.'];
  }
  if(a==='clearance'&&s.stock>0&&s.demand===0){
    const qty=Math.min(s.stock,3), revenue=qty*Math.max(1,cost(s)-1);
    return [{...s,gold:s.gold+revenue,stock:s.stock-qty,sold:s.sold+qty},'Розпродаж залишків: '+qty+' шт. за '+revenue+' монет.'];
  }
  if(a==='contract'&&s.stock>=2&&!s.fulfilled)return [{...s,gold:s.gold+2*price(s)+4,stock:s.stock-2,sold:s.sold+2,contracts:s.contracts+1,fulfilled:1},'Замовлення гільдії виконано. Бонус 4 монети.'];
  if(a==='next')return [{...s,day:s.day+1,demand:4,fulfilled:0},'Новий торговий день. Попит відновлено.'];
  if(a==='reset')return [initial(),'Новий початок.'];
  return [s,'Недостатньо монет або товару.'];
}
function render(s){
  by('stats').textContent='Монети: '+s.gold+' | Зілля: '+s.stock+' | Продано: '+s.sold+' | День: '+s.day+' | Попит: '+s.demand+' | Замовлення: '+s.contracts+' | Склад: '+s.stock+'/'+capacity(s);
  const p=tradePlan(s);by('trade_plan').disabled=p.qty===0;by('trade_plan').textContent='Торговий план · закупівля '+p.buy+', збут '+p.qty+', каса +'+p.net;
  const q=settlement(s);by('settle').disabled=q.qty===0;by('settle').textContent='Збут за день · '+q.qty+' шт. за '+q.revenue+' монет';
  by('buy').disabled=s.gold<cost(s)||s.stock>=capacity(s);
  by('plan_order').disabled=plannedQty(s)===0;by('plan_order').textContent='Закупівля під попит · '+plannedQty(s)+' шт. за '+plannedCost(s,plannedQty(s));
  by('next').textContent='Наступний день · закупівля '+cost({...s,day:s.day+1});
  by('restock').disabled=restockQty(s)===0;by('restock').textContent='Дозакупити · '+restockQty(s)+' шт. за '+restockQty(s)*cost(s);
  by('wholesale').disabled=s.gold<wholesale(s)||s.stock>capacity(s)-3;
  by('expand').disabled=s.warehouse>=2||s.gold<expansion(s);
  by('expand').textContent=s.warehouse>=2?'Склад максимальний':'Розширити склад · '+expansion(s);
  by('wholesale').textContent='Опт 3 шт. · '+wholesale(s);
  by('sell').disabled=s.stock===0||s.demand===0;
  by('sell_all').disabled=s.stock===0||s.demand===0;
  by('sell_all').textContent='Продати партію · '+Math.min(s.stock,s.demand)+' шт.';
  by('clearance').disabled=s.stock===0||s.demand!==0;
  by('clearance').textContent='Розпродаж · '+Math.min(s.stock,3)+' шт. за '+Math.min(s.stock,3)*Math.max(1,cost(s)-1);
  by('contract').disabled=s.stock<2||s.fulfilled===1;
  by('buy').textContent='Купити · '+cost(s);by('sell').textContent='Продати · '+price(s);
}
"""
ADVENTURE = """
const legacyInitial=()=>({hp:12,foe:0,gold:0,wins:0,steps:0,potions:0});
const v2Initial=()=>({...legacyInitial(),focus:3});
const initial=()=>({...v2Initial(),rank:0});
const smithCost=s=>8+4*s.rank;
const nextFoe=s=>6+Math.min(6,s.wins*2);
function strikePreview(s,a){
  const powers={attack:[3,0,2],power:[5,1,2],heavy:[7,2,2],precision:[4,1,1],parry:[2,1,0]};
  if(!Object.hasOwn(powers,a)||s.foe<=0||s.hp===0)return null;
  const [base,focus,counter]=powers[a];
  if(s.focus<focus)return null;
  const damage=Math.min(s.foe,base+s.rank);
  return {damage,focus,retaliation:damage===s.foe?0:counter};
}
// Explore legal strikes and defensive stance. Every edge decreases foe HP
// or player HP, so there is no cycle. Choose the best survivable sequence.
function combatPlan(s){
  if(s.hp<=0||s.foe<=0||s.foe>12||s.focus>3)return null;
  const memo=new Map();
  function solve(foe,hp,focus){
    if(foe===0)return {hp,focus,turns:0,first:null};
    const key=[foe,hp,focus].join(':');
    if(memo.has(key))return memo.get(key);
    let best=null;
    for(const id of ['attack','precision','power','heavy','parry']){
      const p=strikePreview({...s,foe,hp,focus},id);
      if(!p||hp<=p.retaliation)continue;
      const next=solve(foe-p.damage,hp-p.retaliation,focus-p.focus);
      if(!next)continue;
      const cand={...next,turns:next.turns+1,first:id};
      if(!best||cand.hp>best.hp||(cand.hp===best.hp&&(cand.turns<best.turns||(cand.turns===best.turns&&cand.focus>best.focus))))best=cand;
    }
    if(hp>1&&focus<3){
      const next=solve(foe,hp-1,focus+1);
      if(next){
        const cand={...next,turns:next.turns+1,first:'guard'};
        if(!best||cand.hp>best.hp||(cand.hp===best.hp&&(cand.turns<best.turns||(cand.turns===best.turns&&cand.focus>best.focus))))best=cand;
      }
    }
    memo.set(key,best);return best;
  }
  return solve(s.foe,s.hp,s.focus);
}
function validState(s){
  return exactState(s,initial())&&s.hp<=12&&s.foe<=12&&s.wins<=s.steps&&s.focus<=3&&s.rank<=2;
}
function action(s,a){
  if(a==='reset')return [initial(),'Нова подорож.'];
  if(s.hp===0)return [s,'Подорож завершена. Почніть заново.'];
  if(a==='explore'&&s.foe===0)return [{...s,foe:nextFoe(s),steps:s.steps+1},'На стежці з’явився кам’яний вартовий.'];
  if(a==='tactic'){const plan=combatPlan(s);if(!plan)return [s,'Безпечної серії ударів немає. Відступіть або відновіть здоров’я.'];a=plan.first;}
  const strike=strikePreview(s,a);
  if(strike){
    const foe=s.foe-strike.damage,focus=s.focus-strike.focus;
    if(foe===0)return [{...s,foe,focus,gold:s.gold+5,wins:s.wins+1},'Перемога! Здобуто 5 монет.'];
    return [{...s,foe,focus,hp:Math.max(0,s.hp-strike.retaliation)},'Удар: '+strike.damage+'. Відповідь вартового: '+strike.retaliation+'.'];
  }
  if(a==='guard'&&s.foe>0&&s.focus<3)return [{...s,hp:Math.max(0,s.hp-1),focus:Math.min(3,s.focus+1)},'Захисна стійка: втрачено 1 здоров’я, відновлено зосередження.'];
  if(a==='retreat'&&s.foe>0&&s.hp>1)return [{...s,foe:0,hp:s.hp-1},'Відступ: втрачено 1 здоров’я, без нагороди.'];
  if(a==='smith'&&s.foe===0&&s.rank<2&&s.gold>=smithCost(s))return [{...s,rank:s.rank+1,gold:s.gold-smithCost(s)},'Коваль поліпшив спорядження. Сила удару +1.'];
  if(a==='buy_potion'&&s.foe===0&&s.gold>=4)return [{...s,gold:s.gold-4,potions:s.potions+1},'Придбано лікувальне зілля.'];
  if(a==='heal'&&s.potions>0&&s.hp<12)return [{...s,hp:Math.min(12,s.hp+5),potions:s.potions-1},'Використано зілля.'];
  if(a==='camp'&&s.foe===0&&s.gold>=3&&(s.hp<12||s.focus<3))return [{...s,hp:12,focus:3,gold:s.gold-3},'Ночівля у таборі: повне відновлення за 3 монети.'];
  if(a==='rest'&&s.foe===0)return [{...s,hp:Math.min(12,s.hp+4),focus:3},'Відновлено сили та зосередження.'];
  return [s,'Ця дія зараз недоступна.'];
}
function render(s){
  by('stats').textContent='Здоров’я: '+s.hp+'/12 | Вартовий: '+s.foe+' | Монети: '+s.gold+' | Перемоги: '+s.wins+' | Зілля: '+s.potions+' | Зосередження: '+s.focus+'/3 | Спорядження: '+s.rank+'/2';
  by('smith').disabled=s.foe!==0||s.hp===0||s.rank>=2||s.gold<smithCost(s);
  by('smith').textContent=s.rank>=2?'Спорядження максимальне':'Коваль · '+smithCost(s);
  by('parry').disabled=s.foe===0||s.hp===0||s.focus===0;
  by('guard').disabled=s.foe===0||s.hp===0||s.focus===3;
  by('heavy').disabled=s.foe===0||s.hp===0||s.focus<2;
  by('precision').disabled=s.foe===0||s.hp===0||s.focus===0;
  by('explore').textContent='Дослідити · вартовий '+nextFoe(s)+' HP';
  const names={attack:'Атакувати',power:'Сильний удар',precision:'Точний удар',heavy:'Рішучий удар',parry:'Контрудар'};
  for(const [id,name] of Object.entries(names)){
    const p=strikePreview(s,id);
    by(id).textContent=p?name+' · −'+p.damage+' ворогу, −'+p.retaliation+' HP, −'+p.focus+' фокус':name;
  }
  const plan=combatPlan(s);
  by('tactic').disabled=!plan;
  by('tactic').textContent=plan?'Тактика · '+(plan.first==='guard'?'Захисна стійка':names[plan.first])+' · прогноз HP '+plan.hp+'/12':'Тактика · без безпечного плану';
  by('power').disabled=s.foe===0||s.hp===0||s.focus===0;by('retreat').disabled=s.foe===0||s.hp<=1;
  by('explore').disabled=s.foe!==0||s.hp===0;by('attack').disabled=s.foe===0||s.hp===0;
  by('camp').disabled=s.foe!==0||s.hp===0||s.gold<3||(s.hp===12&&s.focus===3);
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
function encodeSave(s){if(!validState(s))throw Error('Invalid state');return JSON.stringify({version:3,project:PROJECT_ID,state:s});}
function decodeSave(raw){
  const data=JSON.parse(raw);
  if(!data||data.project!==PROJECT_ID||![1,2,3].includes(data.version))throw Error('Invalid save');
  let candidate=data.state;
  if(data.version===1&&exactState(candidate,legacyInitial()))candidate={...initial(),...candidate};
  if(data.version===2&&exactState(candidate,v2Initial()))candidate={...initial(),...candidate};
  if(!validState(candidate))throw Error('Invalid save');
  return candidate;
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
def legacy_starter(kind, title, project_id=None):
    if kind not in KINDS:
        raise ValueError('Невідомий жанр')
    project_id=project_id or uuid4().hex[:12]
    if not re.fullmatch(r'[a-f0-9]{12}',project_id):raise ValueError('Невалідний ID проєкту')
    name=html.escape(title)
    if kind=='shopkeeper':
        desc='Закуповуйте зілля, продавайте його дорожче й ведіть власну крамницю.'
        buttons=[('buy','Купити · 5'),('restock','Дозакупити'),('plan_order','Закупівля під попит'),('wholesale','Опт 3 шт. · 13'),('sell','Продати · 8'),('sell_all','Продати партію'),('settle','Збут за день'),('trade_plan','Торговий план'),('clearance','Розпродаж залишків'),('contract','Замовлення гільдії'),('expand','Розширити склад · 15'),('next','Наступний день')]
        script=SHOP
    else:
        desc='Досліджуйте стежку, перемагайте кам’яних вартових і відновлюйте здоров’я.'
        buttons=[('explore','Дослідити'),('attack','Атакувати'),('power','Сильний удар · 1 зосередження'),('precision','Точний удар · 1 зосередження'),('heavy','Рішучий удар · 2 зосередження'),('parry','Контрудар · 1 зосередження'),('tactic','Тактика'),('guard','Захисна стійка'),('retreat','Відступити'),('rest','Відпочити'),('camp','Ночівля · 3'),('buy_potion','Купити зілля · 4'),('smith','Коваль · 8'),('heal','Випити зілля')]
        script=ADVENTURE
    controls=''.join(f'<button id="{key}" data-action="{key}">{label}</button>' for key,label in buttons+[('save','Зберегти'),('load','Завантажити'),('reset','Почати заново')])
    return f'<!doctype html><html lang="uk"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{name}</title><style>{CSS}</style></head><body><header><h1>{name}</h1><p>{desc}</p></header><main><p id="stats" aria-live="polite"></p>{controls}<p id="log" aria-live="polite">Готово до початку.</p></main><footer>Локальний ігровий прототип KLYVRA</footer><script>const PROJECT_ID={json.dumps(project_id)};{script}{COMMON}</script></body></html>'


def starter(kind, title, project_id=None):
    """All new Shopkeeper workspaces use the unified game; retain legacy readers."""
    if kind != 'shopkeeper':
        return legacy_starter(kind,title,project_id)
    project_id=project_id or uuid4().hex[:12]
    if not re.fullmatch(r'[a-f0-9]{12}',project_id):
        raise ValueError('Невалідний ID проєкту')
    from shopkeeper_world import build
    return build(title,project_id)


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

    def upgrade_shopkeeper(self,ident):
        """Explicit safe upgrade only if the starter was never customized."""
        row,game=self.get(ident)
        if row['kind']!='shopkeeper':raise ValueError('Оберіть наявний Shopkeeper.')
        entry=game/'index.html'
        if entry.is_symlink():raise ValueError('Недозволений шлях гри')
        old=entry.read_text(encoding='utf-8')
        new=starter('shopkeeper',row['title'],ident)
        if old==new:return False
        if old!=legacy_starter('shopkeeper',row['title'],ident):
            raise ValueError('Власні зміни або інша версія прототипу: автоматичне оновлення зупинено.')
        backup=game.parent/'index.pre-unified.html'
        if backup.exists():raise ValueError('Резервна копія вже існує; оновлення зупинено.')
        with backup.open('x',encoding='utf-8') as f:f.write(old)
        tmp=game/('upgrade-'+uuid4().hex+'.tmp')
        try:
            tmp.write_text(new,encoding='utf-8')
            tmp.replace(entry)
        finally:tmp.unlink(missing_ok=True)
        return True

    def bind_npc(self,ident,npc,library,selector,check):
        """Explicit integration of a hash-bound, human-approved original profile."""
        from studio_assets import digest,atomic_copy
        from PIL import Image
        profiles={'guard':'guard','merchant':'klyvra_dark_elf','innkeeper':'bartender'}
        row,game=self.get(ident)
        if row['kind']!='shopkeeper' or npc not in profiles:raise ValueError('Оберіть Shopkeeper та guard, merchant або innkeeper.')
        candidate,path,report=library.get(selector)
        if candidate.get('status')!='approved' or not (candidate.get('review') or {}).get('human'):
            raise ValueError('Потрібне явне затвердження спрайта.')
        library._verified(candidate,require_pass=True)
        if (report.get('generation') or {}).get('character_profile')!=profiles[npc]:
            raise ValueError('Спрайт не відповідає оригінальному профілю NPC.')
        with Image.open(path) as im:
            if im.mode!='RGBA':raise ValueError('Потрібен спрайт RGBA.')
        entry=game/'index.html'
        if entry.is_symlink():raise ValueError('Недозволений шлях гри.')
        old=entry.read_text(encoding='utf-8')
        pattern=r'const NPC_ART=(\{[^\n]*\}); // KLYVRA_NPC_ART'
        matches=list(re.finditer(pattern,old))
        if len(matches)!=1:raise ValueError('Не знайдено єдиний маркер NPC.')
        manifest=json.loads(matches[0].group(1))
        name=npc+'-'+candidate['sha256']+'.png'
        assets=game/'assets'
        if assets.is_symlink():raise ValueError('Недозволений шлях ресурсів.')
        assets.mkdir(exist_ok=True)
        dest=assets/name
        if dest.is_symlink() or (dest.exists() and digest(dest)!=candidate['sha256']):
            raise ValueError('Конфлікт файла ресурсу.')
        created=not dest.exists()
        if created:
            atomic_copy(path,dest)
            if digest(dest)!=candidate['sha256']:
                dest.unlink();raise ValueError('Файл змінено під час копіювання.')
        manifest[npc]='assets/'+name
        new=old[:matches[0].start()]+'const NPC_ART='+json.dumps(manifest,separators=(',',':'))+'; // KLYVRA_NPC_ART'+old[matches[0].end():]
        backup=game.parent/('npc-backup-'+uuid4().hex+'.html')
        tmp=game/('npc-'+uuid4().hex+'.tmp')
        try:
            backup.write_text(old,encoding='utf-8')
            tmp.write_text(new,encoding='utf-8')
            if entry.read_text(encoding='utf-8')!=old:raise ValueError('Гра змінилася під час підготовки.')
            tmp.replace(entry)
            check(entry)
            if entry.read_text(encoding='utf-8')!=new:raise ValueError('Гра змінилася під час тесту.')
        except Exception:
            if entry.read_text(encoding='utf-8')==new:atomic_copy(backup,entry)
            if created and entry.read_text(encoding='utf-8')==old:dest.unlink(missing_ok=True)
            raise
        finally:tmp.unlink(missing_ok=True)
        return dest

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
    if kind=='shopkeeper' and page.evaluate("typeof WORLD_SCHEMA !== 'undefined' && WORLD_SCHEMA === 4"):
        from shopkeeper_world import verify_world
        return verify_world(page)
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
    if kind=='shopkeeper':
        page.click('#trade_plan');assert 'Монети: 74 | Зілля: 0' in page.locator('#stats').inner_text()
        assert page.locator('#trade_plan').is_disabled()
    else:
        page.click('#explore')
        for _ in range(12):
            if page.locator('#tactic').is_disabled():break
            page.click('#tactic')
        assert 'Перемоги: 1' in page.locator('#stats').inner_text()
    page.click('#reset')
    assert start in page.locator('#stats').inner_text()

