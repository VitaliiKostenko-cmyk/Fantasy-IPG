"""Original unified Shopkeeper offline starter. One pure reducer and one save."""
import html
import json

RULES = r"""
const WORLD_SCHEMA=4;
const NPC_ART={}; // KLYVRA_NPC_ART
const ITEMS={potion:{name:'Зілля',buy:5,sell:8,demand:4},herb:{name:'Трави',buy:3,sell:5,demand:3},ore:{name:'Руда',buy:6,sell:9,demand:2}};
const LOCATIONS={shop:'Крамниця',market:'Ринкова площа',guild:'Гільдія',woods:'Лісова стежка',inn:'Таверна'};
const PHASES=['Ранок','День','Вечір','Ніч'];
const EDGES={shop:['market'],market:['shop','guild','woods','inn'],guild:['market'],woods:['market'],inn:['market']};
const initial=()=>({gold:40,potion:2,herb:0,ore:0,sold:0,day:1,phase:0,location:'shop',
  demandPotion:4,demandHerb:3,demandOre:2,warehouse:0,contracts:0,fulfilled:0,
  hp:12,focus:3,mana:4,foe:0,foeKind:'none',wins:0,steps:0,rank:0,xp:0,
  guardTrust:0,merchantTrust:0,innTrust:0,talkGuard:0,talkMerchant:0,talkInn:0,
  expeditions:0,quest:0,questWins:0,defeats:0});
const integer=(v,lo=0,hi=1000000)=>Number.isSafeInteger(v)&&v>=lo&&v<=hi;
const cap=s=>12+6*s.warehouse;
const stock=s=>s.potion+s.herb+s.ore;
const level=s=>1+Math.floor(s.xp/10);
const hpMax=s=>12+Math.min(8,level(s)-1);
const demandKey=k=>'demand'+k[0].toUpperCase()+k.slice(1);
const prices=(s,k)=>({buy:ITEMS[k].buy+(s.day-1)%3-(s.merchantTrust>=3?1:0),sell:ITEMS[k].sell+(s.day-1)%3});
const isAt=(s,l)=>!s.foe&&s.location===l;
const advance=s=>Math.min(3,s.phase+1);
function validState(s){
  if(!s||typeof s!=='object'||Array.isArray(s))return false;
  const base=initial(),keys=Object.keys(base);
  if(Object.keys(s).length!==keys.length||!keys.every(k=>Object.hasOwn(s,k)))return false;
  if(!keys.filter(k=>typeof base[k]==='number').every(k=>integer(s[k])))return false;
  return Object.hasOwn(LOCATIONS,s.location)&&['none','stone','thorn'].includes(s.foeKind)&&
    s.day>=1&&s.phase<=3&&s.warehouse<=2&&stock(s)<=cap(s)&&s.rank<=3&&
    s.hp>=1&&s.hp<=hpMax(s)&&s.focus<=3&&s.mana<=4&&s.foe<=16&&
    (s.foe===0)===(s.foeKind==='none')&&(!s.foe||s.location==='woods')&&
    s.wins<=s.steps&&s.expeditions<=2&&s.steps>=s.expeditions&&s.contracts<=s.day&&s.fulfilled<=1&&
    s.demandPotion<=4&&s.demandHerb<=3&&s.demandOre<=2&&
    ['guardTrust','merchantTrust','innTrust'].every(k=>s[k]<=10)&&
    ['talkGuard','talkMerchant','talkInn'].every(k=>s[k]<=s.day)&&
    s.quest<=2&&s.questWins<=1&&(s.quest!==2||s.questWins===1)&&(s.quest!==0||s.questWins===0);
}
function tradePlan(s){
  if(!isAt(s,'shop'))return null;
  let buy=Math.min(Math.max(0,s.demandPotion+(s.fulfilled?0:2)-s.potion),cap(s)-stock(s));
  const {buy:unit,sell}=prices(s,'potion');
  const spend=n=>n*unit-2*Math.floor(n/3);
  while(buy>0&&spend(buy)>s.gold)buy--;
  const contract=!s.fulfilled&&s.potion+buy>=2?2:0;
  const sales=Math.min(s.demandPotion,s.potion+buy-contract);
  const qty=contract+sales, revenue=qty*sell+(contract?4:0);
  return {buy,spend:spend(buy),contract,sales,qty,revenue,net:revenue-spend(buy)};
}
const STRIKES={attack:[3,0,0,2],power:[5,1,0,2],heavy:[7,2,0,2],precision:[4,1,0,1],parry:[2,1,0,0],magic:[6,0,2,1]};
function strikePreview(s,a){
  const p=STRIKES[a];
  if(!Object.hasOwn(STRIKES,a)||!s.foe||s.focus<p[1]||s.mana<p[2])return null;
  const damage=Math.min(s.foe,p[0]+s.rank+(a==='magic'?0:Math.min(2,level(s)-1)));
  return {damage,focus:p[1],mana:p[2],retaliation:damage===s.foe?0:p[3]};
}
function combatPlan(s){
  if(!s.foe)return null;
  const memo=new Map();
  function solve(t){
    if(!t.foe)return {hp:t.hp,focus:t.focus,mana:t.mana,turns:0,first:null};
    const key=[t.hp,t.foe,t.focus,t.mana].join(':');
    if(memo.has(key))return memo.get(key);
    let best=null;
    function consider(n,id){
      if(n.hp<=0)return;
      const tail=solve(n);if(!tail)return;
      const c={...tail,turns:tail.turns+1,first:id};
      if(!best||c.hp>best.hp||(c.hp===best.hp&&(c.turns<best.turns||(c.turns===best.turns&&c.focus+c.mana>best.focus+best.mana))))best=c;
    }
    for(const id of Object.keys(STRIKES)){
      const p=strikePreview(t,id);
      if(p)consider({...t,foe:t.foe-p.damage,hp:t.hp-p.retaliation,focus:t.focus-p.focus,mana:t.mana-p.mana},id);
    }
    if(t.focus<3)consider({...t,hp:t.hp-1,focus:t.focus+1},'guard');
    memo.set(key,best);return best;
  }
  return solve(s);
}
function action(s,a){
  const no=msg=>[s,msg||'Ця дія зараз недоступна.'];
  const yes=(patch,msg)=>{
    const n={...s,...patch};return validState(n)?[n,msg]:no('Досягнуто межі стану. Дію не виконано.');
  };
  if(a==='reset')return [initial(),'Нова історія.'];
  if(a==='tactic'){const p=combatPlan(s);if(!p)return no('Безпечного плану немає. Відступіть.');a=p.first;}
  const strike=strikePreview(s,a);
  if(strike){
    if(strike.damage===s.foe){
      const loot=s.foeKind==='thorn'?'herb':'ore', room=stock(s)<cap(s),xp=s.xp+5;
      return yes({foe:0,foeKind:'none',focus:s.focus-strike.focus,mana:s.mana-strike.mana,
        gold:s.gold+5,wins:s.wins+1,xp,questWins:s.quest===1?1:s.questWins,[loot]:s[loot]+(room?1:0)},
        'Перемога! +5 монет, +5 досвіду'+(room?', здобич: '+ITEMS[loot].name:'. Склад заповнений; здобич залишено')+'.');
    }
    const hp=s.hp-strike.retaliation;
    if(hp<=0)return yes({hp:1,foe:0,foeKind:'none',location:'inn',gold:Math.max(0,s.gold-3),defeats:s.defeats+1},'Поразка. Вас доправлено до таверни; можна відновитися.');
    return yes({foe:s.foe-strike.damage,hp,focus:s.focus-strike.focus,mana:s.mana-strike.mana},'Удар '+strike.damage+', відповідь '+strike.retaliation+'.');
  }
  if(s.foe){
    if(a==='retreat')return yes({foe:0,foeKind:'none',hp:Math.max(1,s.hp-1),location:'market'},'Відступ на площу.');
    if(a==='guard'&&s.focus<3&&s.hp>1)return yes({hp:s.hp-1,focus:s.focus+1},'Захист: +1 зосередження, −1 HP.');
    if(a==='heal'&&s.potion>0&&s.hp<hpMax(s))return yes({potion:s.potion-1,hp:Math.min(hpMax(s),s.hp+5)},'Використано зілля зі спільного запасу.');
    return no('Спочатку завершіть бій або відступіть.');
  }
  if(a.startsWith('go_')){
    const loc=a.slice(3);if(!EDGES[s.location].includes(loc))return no('Спершу перейдіть через площу.');
    return yes({location:loc},'Ви прибули: '+LOCATIONS[loc]+'.');
  }
  if(a==='wait'&&s.phase<3)return yes({phase:s.phase+1},'Настав '+PHASES[s.phase+1]+'.');
  if(a==='next'&&(isAt(s,'shop')||isAt(s,'inn')))return yes({day:s.day+1,phase:0,fulfilled:0,expeditions:0,
    demandPotion:4,demandHerb:3,demandOre:2,hp:hpMax(s),focus:3,mana:4},'Новий день. Попит та ресурси відновлено.');
  if(a==='explore'&&isAt(s,'woods')&&s.expeditions<2&&s.phase<3){
    const kind=(s.day+s.expeditions)%2?'stone':'thorn';
    return yes({foe:6+Math.min(10,s.wins*2),foeKind:kind,steps:s.steps+1,expeditions:s.expeditions+1,phase:advance(s)},
      kind==='stone'?'Кам’яний сторож перекрив шлях.':'Тернова істота вийшла зі сховку.');
  }
  if(a==='heal'&&s.potion>0&&s.hp<hpMax(s))return yes({potion:s.potion-1,hp:Math.min(hpMax(s),s.hp+5)},'Використано зілля.');
  if(a==='rest'&&isAt(s,'inn')&&(s.hp<hpMax(s)||s.focus<3||s.mana<4)){
    const charge=Math.min(3,s.gold);
    return yes({gold:s.gold-charge,hp:hpMax(s),focus:3,mana:4,phase:advance(s)},'Відновлення у таверні. Витрати: '+charge+'.');
  }
  if(a==='smith'&&isAt(s,'market')&&s.phase<3&&s.rank<3&&s.gold>=8+4*s.rank)
    return yes({gold:s.gold-8-4*s.rank,rank:s.rank+1},'Коваль покращив спорядження.');
  if(a==='expand'&&isAt(s,'shop')&&s.warehouse<2&&s.gold>=15+10*s.warehouse)
    return yes({gold:s.gold-15-10*s.warehouse,warehouse:s.warehouse+1},'Склад розширено на 6 місць.');
  if(a==='trade_plan'&&s.phase<3){
    const p=tradePlan(s);
    if(p&&p.qty)return yes({gold:s.gold+p.net,potion:s.potion+p.buy-p.qty,sold:s.sold+p.qty,
      demandPotion:s.demandPotion-p.sales,fulfilled:p.contract?1:s.fulfilled,contracts:s.contracts+(p.contract?1:0)},
      'План: закупівля '+p.buy+', збут '+p.qty+', каса +'+p.net+'.');
  }
  const trade=/^(buy|sell)_(potion|herb|ore)$/.exec(a);
  if(trade&&s.phase<3){
    const [,op,k]=trade,p=prices(s,k),dk=demandKey(k);
    if(op==='buy'&&isAt(s,'market')&&stock(s)<cap(s)&&s.gold>=p.buy)return yes({gold:s.gold-p.buy,[k]:s[k]+1},'Закупівля: '+ITEMS[k].name+'.');
    if(op==='sell'&&isAt(s,'shop')&&s[k]>0&&s[dk]>0)return yes({gold:s.gold+p.sell,[k]:s[k]-1,[dk]:s[dk]-1,sold:s.sold+1},'Продано: '+ITEMS[k].name+'.');
  }
  if(a==='contract'&&isAt(s,'guild')&&s.phase<3&&!s.fulfilled&&s.potion>=2)
    return yes({gold:s.gold+2*prices(s,'potion').sell+4,potion:s.potion-2,contracts:s.contracts+1,fulfilled:1,sold:s.sold+2,
      guardTrust:Math.min(10,s.guardTrust+1)},'Замовлення гільдії виконано.');
  const npc={talk_guard:['guild','Guard','Варта: «Допоможете захистити лісову стежку?»'],
    talk_merchant:['market','Merchant','Торговець: «Постійним партнерам надам знижку.»'],
    talk_inn:['inn','Inn','Господиня: «У таверні завжди можна відпочити.»']};
  if(Object.hasOwn(npc,a)){
    const [loc,key,msg]=npc[a],talk='talk'+key,trust=key[0].toLowerCase()+key.slice(1)+'Trust';
    if(isAt(s,loc)&&(loc==='inn'||s.phase<3)&&s[talk]!==s.day)return yes({[talk]:s.day,[trust]:Math.min(10,s[trust]+1)},msg);
  }
  if(a==='quest_accept'&&isAt(s,'guild')&&s.quest===0&&s.guardTrust>0&&s.phase<3)
    return yes({quest:1},'Доручення: переможіть істоту на лісовій стежці.');
  if(a==='quest_claim'&&isAt(s,'guild')&&s.quest===1&&s.questWins===1&&s.phase<3)
    return yes({quest:2,gold:s.gold+12,xp:s.xp+5,guardTrust:Math.min(10,s.guardTrust+2)},'Доручення виконано. +12 монет, +5 досвіду.');
  return no();
}
function encodeSave(s){if(!validState(s))throw Error('Invalid state');return JSON.stringify({version:WORLD_SCHEMA,project:PROJECT_ID,state:s});}
function decodeSave(raw){
  if(typeof raw!=='string'||raw.length>64000)throw Error('Invalid save size');
  const d=JSON.parse(raw);
  if(!d||d.project!==PROJECT_ID||!d.state||typeof d.state!=='object'||Array.isArray(d.state))throw Error('Invalid save');
  let s=d.state;
  if([1,2,3].includes(d.version)){
    const keys=['gold','stock','sold','day',...(d.version>=2?['demand','contracts','fulfilled']:[]),...(d.version===3?['warehouse']:[])];
    if(Object.keys(s).length!==keys.length||!keys.every(k=>Object.hasOwn(s,k)&&integer(s[k])))throw Error('Invalid legacy save');
    s={...initial(),gold:s.gold,potion:s.stock,sold:s.sold,day:s.day,demandPotion:s.demand??4,
        contracts:s.contracts??0,fulfilled:s.fulfilled??0,warehouse:s.warehouse??0};
  }else if(d.version!==WORLD_SCHEMA)throw Error('Unknown version');
  if(!validState(s))throw Error('Invalid state');
  return s;
}
"""

UI = r"""
const by=id=>document.getElementById(id);
const SAVE_KEY='klyvra:save:v1:'+PROJECT_ID;
const LABELS={go_shop:'Крамниця',go_market:'Площа',go_guild:'Гільдія',go_woods:'Лісова стежка',go_inn:'Таверна',wait:'Зачекати',next:'Новий день',explore:'Дослідити',attack:'Удар',power:'Сильний удар',heavy:'Рішучий удар',precision:'Точний удар',parry:'Контрудар',magic:'Руна',guard:'Захист',tactic:'Тактика',retreat:'Відступити',heal:'Використати зілля',rest:'Відпочити',smith:'Покращити спорядження',expand:'Розширити склад',trade_plan:'Торговий план',contract:'Виконати замовлення',talk_guard:'Розмова з вартою',talk_merchant:'Розмова з торговцем',talk_inn:'Розмова з господинею',quest_accept:'Взяти доручення',quest_claim:'Отримати нагороду'};
const CONTEXT={shop:['trade_plan','sell_potion','sell_herb','sell_ore','expand','next'],market:['buy_potion','buy_herb','buy_ore','talk_merchant','smith'],guild:['talk_guard','contract','quest_accept','quest_claim'],woods:['explore'],inn:['talk_inn','rest','next']};
const DESCRIPTION={shop:'Ваші полиці та книга прибутків. Продайте товари місцевим покупцям.',market:'Торговці з різних земель привозять сировину й зілля.',guild:'Варта стежить за дорогами. Тут приймають замовлення й доручення.',woods:'Стара стежка за містом. Дослідження приносить сировину, але може закінчитися боєм.',inn:'Тепла зала. Відновіть сили перед новою подорожжю.'};
function buttons(parent,ids,s){
  const panel=by(parent);panel.replaceChildren();
  for(const id of ids){
    const b=document.createElement('button');b.id=id;b.dataset.action=id;
    let label=LABELS[id];
    const trade=/^(buy|sell)_(potion|herb|ore)$/.exec(id);
    if(trade){const [,op,k]=trade;label=(op==='buy'?'Купити':'Продати')+' · '+ITEMS[k].name+' · '+prices(s,k)[op];}
    if(id==='trade_plan'){const p=tradePlan(s);label+=' · '+(p?p.qty+' шт., каса '+p.net:'—');}
    if(id==='smith')label+=' · '+(8+4*s.rank);
    if(id==='expand')label+=' · '+(15+10*s.warehouse);
    const strike=strikePreview(s,id);if(strike)label+=' · −'+strike.damage+' HP ворогу, '+strike.retaliation+' відповідь';
    if(id==='tactic'){const p=combatPlan(s);if(p)label+=' · '+LABELS[p.first]+' → '+p.hp+' HP';}
    b.textContent=label||id;b.disabled=action(s,id)[0]===s;
    panel.append(b);
  }
}
function render(s){
  by('stats').textContent='Монети: '+s.gold+' | День: '+s.day+' · '+PHASES[s.phase]+' | Рівень: '+level(s)+' | Досвід: '+s.xp;
  by('location').textContent=LOCATIONS[s.location];
  by('scene').dataset.location=s.location;
  const profile={guild:'guard',market:'merchant',inn:'innkeeper'}[s.location];
  const image=by('npc_art'),src=NPC_ART[profile];
  if(src){if(image.getAttribute('src')!==src){image.hidden=true;image.src=src;}else if(image.complete&&image.naturalWidth)image.hidden=false;}
  else{image.hidden=true;image.removeAttribute('src');}
  by('description').textContent=s.foe?'Загроза: '+(s.foeKind==='stone'?'Кам’яний сторож':'Тернова істота')+' · '+s.foe+' HP':DESCRIPTION[s.location];
  by('hp').textContent=s.hp+'/'+hpMax(s);by('hpbar').max=hpMax(s);by('hpbar').value=s.hp;
  by('focus').textContent=s.focus+'/3';by('mana').textContent=s.mana+'/4';
  by('gear').textContent=s.rank+'/3';by('inventory').textContent='Зілля: '+s.potion+' · Трави: '+s.herb+' · Руда: '+s.ore;
  by('capacity').textContent=stock(s)+'/'+cap(s);
  by('demand').textContent='Попит: '+s.demandPotion+' зілля · '+s.demandHerb+' трав · '+s.demandOre+' руди';
  by('relationships').textContent='Варта '+s.guardTrust+' · Торговець '+s.merchantTrust+' · Таверна '+s.innTrust;
  by('quest').textContent=['Немає активного доручення',s.questWins?'Поверніться до гільдії':'Переможіть істоту в лісі','Доручення виконано'][s.quest];
  by('record').textContent='Продано '+s.sold+' · Замовлень '+s.contracts+' · Перемог '+s.wins;
  buttons('travel',s.foe?[]:EDGES[s.location].map(l=>'go_'+l),s);
  buttons('actions',s.foe?['attack','power','heavy','precision','parry','magic','guard','tactic','retreat','heal']:[...CONTEXT[s.location],'heal','wait'],s);
}
let state=initial();
by('npc_art').addEventListener('load',()=>{by('npc_art').hidden=false;});
by('npc_art').addEventListener('error',()=>{by('npc_art').hidden=true;});
render(state);
document.addEventListener('click',e=>{
  const b=e.target.closest('button[data-action]');if(!b||b.disabled)return;
  const cmd=b.dataset.action;
  try{
    if(cmd==='save'){localStorage.setItem(SAVE_KEY,encodeSave(state));by('log').textContent='Збережено.';return;}
    if(cmd==='load'){const raw=localStorage.getItem(SAVE_KEY);if(raw===null){by('log').textContent='Збереження ще немає.';return;} const n=decodeSave(raw);state=n;render(state);by('log').textContent='Відновлено.';return;}
    if(cmd==='export'){const url=URL.createObjectURL(new Blob([encodeSave(state)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='shopkeeper-'+PROJECT_ID+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);return;}
    if(cmd==='reset'&&!confirm('Почати нову історію? Збережений файл не буде видалено.'))return;
    const [next,msg]=action(state,cmd);state=next;render(state);by('log').textContent=msg;
  }catch(err){by('log').textContent='Дію не виконано: збереження недоступне або пошкоджене.';}
});
by('import').addEventListener('change',async e=>{
  const f=e.target.files[0];if(!f)return;
  try{if(f.size>64000)throw Error('size');const next=decodeSave(await f.text());state=next;render(state);by('log').textContent='Файл відновлено.';}
  catch(err){by('log').textContent='Файл пошкоджений або належить іншому проєкту. Прогрес не змінено.';}
  finally{e.target.value='';}
});
"""

CSS = """
:root{font-family:system-ui,sans-serif;color:#ece7d9;background:#1b231f;color-scheme:dark;line-height:1.45}
*{box-sizing:border-box}body{margin:0 auto;max-width:1220px;padding:24px}header{display:flex;align-items:end;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-bottom:20px}h1,h2,h3,p{margin:0}h1,h2{font-family:Georgia,serif;color:#ead0a0}h1{font-size:2.1rem}h2{font-size:1.8rem}header p,.muted{color:#b8c5b7}
.grid{display:grid;grid-template-columns:minmax(0,2fr) minmax(240px,1fr);gap:16px}
.panel{border:1px solid #526554;background:#29382f;border-radius:12px;padding:18px}
#scene{position:relative;background:linear-gradient(130deg,#514b35,#2e4437);min-height:145px;padding:24px;display:flex;justify-content:center;flex-direction:column;border-radius:10px;margin-bottom:16px}
#scene[data-location=woods]{background:linear-gradient(125deg,#1e453e,#4c6036)}
#scene[data-location=market]{background:linear-gradient(125deg,#68513b,#3e5145)}
#scene[data-location=guild]{background:linear-gradient(125deg,#424a58,#303d3b)}
#scene[data-location=inn]{background:linear-gradient(125deg,#654c37,#343e32)}
#npc_art{max-height:250px;max-width:40%;object-fit:contain;align-self:center;margin:6px 0 0}#npc_art[hidden]{display:none}
#description{max-width:42em;margin-top:8px;color:#e5dfc9}
#stats{font-variant-numeric:tabular-nums;color:#e8cd97;font-weight:650}
h3{font-size:1rem;margin:12px 0 8px;color:#d3c3a0}
button,.import{font:inherit;font-size:.92rem;background:#d7bf8d;color:#202c24;border:1px solid transparent;border-radius:7px;padding:9px 12px;cursor:pointer}
button:disabled{background:#34473b;color:#adbaad;cursor:default;border-color:#516455}
button:focus-visible,.import:focus-within{outline:3px solid #f7dd9a;outline-offset:2px}
.actions{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:12px}
#log{border-left:3px solid #d7bf8d;padding:10px 12px;background:#202d26;min-height:66px;margin-top:16px}
.side{display:grid;align-content:start;gap:14px}.side section{border-bottom:1px solid #516455;padding-bottom:12px}
progress{width:100%;accent-color:#9bb986;height:13px}
footer{display:flex;gap:8px;flex-wrap:wrap;margin-top:18px;align-items:center}.import input{max-width:210px;font-size:.85rem}
@media(max-width:750px){body{padding:12px}.grid{grid-template-columns:1fr}header{align-items:start}.panel{padding:12px}}
"""

def build(title, project_id):
    name=html.escape(title)
    return f'''<!doctype html><html lang="uk"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{name}</title><style>{CSS}</style></head>
<body><header><div><h1>{name}</h1><p>Крамниця та дороги</p></div><p id="stats" aria-live="polite"></p></header>
<main class="grid"><article class="panel"><div id="scene"><h2 id="location"></h2><p id="description"></p><img id="npc_art" hidden alt="Затверджений портрет NPC"></div>
<h3>Куди піти</h3><nav id="travel" class="actions" aria-label="Локації"></nav>
<h3>Дії</h3><div class="actions" id="actions"></div><p id="log" aria-live="polite">Крамниця відкрита. Виберіть дію або вирушайте на площу.</p></article>
<aside class="panel side"><section><h3>Мандрівник</h3>Здоров’я <span id="hp"></span><progress id="hpbar" aria-label="Здоров’я"></progress><p>Зосередження: <span id="focus"></span> · Мана: <span id="mana"></span></p><p>Спорядження: <span id="gear"></span></p></section>
<section><h3>Склад <span id="capacity"></span></h3><p id="inventory"></p><p id="demand" class="muted"></p></section>
<section><h3>Стосунки</h3><p id="relationships"></p><h3>Доручення</h3><p id="quest"></p></section><p id="record" class="muted"></p></aside></main>
<footer><button id="save" data-action="save">Зберегти</button><button id="load" data-action="load">Відновити</button><button id="export" data-action="export">Експорт збереження</button><label class="import">Імпорт <input id="import" type="file" accept=".json,application/json"></label><button id="reset" data-action="reset">Нова гра</button></footer>
<script>const PROJECT_ID={json.dumps(project_id)};{RULES}{UI}</script></body></html>'''

def verify_world(page):
    """Exercise one connected cycle in the actual browser; reset on completion."""
    if page.evaluate('JSON.stringify(state)!==JSON.stringify(initial())'):
        raise ValueError('Browser check requires fresh game state')
    page.click('#trade_plan')
    assert page.evaluate('state.gold')==74 and page.evaluate('state.potion')==0
    page.click('#go_market');page.click('#buy_potion')
    assert page.evaluate('state.gold')==69 and page.evaluate('state.potion')==1
    page.click('#go_guild');page.click('#talk_guard');page.click('#quest_accept')
    page.click('#go_market');page.click('#go_woods');page.click('#explore')
    assert page.evaluate('state.foe')>0
    for _ in range(30):
        if not page.evaluate('state.foe'):break
        assert not page.locator('#tactic').is_disabled()
        page.click('#tactic')
    assert page.evaluate('state.wins')==1 and page.evaluate('state.ore+state.herb')==1
    page.click('#go_market');page.click('#go_guild');page.click('#quest_claim')
    assert page.evaluate('state.quest')==2 and page.evaluate('state.xp')==10
    page.click('#go_market');page.click('#go_shop');page.click('#sell_ore')
    assert page.evaluate('state.ore')==0 and page.evaluate('state.gold')==95
    page.click('#save')
    snapshot=page.evaluate('JSON.stringify(state)')
    page.reload();page.click('#load')
    assert page.evaluate('JSON.stringify(state)')==snapshot
    page.evaluate('localStorage.removeItem(SAVE_KEY);state=initial();render(state)')
