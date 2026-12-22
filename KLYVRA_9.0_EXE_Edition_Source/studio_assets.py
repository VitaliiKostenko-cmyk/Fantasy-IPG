"""Persistent, hash-bound sprite review and explicit game integration."""
from datetime import datetime, timezone
import hashlib, json, os, shutil, tempfile
from pathlib import Path
from uuid import uuid4
from PIL import Image
from studio_sprite_qc import inspect_sprite
from sprite_matte import looks_like_filled_panel

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()

def stamp(): return datetime.now(timezone.utc).isoformat()

def atomic_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    try:
        tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
        os.replace(tmp,path)
    finally: tmp.unlink(missing_ok=True)

def atomic_copy(src,dst):
    dst=Path(dst)
    with tempfile.NamedTemporaryFile(dir=dst.parent,delete=False) as f:
        tmp=Path(f.name)
    try:
        shutil.copy2(src,tmp); os.replace(tmp,dst)
    finally: tmp.unlink(missing_ok=True)

class SpriteLibrary:
    def __init__(self, output, state, graphics):
        self.output=Path(output).resolve()
        self.state=Path(state)
        self.graphics=graphics
        self.output.mkdir(parents=True,exist_ok=True)
    def load(self):
        if not self.state.exists(): return {'version':1,'candidates':[],'installations':[]}
        data=json.loads(self.state.read_text(encoding='utf-8'))
        if not isinstance(data,dict) or data.get('version')!=1 or not isinstance(data.get('candidates'),list) or not isinstance(data.get('installations'),list):
            raise ValueError('Журнал спрайтів пошкоджений; оригінал не перезаписано.')
        return data
    def save(self,data): atomic_json(self.state,data)
    def _path(self,name):
        result=(self.output/name).resolve()
        if result.parent!=self.output or result.suffix.lower()!='.png' or not result.is_file():
            raise ValueError('Файл кандидата не знайдено в дозволеній папці.')
        return result
    def _verified(self,row,require_pass=False):
        path=self._path(row['file'])
        if digest(path)!=row['sha256']: raise ValueError('Файл спрайта змінений після перевірки.')
        audit=path.with_suffix('.json')
        if not audit.is_file() or digest(audit)!=row['report_sha256']: raise ValueError('Звіт кандидата змінений або відсутній.')
        report=json.loads(audit.read_text(encoding='utf-8'))
        if report.get('candidate_sha256')!=row['sha256']: raise ValueError('Звіт не відповідає файлу.')
        if require_pass:
            with Image.open(path) as im:
                if im.width*im.height>16000000: raise ValueError('Спрайт завеликий.')
                tech=inspect_sprite(im)
                if (report.get("generation") or {}).get("composition_draft"):
                    from studio_sprite_qc import apply_draft_detail_gate
                    apply_draft_detail_gate(im,tech)
                    from studio_sprite_qc import apply_floor_residue_gate
                    apply_floor_residue_gate(im,tech,pose=(report.get("generation") or {}).get("requested_pose"))
                generation=report.get("generation") or {}
                if generation.get("character_profile"):
                    from studio_sprite_qc import apply_profile_floor_gate
                    apply_profile_floor_gate(im,tech,profile_id=generation["character_profile"],pose=generation.get("requested_pose"))
                if looks_like_filled_panel(im.convert('RGBA').getchannel('A')): raise ValueError('Спрайт схожий на прямокутну сцену.')
            if report.get('passed') is not True or not tech['passed']:
                raise ValueError('Технічна перевірка не пройдена; затвердження заборонене.')
        return path,report
    def record(self,path,prompt,*,references=(),conditioning=None,parent=None):
        path=Path(path).resolve()
        if path.parent!=self.output: raise ValueError('Кандидат поза вихідною папкою.')
        audit=path.with_suffix('.json')
        report=json.loads(audit.read_text(encoding='utf-8'))
        sha=digest(path)
        if report.get('candidate_sha256')!=sha: raise ValueError('Невідповідність контрольної суми спрайта.')
        data=self.load()
        existing=next((c for c in data['candidates'] if c['file']==path.name),None)
        if existing:
            self._verified(existing)
            return existing
        cid=path.stem
        if not cid or any(c not in '0123456789abcdef' for c in cid) or len(cid)!=32:
            raise ValueError('Некоректний ID кандидата.')
        row={'id':cid,'file':path.name,'sha256':sha,'report_sha256':digest(audit),
             'prompt':str(prompt),'references':[str(Path(p).resolve()) for p in references],
             'conditioning':conditioning or {},'parent':parent,'created':stamp(),
             'status':'review' if report.get('passed') is True else 'technical_rejected',
             'issues':report.get('issues',[])}
        self._verified(row,require_pass=row['status']=='review')
        data['candidates'].append(row); self.save(data); return row
    def pick(self,data,selector=''):
        rows=data['candidates']
        if not rows: raise ValueError('Ще немає збережених кандидатів.')
        if not selector: return rows[-1]
        key=selector.strip().lower()
        matches=[r for r in rows if r['id'].startswith(key)]
        if len(matches)!=1 or len(key)<6: raise ValueError('Укажіть однозначний ID спрайта (мінімум 6 символів).')
        return matches[0]
    def get(self,selector=''):
        row=self.pick(self.load(),selector)
        path,report=self._verified(row)
        return row,path,report
    def list_text(self):
        rows=self.load()['candidates']
        if not rows:return 'Кандидатів ще немає. Напишіть «Згенеруй персонажа ...».'
        labels={'review':'очікує перегляду','approved':'затверджено','rejected':'відхилено','technical_rejected':'технічний брак'}
        return '\n'.join(f"{r['id'][:12]} — {labels.get(r['status'],r['status'])}: {r['prompt'][:100]}" for r in reversed(rows[-30:]))
    def review(self,selector,approve,note=''):
        data=self.load(); row=self.pick(data,selector)
        self._verified(row,require_pass=approve)
        if row['status'] not in ('review','approved','rejected','technical_rejected'):
            raise ValueError('Невідомий стан кандидата.')
        if approve and row['status']!='review': raise ValueError('Затвердити можна лише кандидата, який очікує перегляду.')
        row['status']='approved' if approve else 'rejected'
        row['review']={'at':stamp(),'note':str(note)[:2000],'human':True,'training_approval':False}
        self.save(data); return row
    def store_vision(self,selector,result,expected_sha):
        data=self.load();row=self.pick(data,selector)
        self._verified(row)
        if row['sha256']!=expected_sha: raise ValueError('Спрайт змінено під час аналізу.')
        if not isinstance(result,dict): raise ValueError('Невірний формат оцінки.')
        row['vision']={'at':stamp(),'advisory':True,'result':result}
        self.save(data); return row
    def install(self,selector,check,stop=lambda:False):
        data=self.load(); row=self.pick(data,selector)
        if data.get('pending_install'): raise ValueError('Незавершена інтеграція. Спочатку виконайте «Віднови спрайт».')
        if row['status']!='approved': raise ValueError('Спочатку явно затвердіть цей спрайт.')
        path,_=self._verified(row,require_pass=True); game=self.graphics.game
        if stop(): raise RuntimeError('Операцію зупинено.')
        before=digest(game)
        backup=game.parent/'.history'/('studio-'+uuid4().hex)/game.name
        backup.parent.mkdir(parents=True,exist_ok=False); shutil.copy2(game,backup)
        entry={'id':row['id'],'game_before':before,'backup':str(backup),'status':'pending','at':stamp()}
        data['pending_install']=entry; self.save(data)
        try:
            if digest(game)!=before: raise ValueError('Гра змінилася під час підготовки.')
            self.graphics.install(path)
            entry['game_after']=digest(game); self.save(data)
            if stop(): raise RuntimeError('Операцію зупинено.')
            check(game)
            if digest(game)!=entry['game_after']: raise ValueError('Гра змінилася під час тесту; автоматичне відновлення заборонене.')
            if stop(): raise RuntimeError('Операцію зупинено.')
        except Exception:
            current=digest(game)
            if current==entry.get('game_after'):
                atomic_copy(backup,game); data.pop('pending_install',None); self.save(data)
            elif current==before:
                data.pop('pending_install',None); self.save(data)
            # On uncertainty keep the backup and recovery record. Never undo unrelated edits.
            raise
        entry['status']='installed'; data['installations'].append(entry); data.pop('pending_install',None);self.save(data)
        return entry
    def restore(self):
        data=self.load(); pending=data.get('pending_install')
        entry=pending or next((x for x in reversed(data['installations']) if x['status']=='installed'),None)
        if not entry: raise ValueError('Немає інтеграції для відновлення.')
        game=self.graphics.game; backup=Path(entry['backup']).resolve()
        if not backup.is_relative_to((game.parent/'.history').resolve()) or not backup.is_file() or digest(backup)!=entry['game_before']:
            raise ValueError('Резервна копія відсутня або змінена.')
        current=digest(game)
        if current!=entry['game_before']:
            if current!=entry.get('game_after'):
                raise ValueError('Гру змінено після інтеграції. Не перезаписую чужі зміни; резервна копія: '+str(backup))
            atomic_copy(backup,game)
        entry['status']='restored';entry['restored_at']=stamp()
        if pending: data['installations'].append(entry); data.pop('pending_install',None)
        self.save(data);return entry
