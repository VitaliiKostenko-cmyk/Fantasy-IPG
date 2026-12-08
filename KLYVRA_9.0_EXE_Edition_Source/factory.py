"""Persistent roadmap and conservative release gate for the local game factory."""
import json, hashlib, shutil, zipfile, os, time, uuid, importlib.util
from pathlib import Path
from autonomous import Autonomous, browser_check
from developer_engine import GOAL

ROADMAP=[('audit','Перевірити наявні механіки та графічні ресурси',[]),('assets','Підготувати маски та незалежні шари затвердженого одягу',['audit']),('integration','Інтегрувати підтверджені шари без зміни механік',['assets']),('qa','Перевірити одяг та регресії у браузері',['integration'])]

def atomic(path,data):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8'); os.replace(tmp,path)

class Factory:
    def __init__(self,dev,choose,check=browser_check):
        self.dev=dev; self.choose=choose; self.check=check; self.home=dev.root.parent
        self.path=self.home/'factory_state.json'
        self.data=json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else {'tasks':[]}
        self.agent=Autonomous(dev,choose,check)
    def save(self): atomic(self.path,self.data)
    def inventory(self):
        files=[]
        for p in sorted(self.dev.root.rglob('*')):
            if p.is_file() and p.resolve().is_relative_to(self.dev.root) and not any(x.startswith('.') for x in p.relative_to(self.dev.root).parts):
                files.append({'path':str(p.relative_to(self.dev.root)),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
        return files
    def diagnose(self):
        from quality_agent import hardware
        return {'node':bool(shutil.which('node')),'ollama':bool(shutil.which('ollama')),'modules':{m:importlib.util.find_spec(m) is not None for m in ('playwright','torch','diffusers','cv2','rembg')},'hardware':hardware(),'game':any(n.endswith('.html') for n in self.dev.files())}
    def plan(self):
        if not self.data['tasks']:
            self.data['tasks']=[{'id':i,'goal':g,'depends':d,'status':'pending','agent_id':None} for i,g,d in ROADMAP]; self.save()
        atomic(self.home/'project_knowledge.json',{'scope':GOAL,'files':self.inventory(),'diagnostics':self.diagnose()})
        return self.data['tasks']
    def approve(self,task_id):
        t=next(t for t in self.data['tasks'] if t['id']==task_id)
        if t['status']!='review': raise ValueError('Task not ready for review')
        t['status']='approved'; self.save()
    def run(self,status=print):
        self.plan(); self.dev.stop.clear()
        for t in self.data['tasks']:
            if self.dev.stop.is_set(): break
            if t['status'] not in ('pending','running'): continue
            if not all(any(x['id']==d and x['status']=='approved' for x in self.data['tasks']) for d in t['depends']): continue
            if not t['agent_id']:
                self.agent.enqueue(t['goal']); t['agent_id']=self.agent.data['tasks'][-1]['id']; t['status']='running'; self.save()
            # Run only this task and its descendants, never unrelated queued work.
            self.agent.run(status,max_steps=30,max_seconds=1800,only_id=t['agent_id'])
            group=[x for x in self.agent.data['tasks'] if x['id']==t['agent_id'] or x.get('root_id')==t['agent_id']]
            states={x['status'] for x in group}
            t['status']='blocked' if 'blocked' in states else 'review' if states=={'review'} else 'running'; self.save()
        return self.report()
    def report(self):
        tasks=self.data['tasks']; report={'tasks':tasks,'approved':sum(t['status']=='approved' for t in tasks),'total':len(tasks),'release_ready':False,'diagnostics':self.diagnose()}
        previous=self.home/'factory_report.json'
        if previous.exists():
            old=json.loads(previous.read_text(encoding='utf-8'))
            if old.get('release_ready') and old.get('inventory')==self.inventory() and Path(old.get('build','')).is_file() and tasks and all(t['status']=='approved' for t in tasks):
                report.update(release_ready=True,build=old['build'],inventory=old['inventory'])
        atomic(previous,report); return json.dumps(report,ensure_ascii=False,indent=2)
    def build(self):
        if not self.data['tasks'] or any(t['status']!='approved' for t in self.data['tasks']): raise ValueError('Roadmap requires approval before release')
        games=[self.dev.path(n) for n in self.dev.files() if n.endswith('.html')]
        if not games: raise ValueError('No game')
        for p in games: self.dev.validate(p,p.read_text(encoding='utf-8')); self.check(p)
        out=self.home/'builds'; out.mkdir(exist_ok=True); dest=out/('Fantasy_IPG_2_'+uuid.uuid4().hex[:8]+'.zip')
        with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
            for p in self.dev.root.rglob('*'):
                if p.is_file() and p.resolve().is_relative_to(self.dev.root) and not any(x.startswith('.') or x in ('agent_assets','candidates') for x in p.relative_to(self.dev.root).parts) and p.suffix.lower() in ('.html','.js','.css','.png','.webp','.jpg','.json','.mp3','.ogg','.svg'): z.write(p,p.relative_to(self.dev.root))
        with zipfile.ZipFile(dest) as z:
            if z.testzip(): raise ValueError('Corrupt build')
        report=json.loads(self.report()); report.update(release_ready=True,build=str(dest),inventory=self.inventory()); atomic(self.home/'factory_report.json',report); return dest
