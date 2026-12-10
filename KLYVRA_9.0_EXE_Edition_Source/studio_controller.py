"""Persistent text commands for the local studio."""
import json
import re
from pathlib import Path
from uuid import uuid4

def route_command(text):
    text=text.strip()
    if text.casefold().rstrip('!.') in ('продовжуй','продовжити'): return 'resume',''
    if text.casefold().rstrip('!.') in ('затверджую','підтверджую'): return 'approve',''
    if text.casefold().rstrip('!.') in ('зупинись','стоп'): return 'stop',''
    for pattern, action in [(r"запам[’'ʼ]ятай\s+(.+)",'remember'),(r"(?:розроби|виправ|перевір|проаналізуй)\s+(.+)",'develop')]:
        if re.fullmatch(pattern,text,re.I|re.S): return action,text
    return 'chat',text

class ProjectMemory:
    def __init__(self,path=None):
        self.path=Path(path or Path.home()/'KLYVRA-data'/'project.json')
    def load(self):
        if not self.path.exists(): return []
        return json.loads(self.path.read_text(encoding='utf-8'))
    def add(self,kind,text):
        rows=self.load()
        rows.append({'kind':kind,'text':text})
        self.path.parent.mkdir(parents=True,exist_ok=True)
        tmp=self.path.with_name(uuid4().hex+'.tmp')
        try:
            tmp.write_text(json.dumps(rows,ensure_ascii=False),encoding='utf-8')
            tmp.replace(self.path)
        finally: tmp.unlink(missing_ok=True)

def approve_task(agent):
    pending=[t for t in agent.data['tasks'] if t['status']=='review']
    pending=[t for t in pending if not any(x.get('root_id')==t['id'] and x['status']!='approved' for x in agent.data['tasks'])]
    if len(pending)!=1: return 'Потрібен рівно один етап на узгодженні; поточна кількість: '+str(len(pending))
    task=pending[0]
    if any(t.get('root_id')==task['id'] and t['status']!='approved' for t in agent.data['tasks']):
        return 'Спочатку завершіть дочірні завдання.'
    task['status']='approved'
    agent.save()
    return 'Затверджено: '+task['goal']

def execute(dev,action,text,status,memory=None):
    memory=memory or ProjectMemory()
    if action=='remember':
        memory.add('requirement',text)
        return 'Збережено у пам’яті проєкту.'
    from autonomous import Autonomous,model_selector
    agent=Autonomous(dev,lambda ctx:{})
    if action=='approve':
        result=approve_task(agent)
    else:
        if action=='develop': agent.enqueue(text)
        choose=model_selector(status)
        agent.choose=lambda ctx:choose(dict(ctx,project_memory=memory.load()[-20:]))
        result=agent.run(status,max_steps=12,max_seconds=900)
    memory.add('result',str(result))
    return str(result)
