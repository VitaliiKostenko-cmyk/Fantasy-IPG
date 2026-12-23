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
        rows=json.loads(self.path.read_text(encoding='utf-8'))
        if not isinstance(rows,list) or any(not isinstance(r,dict) or not isinstance(r.get('kind'),str) or not isinstance(r.get('text'),str) for r in rows):
            raise ValueError('Пошкоджена пам’ять проєкту. Файл залишено без змін.')
        return rows
    def add(self,kind,text):
        rows=self.load()
        rows.append({'kind':kind,'text':text})
        self.path.parent.mkdir(parents=True,exist_ok=True)
        tmp=self.path.with_name(uuid4().hex+'.tmp')
        try:
            tmp.write_text(json.dumps(rows,ensure_ascii=False),encoding='utf-8')
            tmp.replace(self.path)
        finally: tmp.unlink(missing_ok=True)

def context_memory(rows):
    # Keep explicit requirements in context even after many operational results.
    requirements=[r for r in rows if r['kind']=='requirement']
    results=[r for r in rows if r['kind']!='requirement'][-10:]
    return [{'kind':r['kind'],'text':r['text'][:3000]} for r in requirements[-50:]+results]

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
    memory=memory or ProjectMemory(dev.root.parent/'project_memory.json' if dev.game_kind else None)
    if action=='remember':
        memory.add('requirement',text)
        return 'Збережено у пам’яті проєкту.'
    from autonomous import Autonomous,model_selector
    agent=Autonomous(dev,lambda ctx:{})
    if action=='approve':
        result=approve_task(agent)
    else:
        if action=='develop': agent.enqueue(text)
        if not any(t['status']=='pending' for t in agent.data['tasks']):
            return 'Немає завдань, які очікують виконання. Напишіть нове завдання або затвердьте готовий етап.'
        choose=model_selector(status)
        agent.choose=lambda ctx:choose(dict(ctx,project_memory=context_memory(memory.load())))
        result=agent.run(status,max_steps=12,max_seconds=900)
    memory.add('result',str(result))
    return str(result)
