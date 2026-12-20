import json, urllib.request, urllib.error, re
from memory_store import MemoryStore
from ollama_setup import ensure_server
MODEL='qwen2.5:1.5b'
BASE='http://127.0.0.1:11434'
def request(path, data=None, timeout=120):
    req=urllib.request.Request(BASE+path, data=None if data is None else json.dumps(data).encode(), headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=timeout) as r: return json.load(r)
def route(prompt):
    return bool(re.search(r'^(?:будь ласка[, ]+)?(?:намалюй|згенеруй|створи|намалювати|draw|generate|create)\b',prompt.strip(),re.I))
class ChatEngine:
    def __init__(self, store=None):
        self.store=store or MemoryStore()
        self.history=self.store.load()
    def clear(self):
        self.store.clear()
        self.history=[]
    def chat(self,prompt,status,on_token=None,stop=None):
        status('Підключення локального діалогу…')
        models=ensure_server(request,status)
        if not any(m.get('name')==MODEL for m in models.get('models',[])):
            status('Перше завантаження мовної моделі (приблизно 1 ГБ)…')
            result=request('/api/pull',{'model':MODEL,'stream':False},3600)
            if result.get('status')!='success': raise RuntimeError(str(result))
        messages=[{'role':'system','content':'Ти KLYVRA, локальний помічник. Відповідай українською. Не стверджуй, що створив зображення.'}]+self.history[-12:]+[{'role':'user','content':prompt}]
        status('Формую відповідь…')
        if on_token is None and stop is None:
            answer=request('/api/chat',{'model':MODEL,'messages':messages,'stream':False,'keep_alive':0},120)['message']['content']
        else:
            payload={'model':MODEL,'messages':messages,'stream':True,'keep_alive':0}
            req=urllib.request.Request(BASE+'/api/chat',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
            parts=[]
            done=False
            with urllib.request.urlopen(req,timeout=120) as response:
                for line in response:
                    if stop is not None and stop.is_set(): raise RuntimeError('Запит зупинено.')
                    event=json.loads(line)
                    if event.get('error'): raise RuntimeError(event['error'])
                    token=event.get('message',{}).get('content','')
                    if token:
                        parts.append(token)
                        if on_token: on_token(token)
                    if event.get('done'):
                        done=True
                        break
            if not done: raise RuntimeError('Потік відповіді перервано.')
            answer=''.join(parts)
        if not isinstance(answer,str) or not answer.strip(): raise RuntimeError('Модель повернула порожню відповідь.')
        self.history=(self.history+messages[-1:]+[{'role':'assistant','content':answer}])[-100:]
        try: self.store.save(self.history)
        except OSError: status('Відповідь отримано, але історію не вдалося зберегти.')
        return answer
