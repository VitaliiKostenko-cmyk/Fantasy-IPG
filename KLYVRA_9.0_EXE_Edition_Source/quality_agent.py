"""Bounded candidate search; visual model scores are advisory only."""
import json, math, os, shutil, subprocess, time, gc
from PIL import ImageChops

def hardware():
    result={'cpu_count':os.cpu_count(),'ram_available_gib':None,'gpu':[]}
    try:
        import psutil
        result['ram_available_gib']=round(psutil.virtual_memory().available/2**30,2)
    except ImportError: pass
    if shutil.which('nvidia-smi'):
        try:
            out=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.free','--format=csv,noheader,nounits'],text=True,timeout=5)
            for line in out.splitlines():
                name,total,free=line.rsplit(',',2); result['gpu'].append({'name':name.strip(),'total_mib':int(total),'free_mib':int(free)})
        except (ValueError,OSError,subprocess.SubprocessError): pass
    return result

def profile(info):
    free=info['gpu'][0]['free_mib'] if info['gpu'] else 0
    return {'device':'cuda' if free>=4096 else 'cpu','steps':25 if free>=6144 else 20,'candidates':3 if free>=6144 else 2}

def score(review):
    v=review.get('score'); ok=review.get('acceptable') is True
    if type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=100: raise ValueError('Invalid visual score')
    return float(v) if ok else -1

def improve(tools,d,ask=None,edit=None,stop=lambda:False):
    from vision_agent import vision
    from layers import aligned,load
    from smart_layers import local_edit
    from PIL import Image
    ask=ask or vision
    src=tools.path(d['source']); im=aligned(src); mask=load(tools.path(d['mask'])).convert('L')
    prompt=d['prompt']; strength=float(d.get('strength',.3))
    if not isinstance(prompt,str) or not 0<len(prompt)<=1000 or not .1<=strength<=.6: raise ValueError('Invalid edit settings')
    n=d.get('count',profile(hardware())['candidates'])
    if type(n) is not int or not 1<=n<=3: raise ValueError('Invalid candidate count')
    if edit is None:
        from graphics_engine import GraphicsEngine
        from local_engine import LocalEngine
        engine=LocalEngine(); graphics=GraphicsEngine(tools.root)
        def edit(p,s): return load(graphics.edit(engine,src,p,strength=s))
    results=[]; feedback=''
    for i in range(n):
        if stop(): break
        candidate=local_edit(im,mask,lambda _:edit((prompt+' '+feedback)[:1000],strength))
        if candidate.tobytes()==im.tobytes(): continue
        path=tools.save(candidate)
        paths=[src,tools.path(path)]
        if d.get('reference'): paths.append(tools.path(d['reference']))
        review=ask(paths,'Compare original, candidate and optional reference. Preserve identity, costume colors and design outside requested change. Return JSON score 0..100, acceptable boolean, issues string. Task: '+prompt)
        rank=score(review); results.append({'candidate':path,'score':rank,'review':review}); feedback=str(review.get('issues',''))[:300]
        if rank>=90: break
    ranked=sorted(results,key=lambda x:x['score'],reverse=True)
    return json.dumps({'candidates':ranked,'best':ranked[0]['candidate'] if ranked and ranked[0]['score']>=75 else None,'requires_human_review':True},ensure_ascii=False)

def mechanics(page):
    """Smoke test actual Alpha 004 controls in an isolated browser context."""
    page.evaluate('localStorage.clear()'); page.reload(wait_until='load')
    def open_panel(id):
        page.locator('#'+id).click(); page.locator('#panel[open]').wait_for()
    def close(): page.locator('#panel > button').click()
    open_panel('wardrobe'); assert page.locator('#content .item').count()==6; close()
    open_panel('gift'); page.locator('#content .item button').first.click(); close()
    open_panel('inv'); assert page.locator('#content .item').count()==1; close()
    open_panel('trade'); page.locator('#content .item button').first.click(); close()
    assert int(page.locator('#gold').inner_text())>0
    open_panel('talk'); page.locator('#content button').first.click(); close()
    assert int(page.locator('#pv').inner_text())>0
    page.reload(wait_until='load'); assert int(page.locator('#gold').inner_text())>0
