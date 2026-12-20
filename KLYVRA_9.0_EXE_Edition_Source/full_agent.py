from runtime_check import launch_chromium
"""Bounded graphics tools for the persistent agent."""
import json, re, base64, io, uuid
from pathlib import Path
from PIL import Image
from layers import aligned, cut, install_layers, ITEMS, load, remove_background
from smart_layers import segment, align_layer, normalize

class Tools:
    def __init__(self, root):
        self.root=Path(root).resolve()
        self.out=self.root/'agent_assets'; self.out.mkdir(exist_ok=True)
        self._engine=None
    def engine(self):
        if self._engine is None:
            from local_engine import LocalEngine
            self._engine=LocalEngine(output=self.out)
        return self._engine
    def release_engine(self):
        if self._engine is not None: self._engine.release()
    def path(self,name):
        p=(self.root/name).resolve()
        if not p.is_relative_to(self.root) or '.history' in p.relative_to(self.root).parts or p.suffix.lower()!='.png': raise ValueError('Invalid PNG path')
        return p
    def save(self,im):
        p=self.out/(uuid.uuid4().hex+'.png'); im.save(p); return str(p.relative_to(self.root))
    def run(self,d,game,stop=lambda:False):
        a=d['tool']
        if a in ('detect_clothing','vision_review','masked_edit'):
            from vision_agent import run
            return run(self,d)
        if a=='generate_asset':
            prompt=d['prompt']
            if not isinstance(prompt,str) or not 0<len(prompt)<=1000: raise ValueError('Invalid prompt')
            path=self.engine().generate_checked(prompt,stop=stop)
            return str(path.relative_to(self.root))
        if a=='extract':
            s=game.read_text(encoding='utf-8'); m=re.search(r'<svg id="nairis"[^>]*>\s*<image href="data:image/[^;]+;base64,([^\"]+)"',s)
            if not m: raise ValueError('Sprite missing')
            with Image.open(io.BytesIO(base64.b64decode(m[1]))) as im: return self.save(normalize(im))
        if a=='segment':
            im=aligned(self.path(d['source'])); mask=segment(im,d['box']); return json.dumps({'layer':self.save(cut(im,mask)),'mask':self.save(mask)})
        if a=='align': return self.save(align_layer(load(self.path(d['source'])),*d['box']))
        if a=='background':
            p=self.out/(uuid.uuid4().hex+'.png'); remove_background(self.path(d['source']),p); return str(p.relative_to(self.root))
        if a=='verify_layer':
            im=aligned(self.path(d['source'])); alpha=im.getchannel('A'); box=alpha.getbbox()
            if not box or alpha.getextrema()[0]==255: raise ValueError('Layer must be nonempty and transparent')
            return json.dumps({'bbox':box,'size':im.size,'alpha':alpha.getextrema()})
        if a=='integrate':
            approval=self.root.parent/'approved_base.txt'
            if not approval.is_file() or approval.read_text(encoding='utf-8').strip()!=d['base']: raise ValueError('User-approved separate base required: approved_base.txt')
            install_layers(game,self.path(d['base']),{k:self.path(v) for k,v in d['layers'].items()}); return 'Layers installed; review required'
        if a=='screenshot': return screenshot(game,self.out)
        raise ValueError('Unknown graphics tool')

def screenshot(game,out):
    from playwright.sync_api import sync_playwright
    pth=out/(uuid.uuid4().hex+'.png')
    with sync_playwright() as p:
        b=launch_chromium(p)
        try:
            page=b.new_page(viewport={'width':1280,'height':900}); page.route('**/*',lambda r:r.continue_() if r.request.url.startswith(('file:','data:')) else r.abort()); page.goto(game.as_uri(),timeout=15000); page.screenshot(path=str(pth))
        finally: b.close()
    with Image.open(pth) as im:
        rgb=im.convert('RGB'); return json.dumps({'screenshot':str(pth.relative_to(game.parent)),'size':rgb.size,'extrema':rgb.getextrema(),'nonuniform':any(a!=b for a,b in rgb.getextrema())})
