"""KLYVRA message-driven desktop studio; heavy work stays on one worker thread."""
import os, threading, queue, logging, time, json
from dataclasses import replace
from pathlib import Path
from contextlib import contextmanager
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from local_engine import LocalEngine, EngineConfig, QualityRejected
from chat_engine import ChatEngine, request
from studio_dialog import parse_art, ART_HELP, ART_ACTIONS, approved_reference, translate_prompt
from art_studio import render_art, approved_frame, export_animation, export_sprite
from art_options import ArtOptions, QUALITY, plan_canvas, check_export_memory
from studio_assets import SpriteLibrary, digest
from studio_refine import refine_candidate, retry_mask
from wardrobe_layers import export_wardrobe
from character_art import validate_direction
from character_profiles import PROFILE_ID, profile_record, profile_prompt, profile_sha256, ProfileReferences, roster_status, STYLE_LOCK, preferred_draft
from studio_lora import TrainingStudio
from studio_gpu import gpu_smoke
from studio_train import train_pilot, checked_weights, STYLE_TRIGGER
from studio_lora_compare import compare_lora
from memory_store import MemoryStore

ROOT=Path(__file__).resolve().parent
DATA=Path.home()/'KLYVRA-data'
LOG=Path.home()/'KLYVRA-logs'
LOG.mkdir(exist_ok=True)
logging.basicConfig(filename=str(LOG/'local.log'),level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',encoding='utf-8')

@contextmanager
def instance_lock(folder=DATA):
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'studio.lock').open('a+b') as f:
        f.seek(0,2)
        if not f.tell(): f.write(b'0');f.flush()
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield

class SimpleApp:
    def __init__(self, win):
        self.win=win; self.engine=None; self.trial_lora_base=None; self.trial_weight_sha=None
        self.chat=ChatEngine(MemoryStore(DATA/'art_dialog.json'),art_only=True)
        self.output=Path(os.getenv('KLYVRA_GRAPHICS_OUTPUT',str(Path.home()/'Documents'/'KLYVRA'/'LOCAL'))).resolve()
        self.library=SpriteLibrary(self.output,DATA/'sprite_review.json',None)
        self.refs=[];self.busy=False;self.q=queue.Queue();self.stop=threading.Event()
        self.previews=[];self.animation_timer=None;self.current=None;self.active_prompt=None;self.phase='Готово';self.started=0
        bg='#14201b'; panel='#24352c'; ink='#e9eee5'; muted='#a3b5a7'; accent='#b7d39c'
        win.title('KLYVRA • Art Studio 10.26 RC'); win.geometry('960x760'); win.minsize(480,480);win.configure(bg=bg)
        win.protocol('WM_DELETE_WINDOW',self.close)
        header=tk.Frame(win,bg=bg);header.pack(fill='x',padx=26,pady=(18,8))
        tk.Label(header,text='✦  K L Y V R A',bg=bg,fg=accent,font=('Segoe UI',16,'bold')).pack(side='left')
        tk.Label(header,text='ART STUDIO / 10.26 RC',bg=bg,fg=muted,font=('Segoe UI',10)).pack(side='right')
        footer=tk.Frame(win,bg=bg);footer.pack(side='bottom',fill='x',padx=26,pady=(8,18))
        self.status=tk.Label(footer,text='Готово • напишіть «Допомога»',bg=bg,fg=muted,font=('Segoe UI',10),wraplength=720)
        self.status.pack(fill='x',pady=(0,6))
        self.ref_label=tk.Label(footer,text='',bg=bg,fg=accent,anchor='w',wraplength=700);self.ref_label.pack(fill='x')
        bar=tk.Frame(footer,bg=panel,highlightbackground='#405746',highlightthickness=1);bar.pack(fill='x')
        self.entry=tk.Text(bar,height=3,wrap='word',bg=panel,fg=ink,insertbackground=accent,relief='flat',font=('Segoe UI',13),padx=10,pady=8,undo=True)
        self.entry.pack(fill='x',padx=10,pady=(4,0));self.entry.bind('<Return>',self.enter)
        actions=tk.Frame(bar,bg=panel);actions.pack(fill='x',padx=12,pady=(0,10))
        tk.Button(actions,text='＋ Файл',command=self.attach_file).pack(side='left')
        tk.Button(actions,text='Стоп',command=self.stop_request).pack(side='left',padx=6)
        tk.Button(actions,text='Надіслати  ↑',command=self.submit,bg=accent,fg=bg,relief='flat',padx=16,pady=7,font=('Segoe UI',11,'bold')).pack(side='right')
        tk.Label(footer,text='Enter — надіслати · Shift+Enter — новий рядок',bg=bg,fg=muted,font=('Segoe UI',9)).pack(pady=(6,0))
        stage=tk.Frame(win,bg=bg);stage.pack(fill='both',expand=True,padx=26,pady=6)
        scroll=tk.Scrollbar(stage);scroll.pack(side='right',fill='y')
        self.dialog=tk.Text(stage,bg=bg,fg=ink,font=('Segoe UI',12),wrap='word',relief='flat',padx=10,pady=10,state='disabled',yscrollcommand=scroll.set)
        self.dialog.pack(side='left',fill='both',expand=True);scroll.config(command=self.dialog.yview)
        self.dialog.tag_configure('user',foreground=accent,font=('Segoe UI',12,'bold'))
        if self.chat.history:
            for m in self.chat.history:
                self.append(('Ви: ' if m['role']=='user' else 'KLYVRA: ')+m['content']+'\n\n','user' if m['role']=='user' else None)
        else:self.append('KLYVRA: Створюємо зображення, 2D-моделі, екіпірування та анімації. Напишіть «Допомога» для команд.\n\n')
        try:
            data=self.library.load()
            if data['candidates']:
                r=data['candidates'][-1];self.append('Останній спрайт: '+r['id'][:12]+'. Напишіть «Покажи спрайт».\n')
        except Exception as exc:self.append('Помилка журналу спрайтів: '+str(exc)+'\n')
        self.entry.focus_set();win.after(80,self.poll)
    def get_engine(self, purpose=None, model_mode="auto"):
        if self.engine is None:
            config=EngineConfig.from_env()
            if 'KLYVRA_GRAPHICS_SCHEDULER' not in os.environ:
                config=replace(config,scheduler='dpmpp_2m_karras')
            self.engine=LocalEngine(config,output=self.output)
        if self.trial_weight_sha and digest(self.engine.config.lora)!=self.trial_weight_sha:
            raise ValueError('Кандидатні ваги LoRA змінено. Вимкніть LoRA або повторіть перевірку.')
        cfg=self.engine.config
        if purpose and model_mode!="auto" and (cfg.lora or cfg.family!="sdxl" or os.getenv('KLYVRA_GRAPHICS_MODEL')):
            # Configured third-party models and LoRA are authoritative; never silently rebind weights.
            if cfg.lora or cfg.family!="sdxl":raise ValueError("Спочатку вимкніть активну LoRA або оберіть SDXL для перемикання моделі.")
            raise ValueError("Зараз задано власний чекпойнт через KLYVRA_GRAPHICS_MODEL. Для перемикання приберіть це налаштування.")
        if purpose and not cfg.lora and cfg.family=="sdxl" and not os.getenv('KLYVRA_GRAPHICS_MODEL'):
            base=EngineConfig.from_env()
            anime=model_mode=="anime" or (model_mode=="auto" and purpose in ("sprite","equipment"))
            model="cagliostrolab/animagine-xl-3.1" if anime else base.model
            scheduler=os.getenv('KLYVRA_GRAPHICS_SCHEDULER') or ('euler_ancestral' if anime else 'dpmpp_2m_karras')
            desired=replace(cfg,model=model,scheduler=scheduler)
            if desired!=cfg:
                self.engine.release();self.engine.config=desired
        return self.engine
    def release(self):
        if self.engine is not None:self.engine.release()
    def append(self,text,tag=None):
        self.dialog.configure(state='normal')
        self.dialog.insert('end',str(text),tag or ())
        self.dialog.configure(state='disabled');self.dialog.see('end')
    def preview(self,path):
        if self.animation_timer is not None:
            self.win.after_cancel(self.animation_timer);self.animation_timer=None
        with Image.open(path) as im:
            frames=[];durations=[]
            for i in range(min(getattr(im,'n_frames',1),12)):
                im.seek(i);frame=im.convert('RGBA');frame.thumbnail((640,480))
                frames.append(frame);durations.append(max(40,int(im.info.get('duration',125))))
        photo=ImageTk.PhotoImage(frames[0])
        self.previews.append(photo)
        self.dialog.configure(state='normal');self.dialog.image_create('end',image=photo)
        self.dialog.configure(state='disabled');self.append('\n')
        if len(frames)>1:
            def tick(i):
                photo.paste(frames[i])
                self.animation_timer=self.win.after(durations[i],tick,(i+1)%len(frames))
            self.animation_timer=self.win.after(durations[0],tick,1)
    def enter(self,event):
        if event.state&1:return None
        self.submit();return 'break'
    def attach_file(self):
        if self.busy:return
        paths=filedialog.askopenfilenames(filetypes=[('Зображення','*.png *.jpg *.jpeg *.webp *.tif *.tiff *.bmp')])
        if len(paths)>12:
            self.status.configure(text='Прикріпіть до 12 зображень. Для одного спрайта — максимум два.');return
        self.refs=list(paths)
        self.ref_label.configure(text='Файли: '+', '.join(Path(p).name for p in self.refs) if self.refs else '')
    def stop_request(self):
        self.stop.set();self.status.configure(text='Зупиняю на найближчому безпечному кроці…')
    def close(self):
        if self.busy:
            self.stop_request()
            messagebox.showinfo('KLYVRA','Дочекайтеся завершення поточної операції перед закриттям.')
            return
        if self.animation_timer is not None:self.win.after_cancel(self.animation_timer)
        if self.engine is not None:self.release()
        self.win.destroy()
    def submit(self):
        prompt=self.entry.get('1.0','end').strip()
        if not prompt:return
        try:action,args=parse_art(prompt,bool(self.refs))
        except ValueError as exc:
            self.status.configure(text=str(exc));return
        if action=='stop':
            self.entry.delete('1.0','end');self.stop_request();return
        if self.busy:
            self.status.configure(text='Поточна операція ще виконується. Напишіть «Стоп», щоб зупинити.');return
        self.entry.delete('1.0','end');self.append('\nВи: '+prompt+'\n','user');self.append('KLYVRA: ')
        self.active_prompt=prompt;self.busy=True;self.started=time.monotonic();self.phase='Виконую';self.stop.clear()
        refs=list(self.refs)
        def worker():
            status=lambda s:self.q.put(('status',str(s)))
            try:
                if action=='chat':
                    self.release()
                    self.chat.chat(prompt,status,lambda s:self.q.put(('token',s)),self.stop)
                    self.q.put(('done',('',None,True)))
                else:
                    result,image=self.perform(action,args,refs,status)
                    self.q.put(('done',(result,image,False)))
            except Exception as exc:
                logging.exception('Studio operation')
                self.q.put(('error',str(exc)))
        threading.Thread(target=worker,daemon=True).start()
    def generate(self,prompt,refs,status,*,style=False,parent=None,identity=None,reference=None,control=None,view=None,pose=None,guided=False,draft=False,profile_id=None,expected_reference_sha=None,profile_quality="balanced",art_spec=None):
        if not prompt:raise ValueError('Опишіть потрібного персонажа або зміни.')
        validate_direction(view,pose)
        if len(refs)>2:raise ValueError('Максимум два файли.')
        if reference is None and refs:reference=Path(refs[0])
        if control is None and len(refs)==2:control=Path(refs[1])
        if identity is None:identity=reference or (approved_reference(ROOT) if style else None)
        if profile_id is not None:
            if prompt!=profile_prompt(profile_id,view,pose) or refs or reference is not None or control is not None:
                raise ValueError("Профіль фіксує одяг та ідентичність; змініть лише ракурс чи позу.")
            if identity is not None and digest(identity)!=expected_reference_sha:
                raise ValueError("Референс профілю змінився.")
            english=prompt
        else:
            english=translate_prompt(prompt,status,self.stop.is_set)
        engine=self.get_engine("sprite",art_spec.model if art_spec else "auto")
        if art_spec and art_spec.size:check_export_memory(art_spec.size)
        if self.trial_lora_base and profile_id is not None:
            raise ValueError("Вимкніть експериментальну LoRA перед генерацією затвердженого профілю.")
        if self.trial_lora_base:english=STYLE_TRIGGER+', '+english
        options={'reference':str(reference) if reference else None,'control':str(control) if control else None,'identity':str(identity) if identity else None,'style':style,'view':view,'pose':pose,'guided':guided,'draft':draft}
        extra={}
        if profile_id is None:
            quality=art_spec.quality if art_spec else "detail"
            extra["art_steps"]=QUALITY[quality][0]
            if art_spec:
                if art_spec.size:extra["art_size"]=plan_canvas(engine,art_spec,portrait=True,detail_pass=quality=="detail")
                if art_spec.seed is not None:extra["seed"]=art_spec.seed
        if art_spec:
            from dataclasses import asdict
            options["art_spec"]=asdict(art_spec)
        if profile_id is not None:
            options.update(character_profile=profile_id,profile_sha256=profile_sha256(profile_id),identity_sha256=expected_reference_sha,style_lock=STYLE_LOCK,profile_quality=profile_quality)
            extra["profile_id"]=profile_id;extra["profile_quality"]=profile_quality
        try:
            result=engine.generate_checked(english,status,reference=reference,identity=identity,control=control,stop=self.stop.is_set,view=view,pose=pose,guided=guided,draft=draft,**extra)
        except QualityRejected as exc:
            if profile_id is not None and identity is not None and digest(identity)!=expected_reference_sha:
                raise ValueError("Референс профілю змінився під час генерації; кандидат не зареєстровано.")
            if exc.path:
                row=self.library.record(exc.path,prompt,references=refs,conditioning=options,parent=parent)
                return 'Технічний брак '+row['id'][:12]+': '+', '.join(row['issues'])+'. Не можна затвердити. Напишіть «Доопрацюй спрайт '+row['id'][:12]+': ...».',Path(exc.path)
            raise
        if profile_id is not None and identity is not None and digest(identity)!=expected_reference_sha:
            raise ValueError("Референс профілю змінився під час генерації; кандидат не зареєстровано.")
        row=self.library.record(result,prompt,references=refs,conditioning=options,parent=parent)
        self.q.put(('refs_used',None))
        msg=f"Кандидат {row['id'][:12]} • технічна перевірка пройдена.\nЗбережено: {result}\nПеревірте стиль, обличчя, анатомію та одяг. Напишіть «Перевір спрайт {row['id'][:12]}» або «Затверджую спрайт {row['id'][:12]}»."
        if profile_id is not None:
            report=self.library.get(row["id"])[2]
            palette=report.get("profile_review",{}).get("palette_advice") or {}
            if palette.get("possible_color_drift"):
                msg+='\nМожлива невідповідність палітри референсу; перевірте кольори вручну.'
            advice=report.get("profile_review",{}).get("guide_advice") or {}
            if "possible_silhouette_drift" in advice.get("findings",[]):
                msg+='\nПомітна різниця силуету з композиційним шаблоном. Перевірте пропорції та позу вручну.'
            if any(v in advice.get("findings",[]) for v in ("possible_material_palette_drift","possible_lavender_complexion_drift")):
                msg+='\nМожлива невідповідність кольорів матеріалів костюма. Перевірте одяг вручну.'
        # Automatic advisory vision only when already installed; no surprise 7B download.
        try:
            from vision_agent import MODEL
            models=request('/api/tags',timeout=3)
            if any(x.get('name')==MODEL for x in models.get('models',[])) and not self.stop.is_set():
                status('Візуальний аналіз кандидата локальним ШІ…')
                self.release();visual=self.analyze(row,result)
                msg+='\nОцінка ШІ (не затвердження): '+json.dumps(visual,ensure_ascii=False)[:1800]
        except Exception as exc:
            logging.info('Optional vision review unavailable: %s',exc)
        if art_spec:
            try:
                folder,export=export_sprite(self.library,row['id'],art_spec,self.output/'exports',self.stop.is_set)
                msg+='\nЕкспорт: '+str(folder/export['file'])+' ('+'×'.join(map(str,export['size']))+').'
                if export['resampled']:msg+=' Розмір експорту відрізняється від нативного спрайта.'
                if export['alpha_flattened']:msg+=' Альфа-канал збережено тільки в оригінальному PNG.'
                return msg,folder/export['file']
            except (ValueError,OSError,RuntimeError) as exc:
                msg+='\nОригінал збережено; експорт не виконано: '+str(exc)
        return msg,result
    def analyze(self,row,path):
        from vision_agent import vision
        from ollama_setup import ensure_server
        ensure_server(request,lambda s:self.q.put(('status',s)))
        images=[path]
        ref=row.get('conditioning',{}).get('identity')
        if ref and Path(ref).is_file():images.append(Path(ref))
        direction=row.get('conditioning',{})
        requested='Requested view: '+str(direction.get('view') or 'unspecified')+'; pose: '+str(direction.get('pose') or 'unspecified')+'. '
        if direction.get("character_profile"):
            p=profile_record(direction["character_profile"])
            requested+="Expected identity and wardrobe: "+", ".join(p["identity"]+p["wardrobe"])+". Flag deviations rather than inventing hidden details. "
        result=vision(images,requested+'Review this original clothed adult fantasy RPG sprite. Check head and both feet inside the frame; one subject, no inset portrait or background panels; limb count, joints, hands and fingers, stable footwear, face (not visible for rear view), hair, costume, outlines and cel shading. Compare to authorized reference if supplied. Report concrete visible defects, locations, approximate repair regions and uncertainty in Ukrainian. Mark obscured details not assessable, never infer hidden anatomy. Return JSON; advisory only, do not approve.')
        self.library.store_vision(row['id'],result,row['sha256'])
        return result
    def refine_local(self,selector,prompt,status,*,mask=None,region=None):
        english=translate_prompt(prompt,status,self.stop.is_set)
        if self.trial_lora_base:english=STYLE_TRIGGER+', '+english
        # For our own automatic model profiles, preserve the parent checkpoint
        # when editing after another illustration has changed the active model.
        _,_,parent_report=self.library.get(selector)
        parent_model=(parent_report.get("generation") or {}).get("model")
        engine=self.get_engine()
        if engine.config.family=="sdxl" and not engine.config.lora and not os.getenv("KLYVRA_GRAPHICS_MODEL"):
            if parent_model=="cagliostrolab/animagine-xl-3.1":
                engine=self.get_engine("sprite","anime")
            elif parent_model=="stabilityai/stable-diffusion-xl-base-1.0":
                engine=self.get_engine("sprite","general")
        row,path,report=refine_candidate(self.library,engine,selector,prompt,
            english=english,mask=mask,region=region,status=status,stop=self.stop.is_set)
        self.q.put(('refs_used',None))
        if not report['passed']:
            return 'Локальна правка відхилена: '+', '.join(report['issues'])+'. ID: '+row['id'][:12],path
        return ('Новий спрайт '+row['id'][:12]+'. Змінено пікселів: '+str(report['refinement']['changed_pixels'])+
                '. Поза маскою — 0 змін, альфа-канал збережено. Перевірте результат і затвердіть його повідомленням.'),path
    def training_studio(self):
        root=Path(os.getenv('KLYVRA_TRAINING_DIR',str(DATA/'LoRA')))
        studio=TrainingStudio(root,ROOT/'reference_assets');studio.seed_all()
        return studio
    def perform(self,action,args,refs,status):
        if action not in ART_ACTIONS or action=='art_only':
            return 'KLYVRA тепер працює лише з графікою. Ігрові проєкти залишені без змін. Напишіть «Допомога».',None
        if action=='help':return ART_HELP,None
        if action=='art_outputs':return 'Зображення, екіпірування, анімації та спрайти: '+str(self.output),None
        if action=='sprite_format':
            return self.generate(args[0],refs,status,art_spec=args[1])
        if action=='sprite_export':
            if refs:raise ValueError('Для експорту використайте ID спрайта без вкладень.')
            folder,info=export_sprite(self.library,args[0],args[1],self.output/'exports',self.stop.is_set)
            return 'Експорт: '+str(folder/info['file'])+' • '+ '×'.join(map(str,info['size'])),folder/info['file']
        if action in ('image','equipment'):
            if len(refs)>1:raise ValueError('Прикріпіть до одного власного референсу.')
            spec=args[1] if len(args)>1 else ArtOptions()
            if spec.size:check_export_memory(spec.size)
            prompt=translate_prompt(args[0],status,self.stop.is_set)
            if self.trial_lora_base:prompt=STYLE_TRIGGER+', '+prompt
            folder,info=render_art(self.get_engine(action,spec.model),prompt,refs[0] if refs else None,action,
                self.output/'art',status,self.stop.is_set,options=spec)
            self.q.put(('refs_used',None))
            if 'export' not in info:
                return 'Нативне зображення збережено: '+str(folder)+'; експорт не завершено: '+str(info.get('export_error')),folder/('equipment.png' if info.get('matte')=='candidate' else 'image.png')
            export=info['export']
            msg='Збережено: '+str(folder/export['file'])+' • '+ '×'.join(map(str,export['size']))
            if info.get('refinement',{}).get('status')=='fallback':msg+='\nДругий прохід не завершено; збережено перший.'
            if export['resampled']:msg+='\nЕкспорт масштабовано з нативного розміру '+ '×'.join(map(str,export['native_size']))+'.'
            if action=='equipment' and info.get('matte')!='candidate':msg+='\nМаска потребує ручної правки.'
            if export['alpha_flattened']:msg+='\nФормат не підтримує альфа-канал; прозорий PNG збережено окремо.'
            return msg+'\nХудожня перевірка ще потрібна.',folder/export['file']
        if action in ('animation','idle'):
            ids=args[1].replace(',',' ').split() if args[1] else []
            if ids and refs: raise ValueError('Використайте або ID спрайтів, або вкладені кадри.')
            hashes=None
            if ids:
                records=[approved_frame(self.library,i) for i in ids]
                profiles={r[2] for r in records if r[2]}
                if len(profiles)>1:raise ValueError('Не змішуйте різні профілі персонажів у одному циклі.')
                paths=[r[0] for r in records];hashes=[r[1] for r in records]
            else:paths=refs
            folder=export_animation(paths,int(args[0]),self.output/'animations',expected_hashes=hashes,
                idle=action=='idle',stop=self.stop.is_set)
            self.q.put(('refs_used',None))
            return 'Анімацію збережено: '+str(folder)+'\nanimation.png (APNG), spritesheet.png, animation.json.',folder/'animation.png'
        if action=='assets':return self.library.list_text(),None
        if action=='character_profiles':
            return roster_status(ProfileReferences(DATA/'CharacterProfiles')),None
        if action=='roster_progress':
            from profile_review import roster_progress_text
            return roster_progress_text(self.library),None
        if action=='profile_progress':
            from profile_review import progress_text
            return progress_text(self.library,args[0]),None
        if action=='profile_reference':
            if len(refs)!=1:raise ValueError("Прикріпіть один затверджений спрайт у костюмі.")
            rec=ProfileReferences(DATA/'CharacterProfiles').attach(args[0],refs[0])
            self.q.put(('refs_used',None))
            return "Локальний референс збережено. SHA-256: "+rec["sha256"]+". Це не дозвіл на LoRA.",None
        if action=='profile_sprite':
            if refs:raise ValueError("Спочатку збережіть референс профілю окремою командою.")
            profile_id,view,pose=args[:3]
            quality=args[3] if len(args)>3 else "balanced"
            prompt=profile_prompt(profile_id,view,pose)
            attached=ProfileReferences(DATA/'CharacterProfiles').get(profile_id)
            identity,sha=attached or (None,None)
            if not attached:status("Модель використовує текстовий профіль без зображення; схожість потребує ручної перевірки.")
            return self.generate(prompt,[],status,identity=identity,view=view,pose=pose,
                draft=preferred_draft(profile_id,view,identity is not None),profile_id=profile_id,expected_reference_sha=sha,profile_quality=quality)
        if action=='generate':return self.generate(args[0],refs,status,style=args[1])
        if action=='draft_sprite':
            view,pose,prompt=args
            if len(refs)>1:raise ValueError('Для ескізу потрібен максимум один власний референс.')
            return self.generate(prompt,[],status,view=view,pose=pose,draft=True,identity=Path(refs[0]) if refs else None)
        if action=='directed_sprite':
            view,pose,guided,prompt=args
            if len(refs)>1:raise ValueError('Для ракурсу потрібен максимум один власний референс.')
            return self.generate(prompt,[],status,view=view,pose=pose,guided=guided,
                                 identity=Path(refs[0]) if refs else None)
        if action=='wardrobe_export':
            if refs:raise ValueError('Для експорту не потрібні вкладення.')
            from uuid import uuid4
            folder=export_wardrobe(self.library,args[0],self.output/'wardrobe'/uuid4().hex)
            return 'Шар одягу збережено: '+str(folder)+' • База і композиція перевірені піксель у піксель.',folder/'preview.png'
        if action=='mask_refine':
            if len(refs)!=1:raise ValueError('Прикріпіть рівно одну маску (біле = редагувати).')
            return self.refine_local(args[0],args[1],status,mask=refs[0])
        if action=='region_refine':
            if refs:raise ValueError('Для координатної області не потрібні вкладення.')
            return self.refine_local(args[0],args[-1],status,region=tuple(map(int,args[1:5])))
        if action=='refine':
            row,path,_=self.library.get(args[0])
            if row.get("conditioning",{}).get("character_profile"):
                raise ValueError("Для затвердженого профілю використайте локальну маску/область або повторіть генерацію профілю.")
            return self.generate(args[1],[],status,parent=row['id'],reference=path,identity=path)
        if action=='retry':
            row,_,_=self.library.get('')
            options=row.get('conditioning',{})
            if options.get("character_profile"):
                profile_id=options["character_profile"]
                if profile_sha256(profile_id)!=options.get("profile_sha256"):
                    raise ValueError("Версія профілю змінилася. Створіть нового кандидата явно.")
                if options.get("identity") and (not Path(options["identity"]).is_file() or digest(options["identity"])!=options.get("identity_sha256")):
                    raise ValueError("Попередній референс профілю змінився або відсутній.")
                return self.generate(row["prompt"],[],status,parent=row["id"],identity=options.get("identity"),
                    view=options["view"],pose=options["pose"],draft=bool(options.get("draft")),profile_id=profile_id,
                    expected_reference_sha=options.get("identity_sha256"),profile_quality=options.get("profile_quality","balanced"))
            if options.get('mode')=='masked_refine':
                return self.refine_local(row['parent'],row['prompt'],status,mask=retry_mask(self.library,row))
            for name in ('reference','control','identity'):
                if options.get(name) and not Path(options[name]).is_file():raise ValueError('Попередній референс недоступний. Прикріпіть його повторно.')
            return self.generate(row['prompt'],row.get('references',[]),status,parent=row['id'],style=bool(options.get('style')),
                                 reference=options.get('reference'),control=options.get('control'),identity=options.get('identity'),
                                 view=options.get('view'),pose=options.get('pose'),guided=bool(options.get('guided')),draft=bool(options.get('draft')),
                                 art_spec=ArtOptions(**options["art_spec"]) if options.get("art_spec") else None)
        if action in ('show','vision'):
            row,path,report=self.library.get(args[0])
            if action=='vision':
                self.release();status('Візуальний аналіз; перше завантаження моделі може тривати.')
                result=self.analyze(row,path)
                return 'Орієнтовна оцінка локального ШІ (без автоматичного затвердження):\n'+json.dumps(result,ensure_ascii=False,indent=2),path
            return f"Спрайт {row['id'][:12]}, стан: {row['status']}, розмір: {report['size'][0]}×{report['size'][1]} px.\nПромпт: {row['prompt']}\nТехнічні зауваження: {', '.join(report.get('issues',[])) or 'немає'}",path
        if action in ('approve_sprite','reject_sprite'):
            row=self.library.review(args[0],action=='approve_sprite',args[1] if len(args)>1 else '')
            msg='Художньо затверджено. ID: '+row['id'][:12]+'. Можна використовувати для експорту та анімацій; дозвіл LoRA окремий.' if action=='approve_sprite' else 'Відхилено. Напишіть «Доопрацюй спрайт '+row['id'][:12]+': ...».'
            return msg,None
        if action=='diagnose':
            from runtime_check import diagnose
            result=diagnose(art_only=True)
            return json.dumps(result,ensure_ascii=False,indent=2),None
        if action=='lora_disable':
            if self.trial_lora_base is None:return 'Кандидатні ваги не підключено.',None
            self.release();self.engine.config=self.trial_lora_base;self.trial_lora_base=None;self.trial_weight_sha=None
            return 'Попередню конфігурацію графічного рушія відновлено.',None
        if action in ('lora','lora_batch','lora_stage','lora_stage_sprite','lora_stage_profile','lora_review','lora_prepare','lora_train','lora_trial','lora_compare'):
            studio=self.training_studio()
            if action=='lora_stage_profile':
                if refs:raise ValueError('Спочатку імпортуйте власний референс профілю окремою командою.')
                row=studio.stage_profile_reference(ProfileReferences(DATA/'CharacterProfiles'),args[0],args[1])
                state='права вже явно підтверджені' if row.get('approved_for_training') else 'очікує окремого затвердження прав та якості'
                return 'Референс профілю у LoRA: '+row['sample_id'][:12]+' • '+state,studio.root/row['file']
            if action=='lora_stage_sprite':
                if refs:raise ValueError('Для імпорту спрайта за ID не прикріплюйте інші файли.')
                row=studio.stage_reviewed_candidate(self.library,args[0],args[1],args[2])
                return 'Додано незалежний спрайт до черги LoRA: '+row['sample_id'][:12]+'. Затвердження прав та навчання окремою командою.',studio.root/row['file']
            if action=='lora_batch':
                if not 1<=len(refs)<=12:raise ValueError('Прикріпіть 1–12 споріднених оригінальних спрайтів.')
                lines=[]
                for path in refs:
                    if self.stop.is_set():
                        lines.append('Зупинено. Попередні записи збережені.');break
                    try:
                        row=studio.stage(path,args[0],args[1])
                        if row['source_family']!=args[0].strip():raise ValueError('Файл уже належить іншому сімейству.')
                        state='раніше дозволено' if row.get('approved_for_training') else 'очікує підтвердження прав та якості'
                        lines.append(Path(path).name+' — '+row['sample_id'][:12]+' — '+state)
                    except (ValueError,OSError) as exc:
                        lines.append(Path(path).name+' — не додано: '+str(exc))
                self.q.put(('refs_used',None))
                return '\n'.join(lines)+'\nНавчання не запущене.',None
            if action=='lora_stage':
                if len(refs)!=1:raise ValueError('Прикріпіть рівно одну оригінальну роботу.')
                row=studio.stage(refs[0],args[0],args[1])
                self.q.put(('refs_used',None))
                return 'Додано LoRA '+row['sample_id'][:12]+'. Перевірте права та якість; затвердження окремою командою.',studio.root/row['file']
            if action=='lora_review':
                row=studio.review(args[0],args[1].lower(),args[2])
                return 'Явне затвердження LoRA '+row['sample_id'][:12]+' та прав збережено.',None
            if action=='lora_compare':
                folder,report,sheet=compare_lora(self.get_engine("image","auto"),studio.root,args[0],self.output/'lora-comparisons',status,self.stop.is_set)
                if report['status']!='complete':
                    return 'A/B не завершено: '+str(report.get('error'))+'. Звіт: '+str(folder),None
                return ('Порівняння SDXL без LoRA та з LoRA. Спільні параметри: '+str(report['comparable'])+
                        '; обидва пройшли технічний QC: '+str(report['both_technical_pass'])+
                        '. Художню якість затверджуєте ви. Звіт: '+str(folder)),sheet
            if action=='lora_trial':
                weights,report=checked_weights(studio.root,args[0])
                engine=self.engine or self.get_engine()
                self.release()
                if self.trial_lora_base is None:self.trial_lora_base=engine.config
                engine.config=replace(self.trial_lora_base,family="sdxl",model=report["model"],model_variant="",scheduler="dpmpp_2m_karras",lora=str(weights),lora_scale=.8)
                self.trial_weight_sha=report['sha256']
                return 'Кандидатні ваги підключено для пробної генерації. Не художнє затвердження. Напишіть «Згенеруй ...», для повернення — «Вимкни LoRA».',None
            if action=='lora_train':
                self.release()
                folder,audit=studio.prepare()
                path,report=train_pilot(folder,studio.root,status,self.stop.is_set)
                if report['status']!='candidate':return 'Навчання не завершено: '+str(report.get('error'))+'. Звіт: '+str(path),None
                ident=path.name.removeprefix('training-')
                return 'Пілотні ваги збережено: '+str(path)+'. Перевірте художню якість. Напишіть «Тестуй LoRA '+ident[:12]+'».',None
            if action=='lora_prepare':
                folder,audit=studio.prepare()
                return 'Датасет підготовлено: '+str(folder)+'; '+json.dumps(audit['counts'])+'; полотно '+str(audit['canvas'])+'. Навчання ще не виконано.',None
            report=studio.status()
            rows=studio.load(); eligible={r['sample_id'] for r in report['reviews'] if r['eligible']}
            lines=[r['sample_id'][:12]+' — '+r['source_family']+' — '+('дозволено' if r['sample_id'] in eligible else 'очікує перевірки') for r in rows]
            coverage=report.get("roster_reference_coverage",[])
            missing=[r["label"] for r in coverage if not r["eligible"]]
            roster_line="\nПрофілі без дозволеного оригіналу: "+(", ".join(missing) if missing else "немає")
            weights=self.get_engine().config.lora
            return ('Робіт: '+str(report['sample_count'])+'; дозволено: '+str(report['eligible_sample_count'])+
                    '; незалежних сімейств: '+str(report['independent_source_family_count'])+
                    '\n'+ '\n'.join(lines)+'\nГотовність структури: '+str(report['ready_for_training'])+
                    '\nОбмеження: '+', '.join(report['blockers'])+roster_line+
                    '\n'+('Підключені ваги: '+weights if weights else 'Художні ваги не навчені й не підключені.')),None
        if action=='gpu_smoke':
            folder=Path(os.getenv('KLYVRA_DIAGNOSTICS_DIR',str(DATA/'diagnostics')))
            identity=approved_reference(ROOT) if args[0] else None
            control=ROOT/'reference_assets'/'approved_edges.png' if identity else None
            path,report=gpu_smoke(self.get_engine(),folder,status,self.stop.is_set,identity=identity,control=control)
            return ('GPU тест: '+('пройдено' if report['passed'] else 'не пройдено: '+str(report.get('error'))) +
                    '. Звіт: '+str(path)+'. Це технічний тест, не художнє затвердження.'),None
        return 'Напишіть «Допомога» для художніх команд.',None
    def poll(self):
        try:
            for _ in range(30):
                event,value=self.q.get_nowait()
                if event=='status':self.phase=value;logging.info('%s',value)
                elif event=='token':self.append(value)
                elif event=='refs_used':self.refs=[];self.ref_label.configure(text='')
                elif event in ('done','error'):
                    result,image,already=value if event=='done' else ('Помилка: '+value,None,False)
                    if not already:
                        self.append(result)
                        self.chat.record_turn(self.active_prompt,result,lambda s:logging.warning('%s',s))
                    self.append('\n\n')
                    if image:self.preview(image)
                    self.active_prompt=None;self.busy=False;self.status.configure(text='Готово' if event=='done' else 'Операція не завершилась')
        except queue.Empty:pass
        except Exception:
            logging.exception('UI event error');self.busy=False
            self.status.configure(text='Помилка відображення. Журнал: '+str(LOG/'local.log'))
        if self.busy:self.status.configure(text=f'{self.phase} ({int(time.monotonic()-self.started)} с)')
        self.win.after(80,self.poll)

if __name__=='__main__':
    win=tk.Tk()
    try:
        with instance_lock():SimpleApp(win);win.mainloop()
    except Exception as exc:
        logging.exception('Studio startup')
        messagebox.showerror('KLYVRA','Не вдалося запустити студію. Перевірте, чи немає другої запущеної копії.\n'+str(exc))
        win.destroy()
