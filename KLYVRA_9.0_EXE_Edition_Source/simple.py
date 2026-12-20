import os, threading, queue, re, logging, time
from pathlib import Path
logdir=Path.home()/"KLYVRA-logs"
logdir.mkdir(exist_ok=True)
logging.basicConfig(filename=str(logdir/"local.log"),level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s",encoding="utf-8")
import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox
from pathlib import Path
from PIL import Image, ImageTk
from local_engine import LocalEngine
from chat_engine import ChatEngine, route
from developer_engine import DeveloperEngine, GOAL
from graphics_engine import GraphicsEngine
from studio_controller import route_command, execute


def is_edit(prompt):
    return bool(re.match(r'\s*(зміни|заміни|додай|прибери|перероби|відредагуй|зроби його|зроби її|edit|change|remove|add)\b', prompt, re.I))

class SimpleApp:
    def __init__(self, win):
        self.win=win; self.engine=LocalEngine(); self.chat=ChatEngine(); self.dev=DeveloperEngine(Path(__file__).resolve().parent/"game"); self.graphics=GraphicsEngine(self.dev.root); self.refs=[]; self.current=None; self.busy=False; self.q=queue.Queue()
        bg='#14201b'; panel='#24352c'; ink='#e9eee5'; muted='#a3b5a7'; accent='#b7d39c'
        win.title('KLYVRA  •  Local Studio'); win.geometry('960x760'); win.minsize(480,480); win.configure(bg=bg)
        header=tk.Frame(win,bg=bg); header.pack(fill='x',padx=30,pady=(22,8))
        tk.Label(header,text='✦  K L Y V R A',bg=bg,fg=accent,font=('Segoe UI',16,'bold')).pack(side='left')
        tk.Label(header,text='LOCAL  /  10.0',bg=bg,fg=muted,font=('Segoe UI',9)).pack(side='right')
        tk.Frame(win,bg='#35473b',height=1).pack(fill='x',padx=30)
        footer=tk.Frame(win,bg=bg); footer.pack(side='bottom',fill='x',padx=30,pady=(8,20))
        self.status=tk.Label(footer,text='Готово до творчості',bg=bg,fg=muted,font=('Segoe UI',10),wraplength=400); self.status.pack(fill='x',pady=(0,8))
        bar=tk.Frame(footer,bg=panel,highlightbackground='#405746',highlightthickness=1); bar.pack(fill='x')
        self.entry=tk.Text(bar,height=3,wrap='word',bg=panel,fg=ink,insertbackground=accent,relief='flat',font=('Segoe UI',13),padx=8,pady=8,undo=True); self.entry.pack(fill='x',padx=12,pady=(6,0))
        self.entry.bind('<Return>',self.enter); self.entry.bind('<Control-Return>',self.enter)
        actions=tk.Frame(bar,bg=panel); actions.pack(fill='x',padx=12,pady=(0,10))
        self.chat_stop=threading.Event()
        self.chat_busy=False
        tk.Button(actions,text="Стоп",command=self.stop_request).pack(side="left")
        tk.Button(actions,text="＋ Файл",command=self.attach_file).pack(side="left")
        self.send=tk.Button(actions,text='Надіслати  ↑',command=self.submit,bg=accent,fg=bg,activebackground='#d0e5bb',activeforeground=bg,relief='flat',bd=0,padx=16,pady=8,cursor='hand2',font=('Segoe UI',11,'bold')); self.send.pack(side='right')
        tk.Label(footer,text='Enter — надіслати   ·   Shift+Enter — новий рядок   ·   Локальний ШІ',bg=bg,fg=muted,font=('Segoe UI',9)).pack(pady=(9,0))
        self.stage=tk.Frame(win,bg=bg); self.stage.pack(fill='both',expand=True,padx=30,pady=12)
        self.result=tk.Label(self.stage,text='✦\n\nЩо створимо сьогодні?',bg=bg,fg=ink,font=('Segoe UI',24),justify='center'); self.result.pack(fill='both',expand=True)
        self.dialog=tk.Text(self.stage,bg=bg,fg=ink,font=('Segoe UI',13),wrap='word',relief='flat',padx=12,pady=12,state='disabled')
        self.result.bind('<Double-Button-1>',self.open_result)
        self.stage.bind('<Configure>',self.resize_preview)
        self.entry.focus_set(); win.after(150,self.poll)
        if self.chat.history:
            self.result.pack_forget(); self.dialog.pack(fill='both',expand=True)
            self.dialog.configure(state='normal')
            for m in self.chat.history:
                self.dialog.insert('end',('Ви' if m['role']=='user' else 'KLYVRA')+'\n'+m['content']+'\n\n')
            self.dialog.configure(state='disabled'); self.dialog.see('end')
    def factory(self):
        if self.busy: return
        from production import Production, model_planner
        from autonomous import model_selector
        self.dev.stop.clear(); self.busy=True; self.started=time.monotonic(); self.phase='Game Factory'; self.send.configure(state='disabled')
        def worker():
            try:
                status=lambda s:self.q.put((None,s))
                f=Production(self.dev,lambda ctx:selector(ctx),model_planner)
                if not f.data['tasks'] or not all(t['status']=='approved' for t in f.data['tasks']):
                    selector=model_selector(status)
                f.plan()
                if all(t['status']=='approved' for t in f.data['tasks']): result=str(f.build())
                else:
                    result=f.run(status)
                self.q.put(('chat',('Доробити гру',result)))
            except Exception as e: self.q.put((False,str(e)))
        threading.Thread(target=worker,daemon=True).start()
    def factory_approve(self):
        if self.busy: return
        from production import Production, model_planner
        try:
            f=Production(self.dev,lambda c:{})
            t=next((t for t in f.data['tasks'] if t['status']=='review'),None)
            if t and messagebox.askyesno('Перевірка етапу', 'Ви перевірили результат вручну? '+t['goal']+'\n'+'\n'.join(t.get('criteria',[]))): f.approve(t['id'])
            elif not t: messagebox.showinfo('Game Factory','Немає етапів для підтвердження')
        except Exception as e: messagebox.showerror('Game Factory',str(e))
    def autonomous(self):
        if self.busy:return
        from autonomous import Autonomous, model_selector
        task=self.entry.get('1.0','end').strip()
        self.last_prompt=task
        self.dev.stop.clear(); self.busy=True; self.started=time.monotonic(); self.phase='Автономна розробка'; self.send.configure(state='disabled')
        def worker():
            try:
                status=lambda s:self.q.put((None,s))
                agent=Autonomous(self.dev,lambda ctx:selector(ctx))
                if task:agent.enqueue(task)
                selector=model_selector(status)
                self.q.put(('chat',(task or 'Продовження',agent.run(status))))
            except Exception as e:self.q.put((False,str(e)))
        threading.Thread(target=worker,daemon=True).start()
    def resize_preview(self,event=None):
        if not self.current:return
        with Image.open(self.current) as im:
            im.thumbnail((max(1,self.stage.winfo_width()-12),max(1,self.stage.winfo_height()-12)))
            self.photo=ImageTk.PhotoImage(im.copy())
        self.result.configure(image=self.photo,text='')
    def enter(self,event):
        if event.state & 1:return None
        self.submit(); return 'break'
    def attach_file(self):
        paths=filedialog.askopenfilenames(filetypes=[('Зображення','*.png *.jpg *.jpeg *.webp')]); self.refs=list(paths); self.status.configure(text=f'Референсів: {len(paths)}' if paths else '')
    def edit_sprite(self):
        if self.busy:return
        if not self.refs:self.attach_file()
        if not self.refs:return
        prompt=self.entry.get('1.0','end').strip()
        if not prompt:return messagebox.showinfo('KLYVRA','Опишіть потрібні зміни (англійською для SDXL).')
        strength=simpledialog.askfloat('Редагування','Сила зміни (0.1–0.85)',initialvalue=.35,minvalue=.1,maxvalue=.85)
        if strength is None:return
        ref=self.refs[0]; self.last_prompt=prompt; self.busy=True; self.started=time.monotonic(); self.phase='Редагування'; self.send.configure(state='disabled')
        def worker():
            try:self.q.put((True,self.graphics.edit(self.engine,ref,prompt,lambda s:self.q.put((None,s)),strength)))
            except Exception as e:self.q.put((False,str(e)))
        threading.Thread(target=worker,daemon=True).start()
    def install_sprite(self):
        if self.busy:return
        path=filedialog.askopenfilename(filetypes=[('PNG','*.png')])
        if not path:return
        if not messagebox.askyesno('Інтеграція','Замінити основний спрайт? Старі зони та іконки потребуватимуть ручного узгодження. Буде створено резервну копію.'):return
        try:
            backup=self.graphics.install(path)
            messagebox.showinfo('KLYVRA','Спрайт замінено. Резервна копія: '+str(backup))
        except Exception as e:messagebox.showerror('KLYVRA',str(e))
    def remove_bg(self):
        if self.busy:return
        from layers import remove_background
        path=filedialog.askopenfilename(filetypes=[('Зображення','*.png *.jpg *.webp')])
        if not path:return
        out=filedialog.asksaveasfilename(defaultextension='.png',filetypes=[('PNG','*.png')])
        if not out:return
        self.busy=True; self.started=time.monotonic(); self.phase='Видалення фону'; self.send.configure(state='disabled')
        def worker():
            try:self.q.put((True,remove_background(path,out)))
            except Exception as e:self.q.put((False,str(e)))
        threading.Thread(target=worker,daemon=True).start()
    def mask_editor(self):
        if self.busy:return
        from mask_editor import MaskEditor
        path=filedialog.askopenfilename(filetypes=[('Зображення','*.png *.jpg *.webp')])
        if path:
            try:MaskEditor(self.win,path)
            except Exception as e:messagebox.showerror('Маски',str(e))
    def install_layers(self):
        if self.busy:return
        from layers import install_layers, ITEMS
        base=filedialog.askopenfilename(title='Базовий спрайт у базовому одязі, без змінних аксесуарів',filetypes=[('PNG','*.png')])
        if not base:return
        folder=filedialog.askdirectory(title='Папка шарів: cape.png, boots.png, belt.png, gloves.png, earrings.png, hairband.png')
        if not folder:return
        paths={k:Path(folder)/(k+'.png') for k in ITEMS if (Path(folder)/(k+'.png')).is_file()}
        if not messagebox.askyesno('Шари','Інтегрувати '+str(len(paths))+' шарів? База має бути узгоджена з усіма шарами.'):return
        try:messagebox.showinfo('Шари','Резервна копія: '+str(install_layers(self.graphics.game,base,paths)))
        except Exception as e:messagebox.showerror('Шари',str(e))
    def open_result(self,event):
        if self.current and os.name=='nt':os.startfile(str(self.current))
    def develop(self):
        if self.busy:return
        task=self.entry.get('1.0','end').strip() or GOAL
        if not messagebox.askyesno('Розробник гри','Дозволити до трьох перевірених змін у локальній копії гри?'):return
        self.last_prompt=task; self.busy=True; self.started=time.monotonic(); self.phase='Розробка гри'; self.send.configure(state='disabled')
        def worker():
            try:self.q.put(('chat',(task,self.dev.run(task,lambda s:self.q.put((None,s))))))
            except Exception as e:self.q.put((False,str(e)))
        threading.Thread(target=worker,daemon=True).start()
    def stop_request(self):
        self.chat_stop.set()
        self.dev.stop.set()
        self.status.configure(text='Запит на зупинку надіслано; графічна операція може завершитися пізніше.')
    def append(self,text):
        self.result.pack_forget()
        self.dialog.pack(fill='both',expand=True)
        self.dialog.configure(state='normal')
        self.dialog.insert('end',text)
        self.dialog.configure(state='disabled')
        self.dialog.see('end')
    def submit(self):
        prompt=self.entry.get('1.0','end').strip()
        if not prompt:return
        action, task = route_command(prompt)
        if action == 'stop':
            self.entry.delete('1.0','end')
            self.stop_request()
            return
        if action != 'chat':
            if self.busy or self.chat_busy:
                self.append('\nДочекайтеся завершення поточної операції.\n')
                return
            self.entry.delete('1.0','end')
            self.append('\nВи: '+prompt+'\nKLYVRA: Виконую завдання.\n')
            self.busy=True
            self.started=time.monotonic()
            self.phase='Розробка'
            self.dev.stop.clear()
            def studio_worker():
                try:
                    self.engine.release()
                    result=execute(self.dev,action,task,lambda s:self.q.put((None,s)))
                    self.q.put(('studio_done',result))
                except Exception as e:
                    self.q.put(('studio_done','Помилка: '+str(e)))
            threading.Thread(target=studio_worker,daemon=True).start()
            return
        if route(prompt) or (self.refs and is_edit(prompt)):
            if self.busy or self.chat_busy:
                self.append('\nГрафічна операція вже виконується.\n')
                return
            self.entry.delete('1.0','end')
            self.append('\nВи: '+prompt+'\nKLYVRA: Починаю графічну операцію.\n')
            self.busy=True
            self.started=time.monotonic()
            self.phase='Графіка'
            refs=list(self.refs)
            self.dev.stop.clear()
            def graphic():
                try:
                    status=lambda s:self.q.put((None,s))
                    if len(refs)>2: raise ValueError('Прикріпіть один референс і (за потреби) одну карту ControlNet.')
                    result=self.engine.generate_checked(prompt,status,reference=refs[0] if refs else None,
                        identity=refs[0] if refs else None,control=refs[1] if len(refs)==2 else None,
                        stop=self.dev.stop.is_set)
                    self.q.put(('graphic_done',result))
                except Exception as e:self.q.put(('graphic_error',str(e)))
            threading.Thread(target=graphic,daemon=True).start()
            return
        if self.chat_busy or self.busy:return
        self.entry.delete('1.0','end')
        self.append('\nВи: '+prompt+'\nKLYVRA: ')
        self.chat_busy=True
        self.chat_stop.clear()
        def worker():
            try:
                self.engine.release()
                self.chat.chat(prompt,lambda s:self.q.put(('chat_status',s)),lambda t:self.q.put(('token',t)),self.chat_stop)
                self.q.put(('chat_done',''))
            except Exception as e:self.q.put(('chat_done','\nПомилка: '+str(e)))
        threading.Thread(target=worker,daemon=True).start()
    def poll(self):
        try:
            ok,value=self.q.get_nowait()
            if ok == 'studio_done':
                self.busy=False
                self.append('\n'+str(value)+'\n')
                self.status.configure(text='Готово')
                self.win.after(30,self.poll)
                return
            if ok in ('token','chat_done','chat_status','graphic_done','graphic_error'):
                if ok=='token': self.append(value)
                elif ok=='chat_status': self.status.configure(text=value)
                elif ok=='chat_done':
                    self.chat_busy=False
                    self.append(value+'\n\n')
                else:
                    self.busy=False
                    if ok=='graphic_done':
                        self.current=value
                        self.refs=[]
                        with Image.open(value) as im:
                            im.thumbnail((640,480))
                            photo=ImageTk.PhotoImage(im.copy())
                        if not hasattr(self,'previews'):self.previews=[]
                        self.previews.append(photo)
                        self.append('\nКандидат: '+str(value)+'\nТехнічний звіт поруч (.json). Стиль і анатомію потрібно затвердити вручну.\n')
                        self.dialog.configure(state='normal')
                        self.dialog.image_create('end',image=photo)
                        self.dialog.configure(state='disabled')
                        self.append('\n')
                    else:self.append('\nПомилка графіки: '+value+'\n')
                self.win.after(30,self.poll)
                return
            if ok is None:
                self.phase=value; logging.info('%s',value); self.status.configure(text=value); self.win.after(150,self.poll); return
            self.busy=False; self.send.configure(state='normal')
            if ok == "chat":
                self.current=None; self.result.pack_forget(); self.dialog.pack(fill='both',expand=True)
                self.dialog.configure(state='normal'); self.dialog.insert('end','Ви\n'+value[0]+'\n\nKLYVRA\n'+value[1]+'\n\n'); self.dialog.configure(state='disabled'); self.dialog.see('end'); self.status.configure(text='Готово')
            elif ok:
                self.dialog.pack_forget(); self.result.pack(fill='both',expand=True)
                self.current=value; self.refs=[]
                self.resize_preview()
                self.result.configure(image=self.photo,text=''); self.status.configure(text='Збережено: '+value.name+' · подвійний клік — відкрити')
            else:
                self.entry.insert("1.0",self.last_prompt) if not self.entry.get("1.0","end").strip() else None
                self.status.configure(text='Не вдалося виконати запит'); messagebox.showerror('KLYVRA',value)

        except queue.Empty:
            if self.busy: self.status.configure(text=f'{self.phase} ({int(time.monotonic()-self.started)} с)')
        except Exception:
            logging.exception('UI error'); self.busy=False; self.send.configure(state='normal'); self.status.configure(text='Помилка відображення. Журнал: '+str(logdir/'local.log'))
        self.win.after(150,self.poll)

if __name__=='__main__':
    win=tk.Tk(); SimpleApp(win); win.mainloop()
