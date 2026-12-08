import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
from PIL import Image, ImageTk
from layers import load, ITEMS
from smart_layers import normalize, segment, export_item, align_layer, local_edit
import threading
from pathlib import Path

def open_smart(app):
    if app.busy:return
    path=filedialog.askopenfilename(filetypes=[('Images','*.png *.webp *.jpg')])
    if not path:return
    im=normalize(load(path)); win=tk.Toplevel(app.win); win.title('KLYVRA — сегментація предмета'); scale=.4
    canvas=tk.Canvas(win,width=410,height=615); canvas.pack(); photo=ImageTk.PhotoImage(im.resize((410,615))); canvas.create_image(0,0,anchor='nw',image=photo); canvas.photo=photo
    state={'start':None,'rect':None,'mask':None}; item=tk.StringVar(value=ITEMS[0]); tk.OptionMenu(win,item,*ITEMS).pack()
    def start(e):state['start']=(e.x,e.y)
    def end(e):
        if not state['start']:return
        a,b=state['start']; x,y=sorted((a,e.x)); u,v=sorted((b,e.y)); state['rect']=(max(1,int(x/scale)),max(1,int(u/scale)),int((y-x)/scale),int((v-u)/scale)); canvas.delete('box'); canvas.create_rectangle(x,u,y,v,outline='yellow',width=2,tags='box'); state['mask']=None
    canvas.bind('<ButtonPress-1>',start); canvas.bind('<ButtonRelease-1>',end)
    def run():
        try:
            if not state['rect']:raise ValueError('Виділіть предмет прямокутником')
            state['mask']=segment(im,state['rect']); from layers import cut
            canvas.photo=ImageTk.PhotoImage(cut(im,state['mask']).resize((410,615))); canvas.create_image(0,0,anchor='nw',image=canvas.photo)
        except Exception as e:messagebox.showerror('Сегментація',str(e),parent=win)
    def save():
        if state['mask'] is None:return
        folder=filedialog.askdirectory(parent=win)
        if folder:
            try:export_item(im,state['mask'],folder,item.get()); messagebox.showinfo('Готово','Шар, маска та чернетка відновлення збережені. Перевірте їх перед імпортом.',parent=win)
            except Exception as e:messagebox.showerror('Експорт',str(e),parent=win)
    def edit():
        if state['mask'] is None or app.busy:return
        prompt=simpledialog.askstring('Локальна зміна','Опис зміни англійською',parent=win)
        if not prompt:return
        out=filedialog.asksaveasfilename(parent=win,defaultextension='.png')
        if not out:return
        mask=state['mask'].copy(); app.busy=True; import time; app.started=time.monotonic(); app.phase='Локальна зміна'; app.send.configure(state='disabled')
        def worker():
            try:
                ref=Path(out).with_name(Path(out).stem+'.reference.png'); im.save(ref)
                def editor(_):return load(app.graphics.edit(app.engine,ref,prompt,lambda s:app.q.put((None,s))))
                local_edit(im,mask,editor).save(out); app.q.put((True,Path(out)))
            except Exception as e:app.q.put((False,str(e)))
        threading.Thread(target=worker,daemon=True).start()
    tk.Button(win,text='Сегментувати виділене',command=run).pack(); tk.Button(win,text='Експорт шару та маски',command=save).pack(); tk.Button(win,text='Локальна зміна ШІ',command=edit).pack()

def open_align(app):
    if app.busy:return
    path=filedialog.askopenfilename(filetypes=[('PNG','*.png')]);
    if not path:return
    coords=simpledialog.askstring('Координати','x,y,ширина,висота на полотні 1024×1536')
    if not coords:return
    try:
        im=align_layer(load(path),*map(int,coords.split(','))); out=filedialog.asksaveasfilename(defaultextension='.png');
        if out:im.save(out)
    except Exception as e:messagebox.showerror('Узгодження',str(e))
