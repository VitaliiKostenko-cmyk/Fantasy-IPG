import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk, ImageDraw
from layers import load, cut
class MaskEditor:
    def __init__(self,parent,path):
        self.im=load(path); self.mask=Image.new('L',self.im.size); self.win=tk.Toplevel(parent); self.win.title('Редактор масок'); self.win.geometry('780x800'); self.undo=[]
        self.scale=min(680/self.im.width,650/self.im.height,1); self.size=tuple(max(1,round(x*self.scale)) for x in self.im.size)
        bar=tk.Frame(self.win); bar.pack(); self.mode=tk.IntVar(value=255); self.radius=tk.IntVar(value=20)
        for label,val in [('Виділити',255),('Стерти',0)]: tk.Radiobutton(bar,text=label,variable=self.mode,value=val).pack(side='left')
        tk.Scale(bar,from_=2,to=100,variable=self.radius,orient='horizontal').pack(side='left')
        tk.Button(bar,text='Скасувати',command=self.back).pack(side='left'); tk.Button(bar,text='PNG',command=self.save).pack(side='left'); tk.Button(bar,text='Маска',command=self.save_mask).pack(side='left')
        self.canvas=tk.Canvas(self.win,width=self.size[0],height=self.size[1]); self.canvas.pack(); self.canvas.bind('<Button-1>',self.start); self.canvas.bind('<B1-Motion>',self.paint); self.refresh()
    def refresh(self):
        im=self.im.copy(); tint=Image.new('RGBA',im.size,(0,220,100,0)); tint.putalpha(self.mask.point(lambda p:p//3)); im.alpha_composite(tint); self.photo=ImageTk.PhotoImage(im.resize(self.size)); self.canvas.delete('all'); self.canvas.create_image(0,0,anchor='nw',image=self.photo)
    def start(self,e):
        self.undo=(self.undo+[self.mask.copy()])[-10:]; self.last=None; self.paint(e)
    def paint(self,e):
        x,y=e.x/self.scale,e.y/self.scale; r=self.radius.get()/self.scale; d=ImageDraw.Draw(self.mask); v=self.mode.get()
        if self.last: d.line([self.last,(x,y)],fill=v,width=max(1,int(2*r)))
        d.ellipse((x-r,y-r,x+r,y+r),fill=v); self.last=(x,y); self.refresh()
    def back(self):
        if self.undo:self.mask=self.undo.pop(); self.refresh()
    def save(self):
        p=filedialog.asksaveasfilename(parent=self.win,defaultextension='.png',filetypes=[('PNG','*.png')]);
        if p:cut(self.im,self.mask).save(p)
    def save_mask(self):
        p=filedialog.asksaveasfilename(parent=self.win,defaultextension='.png',filetypes=[('PNG','*.png')]);
        if p:self.mask.save(p)
