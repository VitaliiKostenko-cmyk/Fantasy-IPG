"""Prompted segmentation, aligned layers and masked editing. No game writes until explicit import."""
from pathlib import Path
from PIL import Image, ImageOps, ImageChops
from layers import SIZE, ITEMS, load, cut
import numpy as np

def normalize(im):
    return ImageOps.pad(im.convert('RGBA'), SIZE, color=(0,0,0,0))

def segment(im, box):
    """GrabCut with a user-provided bounding rectangle in canvas pixels."""
    import cv2
    x,y,w,h=map(int,box)
    if x<1 or y<1 or w<2 or h<2 or x+w>=im.width or y+h>=im.height: raise ValueError('Прямокутник має бути всередині полотна')
    rgb=np.array(im.convert('RGB')); labels=np.zeros(rgb.shape[:2],np.uint8)
    cv2.grabCut(rgb,labels,(x,y,w,h),np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),5,cv2.GC_INIT_WITH_RECT)
    mask=Image.fromarray(np.where((labels==1)|(labels==3),255,0).astype('uint8'))
    mask=ImageChops.multiply(mask,im.getchannel('A'))
    if not mask.getbbox(): raise ValueError('Предмет не знайдено; уточніть область')
    return mask

def align_layer(im, x, y, width, height):
    crop=im.getbbox()
    if not crop or width<1 or height<1 or x<0 or y<0 or x+width>SIZE[0] or y+height>SIZE[1]: raise ValueError('Некоректні координати шару')
    out=Image.new('RGBA',SIZE); out.paste(im.crop(crop).resize((width,height),Image.Resampling.LANCZOS),(x,y)); return out

def restore(im,mask):
    """Classical inpainting for small gaps; not anatomical reconstruction."""
    if im.size!=mask.size: raise ValueError('Розміри не збігаються')
    import cv2
    m=np.array(mask.convert('L')); rgb=np.array(im.convert('RGB')); result=cv2.inpaint(rgb,m,3,cv2.INPAINT_TELEA)
    out=Image.fromarray(result).convert('RGBA'); out.putalpha(im.getchannel('A')); return Image.composite(out,im,mask.convert('L'))

def local_edit(im,mask,editor):
    if im.size!=mask.size or not mask.getbbox(): raise ValueError('Некоректна маска')
    candidate=editor(im.copy()).convert('RGBA').resize(im.size,Image.Resampling.LANCZOS)
    candidate.putalpha(im.getchannel('A')); return Image.composite(candidate,im,mask.convert('L'))

def export_item(im,mask,folder,item):
    if item not in ITEMS: raise ValueError('Невідомий предмет')
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    cut(im,mask).save(folder/(item+'.png')); mask.save(folder/(item+'.mask.png')); restore(im,mask).save(folder/(item+'.restored-preview.png'))
    return folder/(item+'.png')
