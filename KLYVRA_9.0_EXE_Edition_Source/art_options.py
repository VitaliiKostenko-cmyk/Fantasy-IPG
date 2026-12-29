"""Flexible raster formats: distinguish diffusion resolution from export canvas."""
from dataclasses import dataclass
from math import sqrt
import re
from pathlib import Path
from PIL import Image, ImageOps

FORMATS = {"png":("PNG","png"),"jpeg":("JPEG","jpg"),"webp":("WEBP","webp"),
           "tiff":("TIFF","tiff"),"bmp":("BMP","bmp")}
QUALITY = {"draft":(20,False),"balanced":(30,False),"detail":(38,True)}
STYLE = {"auto","anime","general"}

@dataclass(frozen=True)
class ArtOptions:
    size: tuple|None = None
    format: str = "png"
    quality: str = "detail"
    seed: int|None = None
    model: str = "auto"
    def __post_init__(self):
        if self.size is not None and (len(self.size)!=2 or any(type(n) is not int or n<1 for n in self.size)):
            raise ValueError("Розмір полотна має бути двома додатними цілими числами.")
        if self.format not in FORMATS or self.quality not in QUALITY or self.model not in STYLE:
            raise ValueError("Невідомий формат, режим якості або модель.")
        if self.seed is not None and (type(self.seed) is not int or not 0<=self.seed<2**63):
            raise ValueError("Seed має бути в межах 0…2⁶³−1.")

def parse_options(text):
    """Strict, order-free option header, never interpret prose as parameters."""
    words=re.sub(r'(\d+)\s*[xх×]\s*(\d+)',r'\1x\2',text.strip().lower()).split()
    kwargs={}; i=0
    formats={"jpg":"jpeg","jpeg":"jpeg","png":"png","webp":"webp","tif":"tiff","tiff":"tiff","bmp":"bmp"}
    quality={"чернетка":"draft","баланс":"balanced","деталізація":"detail","draft":"draft","balanced":"balanced","detail":"detail"}
    while i<len(words):
        word=words[i]; i+=1
        if word in ("розмір","формат","якість","модель","режим"):continue
        m=re.fullmatch(r'(\d{1,9})x(\d{1,9})',word)
        if m: key,value="size",tuple(map(int,m.groups()))
        elif word in formats:key,value="format",formats[word]
        elif word in quality:key,value="quality",quality[word]
        elif word in STYLE:key,value="model",word
        elif word=="seed" and i<len(words) and re.fullmatch(r'\d{1,19}',words[i]):
            key,value="seed",int(words[i]);i+=1
        else:raise ValueError("Невідомий параметр: "+word+". Приклад: 1920x1080 WebP деталізація seed 42")
        if key in kwargs:raise ValueError("Параметр вказано двічі: "+key)
        kwargs[key]=value
    return ArtOptions(**kwargs)

def check_export_memory(size, available_gib=None):
    """Allow custom raster canvases subject to actual available RAM, not fixed presets."""
    if available_gib is None:
        try:
            from cpu_preflight import available_ram
            available_gib=available_ram()
        except (ImportError,OSError,ValueError):available_gib=1
    # Multiple RGBA/RGB buffers, resizer and codec headroom. Pillow has a
    # signed 32-bit per-axis API, independently of available memory.
    w,h=size
    if min(w,h)<1 or max(w,h)>=2**31 or w*h*24>max(0,available_gib)*2**30*.40:
        raise ValueError("Недостатньо доступної RAM для такого полотна. Зменште розмір або звільніть пам’ять.")

def native_canvas(target, family="sdxl", *, long_edge=1024, pixel_budget=850_000):
    """Choose closest practical ratio on the exact 64-pixel diffusion grid.
    Large outputs retain requested dimensions on export, without claiming
    that all exported pixels were generated natively.
    """
    w,h=target
    scale=min(1,long_edge/max(w,h),sqrt(pixel_budget/(w*h)))
    def grid(n):return max(64,min(1536,round(n/64)*64))
    nw,nh=grid(w*scale),grid(h*scale)
    while nw*nh>pixel_budget and max(nw,nh)>64:
        if nw>=nh:nw-=64
        else:nh-=64
    return nw,nh

def plan_canvas(engine, options, *, portrait=False, detail_pass=False):
    cfg=getattr(engine,"config",None)
    family=getattr(cfg,"family","sdxl")
    diag_fn=getattr(engine,"diagnostics",None)
    diag=diag_fn() if callable(diag_fn) else {}
    free=float(diag.get("free_gib") or 0)
    # Offload can handle restricted VRAM; do not inflate native canvases on
    # CPU-only systems. Native resolution can be smaller than target export.
    if family=="sdxl":
        edge,budget=(1536,1_450_000) if free>=12 else (1152,930_000) if free>=7 else (960,650_000)
        if not detail_pass:edge,budget=min(edge,1024),min(budget,750_000)
    else:
        edge,budget=(1024,650_000) if free>=6 else (768,400_000)
    if diag.get("device")=="cuda":
        capacity=float(diag.get("total_gib") or 0)
        if free<1.0 or (0<capacity<=4):
            edge,budget=min(edge,768),min(budget,400_000)
        elif free<2.5 or (0<capacity<=6):
            edge,budget=min(edge,896),min(budget,550_000)
    target=options.size or ((640,960) if portrait else (768,768))
    if options.quality=="draft":edge,budget=min(edge,768),min(budget,400_000)
    return native_canvas(target,family,long_edge=edge,pixel_budget=budget)

def canvas_image(image, size, *, alpha=False):
    """Fit without stretching or cutting off characters/equipment."""
    if alpha:
        im=image.convert("RGBA")
        factor=min(size[0]/im.width,size[1]/im.height)
        part=im.resize((max(1,round(im.width*factor)),max(1,round(im.height*factor))),Image.Resampling.LANCZOS)
        result=Image.new("RGBA",size)
        result.paste(part,((size[0]-part.width)//2,(size[1]-part.height)//2))
        return result
    # Center-crop the requested scene, never distort the image.
    rgb=image.convert("RGBA");bg=Image.new("RGBA",rgb.size,"white");bg.alpha_composite(rgb)
    return ImageOps.fit(bg.convert("RGB"),size,Image.Resampling.LANCZOS) if bg.size!=tuple(size) else bg.convert("RGB")

def reference_canvas(image, size, *, alpha=False):
    """Preserve the whole reference on the generation grid (no center crop)."""
    im=image.convert("RGBA")
    w,h=im.size
    scale=min(size[0]/w,size[1]/h)
    part=im.resize((max(1,round(w*scale)),max(1,round(h*scale))),Image.Resampling.LANCZOS)
    if alpha:
        result=Image.new("RGBA",size)
    else:
        from statistics import median
        # Match a neutral color sampled from the frame perimeter; never stretch
        # or cut off a face/boots merely because the requested aspect changed.
        rgb=im.convert("RGB")
        points=[rgb.getpixel((x,y)) for x,y in ((0,0),(w//2,0),(w-1,0),(0,h//2),
                (w-1,h//2),(0,h-1),(w//2,h-1),(w-1,h-1))]
        color=tuple(round(median(p[i] for p in points)) for i in range(3))
        result=Image.new("RGBA",size,(*color,255))
    offset=((size[0]-part.width)//2,(size[1]-part.height)//2)
    if alpha:result.paste(part,offset)
    else:result.alpha_composite(part,offset)
    return result if alpha else result.convert("RGB")

def save_export(image, folder, options, *, name="export", alpha=False):
    size=options.size or image.size
    check_export_memory(size)
    rendered=canvas_image(image,size,alpha=alpha)
    codec,ext=FORMATS[options.format]
    transparent=alpha and codec in ("PNG","WEBP","TIFF")
    if alpha and not transparent:
        bg=Image.new("RGBA",rendered.size,"white");bg.alpha_composite(rendered);rendered=bg.convert("RGB")
    args={"quality":95,"subsampling":0} if codec=="JPEG" else {"lossless":True,"method":4} if codec=="WEBP" else {"compression":"tiff_deflate"} if codec=="TIFF" else {}
    path=Path(folder)/(name+"."+ext);rendered.save(path,format=codec,**args)
    return path,{"format":codec,"size":list(size),"native_size":list(image.size),
                 "resampled":image.size!=tuple(size),"alpha_preserved":transparent,
                 "alpha_flattened":alpha and not transparent,"fit":"contain" if alpha else "center_crop"}

def refine_sprite_detail(engine, prompt, raw, first, status, stop, seed, *, view=None, pose=None):
    """Attempt a low-noise second pass, rejecting technical or silhouette drift.

    Passing this conservative guard is not an artistic approval.
    """
    from PIL import ImageChops
    from local_engine import GenerationCancelled
    try:
        polished=engine.render(prompt,status,reference=raw,size=raw.size,sprite=True,
            single_character=True,view=view,pose=pose,preserve_alpha=False,strength=.25,steps=30,seed=seed,
            guidance_scale=5.5,stop=stop)
        generation=dict(engine.last_run or {})
        if stop():raise GenerationCancelled("Генерацію зупинено.")
        candidate,method,qc,errors=engine.matte_candidate(polished)
        if candidate.size!=first.size or not qc["passed"]:
            return None,{"status":"rejected","reason":"technical_qc","issues":qc["issues"],"generation":generation}
        a,b=(im.convert("RGBA").getchannel("A").point(lambda x:255 if x>=128 else 0)
             for im in (first,candidate))
        union=ImageChops.lighter(a,b).histogram()[255]
        overlap=ImageChops.darker(a,b).histogram()[255]/max(1,union)
        if overlap<.90:
            return None,{"status":"rejected","reason":"silhouette_drift","alpha_iou":round(overlap,4),"generation":generation}
        return (polished,candidate,method,qc,errors),{"status":"complete","alpha_iou":round(overlap,4),"generation":generation}
    except GenerationCancelled:raise
    except (ValueError,RuntimeError,MemoryError,OSError) as exc:
        if stop():raise GenerationCancelled("Генерацію зупинено.") from exc
        engine.release()
        return None,{"status":"fallback","error":str(exc)}
