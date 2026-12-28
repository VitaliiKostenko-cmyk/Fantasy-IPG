"""Natural art requests. Dispatch only allowlisted art operations, never local model code."""
from dataclasses import dataclass, field, replace, asdict
import json
import re
from pathlib import Path
from art_options import ArtOptions
from studio_assets import atomic_json, digest

@dataclass(frozen=True)
class ArtRequest:
    intent: str
    kind: str = "image"
    prompt: str = ""
    settings: dict = field(default_factory=dict)
    fps: int = 8

    def options(self, previous=None):
        base=previous or ArtOptions()
        if previous is None and "size" not in self.settings:
            base=replace(base,size={"sprite":(640,960),"equipment":(768,768),"image":(768,768)}[self.kind])
        return replace(base,**self.settings)

def _match(pattern, text):
    return bool(re.search(pattern,text,re.I))

# Deliberately independent of the exact grammar in the legacy advanced API.
START=r"^(?:будь ласка[ ,]+|будь ласочка[ ,]+|please[ ,]+)?(?:можеш\s+(?:мені\s+)?|чи можеш\s+|can you\s+)?(?:намалюй|намалювати|згенеруй|згенерувати|створи|створити|зроби|зробити|підготуй|draw|generate|create|make)\b[\s,:-]*"
WANT=r"^(?:я\s+)?(?:хочу(?:\s+(?:побачити|отримати|щоб ти (?:намалював|згенерував|створив)))?|мені\s+(?:потріб\w*|треба)|потріб\w*|треба|i want|i need)\b[\s,:-]*"
EDIT=r"^(?:тепер\s+|а\s+тепер\s+|ще\s+)?(?:зміни|заміни|поміняй|перефарбуй|додай|прибери|забери|відредагуй|доопрацюй|перероби|виправ|покращ|збільш|зменш|збережи|change|edit|replace|remove|add|improve)\b"
VISUAL=r"\b(?:облич\w*|волосс\w*|плащ\w*|одяг\w*|костюм\w*|тіл\w*|поз\w*|ракурс\w*|оч[іей]\w*|колір|кольор\w*|фон\w*|тл\w*|зображенн\w*|спрайт\w*|ілюстрац\w*|освітленн\w*|контур\w*|анатом\w*|пропорц\w*|детал\w*|малюн\w*|картин\w*|рук\w*|ног\w*|вух\w*|portrait|art|image|sprite|hair|face|pose|cape|background|color|detail)\b"
SPRITE=r"\b(?:спрайт\w*|персонаж\w*|ельф\w*|стражниц\w*|стражник\w*|воїн\w*|чарівниц\w*|маг\w*|геро\w*|рицар\w*|лицар\w*|sprite|character|elf|knight|warrior)\b"
EXPLICIT_SPRITE=r"\b(?:спрайт\w*|2d[ -]?модел\w*|модел\w+\s+персонаж\w*|sprite)\b"
ITEM=r"\b(?:меч\w*|щит\w*|кинджал\w*|обладун\w*|екіпіруван\w*|амулет\w*|перстен\w*|шолом\w*|плащ\w*|посох\w*|предмет\w*|іконк\w*|weapon|shield|sword|item|equipment|armor|icon)\b"
SCENE=r"\b(?:фон(?:у|ом)?\s+(?:для|лісу|міста|таверни)|пейзаж\w*|локаці\w*|панорам\w*|інтер'єр\w*|інтер’єр\w*|краєвид\w*|(?:у|в)\s+лісі|на\s+вулиці|(?:у|в)\s+таверні|біля\s+замку|landscape|scenery|background\s+of)\b"
PORTRAIT=r"\b(?:портрет\w*|крупний план|portrait|close-up)\b"
ISOLATED=r"\b(?:без\s+(?:фону|тла)|прозор\w*\s+(?:фон\w*|тл\w*)|на\s+прозор\w*\s+(?:фон\w*|тл\w*)|transparent background|isolated)\b"
PROJECT=r"\b(?:проєкт\w*|проект\w*|інсталятор\w*|установник\w*|код\w*|репозитор\w*|руші\w*|помилк\w*|github|shopkeeper|adventure|lo(?:ra|ra-ваг)|датасет\w*|навчанн\w*|механік\w*|економік\w*|програм\w*|кнопк\w*|додаток|application|software|installer)\b"

def infer_kind(text, fallback="image"):
    if _match(EXPLICIT_SPRITE,text):return "sprite"
    if _match(PORTRAIT,text):return "image"
    if _match(SPRITE,text):
        return "image" if _match(SCENE,text) and not _match(ISOLATED,text) else "sprite"
    if _match(SCENE,text):return "image"
    if _match(ITEM,text) or _match(ISOLATED,text):return "equipment"
    return fallback

def extract_settings(text, kind="image"):
    """Only recognize familiar explicit visual options. Keep natural words as prompt."""
    settings={}
    dims=re.findall(r"(?<!\d)(\d{1,9})\s*[xх×]\s*(\d{1,9})(?!\d)",text,re.I)
    if len(set(dims))>1:raise ValueError("У запиті кілька розмірів. Який із них використати?")
    aspect=re.findall(r"(?<!\d)(\d{1,3})\s*:\s*(\d{1,3})(?!\d)",text)
    # Interpret ratios only if typical or explicitly called an aspect ratio.
    ratios=[(int(a),int(b)) for a,b in aspect if (int(a),int(b)) in ((16,9),(9,16),(1,1),(3,2),(2,3),(4,3),(3,4),(21,9)) or _match(r"пропорці|співвідношенн",text)]
    if len(set(ratios))>1:raise ValueError("Уточніть одне співвідношення сторін.")
    vertical=_match(r"\b(?:вертикальн\w*|portrait orientation|vertical)\b",text)
    horizontal=_match(r"\b(?:горизонтальн\w*|панорамн\w*|landscape orientation|horizontal|wide)\b",text)
    square=_match(r"\b(?:квадратн\w*|square)\b",text)
    if dims:settings["size"]=tuple(map(int,dims[0]))
    elif _match(r"\b4\s*[kк]\b",text):
        settings["size"]=(2160,3840) if vertical or kind=="sprite" and not horizontal else ((2160,2160) if square else (3840,2160))
    elif ratios:
        a,b=ratios[0]
        if not a or not b:raise ValueError("Співвідношення сторін має бути додатним.")
        scale=1024/max(a,b);settings["size"]=(max(1,round(a*scale)),max(1,round(b*scale)))
    elif vertical:settings["size"]=(640,960)
    elif horizontal:settings["size"]=(1024,576)
    elif square:settings["size"]=(768,768)
    formats=re.findall(r"\b(?:png|jpe?g|webp|tiff?|bmp)\b",text,re.I)
    fmt={"jpg":"jpeg","tif":"tiff"}
    unique={fmt.get(f.lower(),f.lower()) for f in formats}
    if len(unique)>1:raise ValueError("Оберіть один формат файлу.")
    if unique:settings["format"]=unique.pop()
    if _match(r"\b(?:чернетк\w*|швидк\w*|draft)\b",text):settings["quality"]="draft"
    elif _match(r"\b(?:баланс\w*|balanced)\b",text):settings["quality"]="balanced"
    elif _match(r"\b(?:деталіз\w*|максимальн\w+\s+якіст\w*|detail)\b",text):settings["quality"]="detail"
    if _match(r"\b(?:аніме|anime|мальован\w*|cel[- ]?shading)\b",text):settings["model"]="anime"
    elif _match(r"\b(?:фотореалістич\w*|реалістичн\w*|photorealistic|general)\b",text):settings["model"]="general"
    if _match(r"\bseed\s+-\d+",text):raise ValueError("Seed має бути невід’ємним.")
    seed=re.search(r"\bseed\s+(\d{1,19})\b",text,re.I)
    if seed:settings["seed"]=int(seed[1])
    # Validate even before allocating any model.
    ArtOptions(**settings)
    return settings

def route_message(text, has_reference=False, last_kind=None, reference_count=None):
    """Return legacy action or one natural request; plain visual descriptions also render."""
    from studio_dialog import parse_art
    t=text.strip(); low=t.casefold().rstrip("!?. ").strip()
    try:action,args=parse_art(t,has_reference)
    except ValueError:
        # An apparent legacy option header can contain natural prose. Let the
        # flexible extractor validate real sizes/formats instead.
        if not re.match(START,t,re.I):raise
        action,args="chat",(t,)
    # Explicit application commands retain their prior semantics, especially LoRA and approval.
    if action not in ("chat","generate","image","equipment","art_only","retry"):
        return action,args
    if (action in ("image","equipment") and len(args)>1) or (action=="generate" and args[1]):
        return action,args
    def natural(intent,kind="image",prompt="",settings=None,fps=8):
        return "natural_art",(ArtRequest(intent,kind,prompt,settings or {},fps),)
    if _match(r"\b(?:3d|3д)\s*[- ]?модел\w*|\b(?:3d model|mesh|obj|fbx)\b",t):return natural("unsupported_3d")
    if action=="retry" or re.fullmatch(r"(?:ще раз|зроби ще один варіант|ще варіант|інший варіант|спробуй ще раз|another version|try again)",low):
        return natural("repeat",last_kind or "image")
    if re.fullmatch(r"(?:покажи(?: мені)? (?:останнє зображення|останній результат|цю картинку)|show (?:it|last image))",low):
        return natural("show",last_kind or "image")
    if re.fullmatch(r"(?:затверджую|схвалюю) (?:цей|останній) спрайт",low):
        return natural("approve","sprite")
    # Questions and small talk should never consume diffusion resources.
    if re.match(r"^(?:як\b|які?\b|яка\b|яке\b|чому\b|що\b|де\b|скільки\b|чи\b(?!\s+можеш)|how\b|what\b|why\b|where\b)",low) or re.fullmatch(r"(?:привіт|вітаю|дякую|спасибі|добре|ок|гаразд|чудово|так|ні|hello|thanks|ok|hi)",low):
        return "chat",(t,)
    if re.fullmatch(r"(?:чи\s+)?можеш\s+(?:намалювати|згенерувати|створити)(?:\s+зображення)?",low):
        return "chat",(t,)
    if _match(PROJECT,t) and not (_match(r"\b(?:зображення|ілюстрація|намалюй|намалювати|draw|image|picture|спрайт)\b",t) and not _match(r"\b(?:навчи|донавчи|встанови|запусти|видали|розроби|перевір\s+код|github)\b",t)):
        return (action,args) if action=="art_only" else ("chat",(t,))
    if action=="art_only" and not (_match(EDIT,t) and (has_reference or last_kind) and _match(VISUAL,t)):
        return action,args
    if re.match(r"^(?:ось|дивись|це)\s+(?:мій|моя|моє|референс|зображення|картинка|файл)\b",low) and not _match(EDIT,t) and not _match(r"\b(?:намалюй|зроби|згенеруй|створи|зміни)\b",t):
        return natural("ask")
    # The only automatic animation is the existing honest still-image idle.
    if _match(r"\b(?:анімац\w*|оживи|анімувати|анімуй|animate|animation)\b",t) and (re.match(START,t,re.I) or re.match(WANT,t,re.I) or re.match(r"^(?:оживи|анімуй|animate)\b",t,re.I) or has_reference):
        fps=re.search(r"\b(\d+)\s*(?:fps|кадр\w*\s+(?:за|на)\s+секунд\w*)",t,re.I)
        rate=int(fps[1]) if fps else 8
        if _match(r"\b(?:ходьб\w*|біг\w*|біж\w*|бо\w*\s+анімац\w*|стриб\w*|танц\w*|говор\w*|walk|run|jump|dance)\b",t):
            return natural("animation" if (reference_count or 0)>=2 else "motion",fps=rate)
        return natural("animation" if (reference_count or 0)>=2 else "idle",fps=rate)
    kind=infer_kind(t)
    if has_reference and _match(r"\bмодел\w*\b",t) and not _match(PORTRAIT,t):kind="sprite"
    settings=extract_settings(t,kind)
    if (has_reference or last_kind) and _match(r"^(?:тепер\s+)?(?:прибери|видали|забери|remove)\s+(?:увесь\s+|весь\s+)?(?:фон|тло|background)\b|^(?:тепер\s+)?зроби\s+(?:фон|тло)\s+прозор\w*\b|^без (?:фону|тла)$",t):
        return natural("matte",last_kind or kind,t,settings)
    # Pure format/resize follow-up does not call the diffusion pipeline.
    option_only=_match(r"^(?:тепер\s+)?(?:експортуй|збережи|конвертуй|перетвори|зміни розмір|зроби (?:її |його |це )?(?:у |в )?(?:формат\w*\s+)?(?:png|jpe?g|webp|tiff?|bmp|\d+\s*[xх×]|4[kк])|export|save|resize|convert|у форматі|в форматі)",t)
    if option_only and settings and set(settings)<= {"size","format"} and (has_reference or last_kind):
        return natural("export",last_kind or kind,settings=settings)
    referential=_match(r"^(?:а\s+)?(?:тепер\s+)?(?:зроби|намалюй|створи|make)\s+(?:її|його|це|цю|цей|цього|того ж|ту ж|той самий|it|her|him|this)\b",t)
    relative=_match(r"^(?:тепер\s+)?(?:зроби|make)\s+(?:більш|менш|трохи|ще|кращ\w*|детальні\w*|яскрав\w*|темні\w*|світлі\w*|more|less|brighter|darker)\b",t)
    continuation=bool(last_kind or has_reference) and _match(r"^(?:а\s+)?(?:тепер|нехай|хочу щоб|трохи|більше|менше|ще)\b",t) and not _match(r"\b(?:намалюй|згенеруй|намалював|згенерував|нове зображення|нового персонажа)\b",t)
    edit=_match(EDIT,t) or referential or relative or continuation or _match(r"^(?:тепер\s+)?зроби\b.+\b(?:синім|синьою|червоним|червоною|зеленим|зеленою|темнішим|світлішим|коротшим|довшим|прозорим)\b",t)
    if edit and (has_reference or last_kind):
        # Attachments are the explicit target; otherwise preserve active asset type.
        return natural("edit",kind if has_reference else last_kind,t,settings)
    if edit and not (has_reference or last_kind):
        return natural("missing_target")
    prompt=re.sub(START,"",t,flags=re.I)
    prompt=re.sub(WANT,"",prompt,flags=re.I).strip(" :,.")
    prompt=re.sub(START,"",prompt,flags=re.I).strip(" :,.")
    prompt=re.sub(r"^мені\s+","",prompt,flags=re.I)
    # Remove only file/size parameters from the descriptive prompt.
    if settings.get("size"):
        prompt=re.sub(r"(?<!\d)\d{1,9}\s*[xх×]\s*\d{1,9}(?!\d)|\b4\s*[kк]\b","",prompt,flags=re.I)
    if "format" in settings:
        prompt=re.sub(r"(?:\b(?:у|в)\s+форматі\s+|\bформат\s+)?\b(?:png|jpe?g|webp|tiff?|bmp)\b","",prompt,flags=re.I)
    if "seed" in settings:prompt=re.sub(r"\bseed\s+\d{1,19}\b","",prompt,flags=re.I)
    prompt=prompt.strip(" ,.:;")
    if not prompt or re.fullmatch(r"(?:зображення|картинку|ілюстрацію|спрайт|модель|image|picture)",prompt,re.I):
        return natural("ask")
    # No model download or magic keywords needed: a bare description belongs to art.
    if t.endswith("?") and not re.match(START,t,re.I) and not re.match(WANT,t,re.I):
        return "chat",(t,)
    if not settings.get("size") and kind=="image" and _match(SCENE,prompt):settings["size"]=(1024,576)
    # Ambiguous conversational wording may be resolved by the already-installed
    # local language model. The explicit and common paths need no extra call.
    if last_kind and not re.match(START,t,re.I) and not re.match(WANT,t,re.I) and not _match(r"\b(?:нов\w*|інш\w*)\s+(?:зображенн\w*|персонаж\w*|фон\w*)",t):
        return natural("infer",kind,prompt,settings)
    return natural("new",kind,prompt,settings)

def infer_request(req, last_kind, has_reference, status=lambda _:None, request_fn=None):
    """Optional local semantic routing. Only three intents; original prompt stays intact."""
    fallback=replace(req,intent="new")
    try:
        if request_fn is None:
            from chat_engine import request as request_fn
        from chat_engine import MODEL
        models=request_fn("/api/tags",timeout=2)
        if not any(m.get("name")==MODEL for m in models.get("models",[])):return fallback
        status("Уточнюю художній задум локально…")
        system=("Classify the user's message for an image studio. Output JSON only with exactly "
                "intent (new, edit, ask) and kind (image, sprite, equipment). "
                "new = a new visual description; edit = change the current image; ask = unclear or conversation. "
                "A sprite is an isolated character, equipment is an isolated item; otherwise image. "
                "Never select edit if there is no current image or attachment. Do not produce commands, prompts, paths, or other fields.")
        payload={"model":MODEL,"stream":False,"format":"json","keep_alive":0,
                 "options":{"num_gpu":0,"temperature":0,"num_predict":80},
                 "messages":[{"role":"system","content":system},
                    {"role":"user","content":json.dumps({"message":req.prompt,"last_kind":last_kind,
                        "has_attachment":bool(has_reference)},ensure_ascii=False)}]}
        raw=request_fn("/api/chat",payload,20)["message"]["content"]
        result=json.loads(raw)
        if not isinstance(result,dict) or set(result)!={"intent","kind"} or result["intent"] not in ("new","edit","ask") or result["kind"] not in ("image","sprite","equipment"):
            return fallback
        if result["intent"]=="edit" and not (last_kind or has_reference):return fallback
        return replace(req,intent=result["intent"],kind=(last_kind if result["intent"]=="edit" and not has_reference else result["kind"]))
    except (OSError,RuntimeError,ValueError,TypeError,KeyError,AttributeError):return fallback

class ArtSession:
    """Persistent latest editable artifact, scoped to this output directory and hash."""
    def __init__(self, state, root):
        self.state=Path(state);self.root=Path(root).resolve()
    def load(self):
        if not self.state.exists():return None
        try:
            data=json.loads(self.state.read_text(encoding="utf-8"))
            if data.get("version")!=1 or data.get("kind") not in ("image","sprite","equipment") or not isinstance(data["prompt"],str):return None
            spec=dict(data["options"])
            if spec.get("size") is not None:spec["size"]=tuple(spec["size"])
            ArtOptions(**spec)
            path=(self.root/data["file"]).resolve()
            if not path.is_relative_to(self.root) or path.suffix.lower()!=".png":return None
            if data["kind"]=="sprite" and not re.fullmatch(r"[0-9a-f]{32}",str(data.get("sprite_id",""))):return None
            return dict(data,path=path,spec=ArtOptions(**spec))
        except (OSError,ValueError,TypeError,KeyError,AttributeError):return None
    def checked(self):
        row=self.load()
        if not row:raise ValueError("Ще немає вибраного зображення. Створіть або прикріпіть його.")
        if not row["path"].is_file() or digest(row["path"])!=row.get("sha256"):
            raise ValueError("Попередній файл видалено або змінено. Прикріпіть потрібне зображення.")
        return row
    def remember(self,kind,path,prompt,spec,*,sprite_id=None,model=None):
        path=Path(path).resolve()
        if not path.is_relative_to(self.root) or path.suffix.lower()!=".png":raise ValueError("Зображення поза папкою результатів.")
        if kind=="sprite" and not re.fullmatch(r"[0-9a-f]{32}",str(sprite_id or "")):raise ValueError("Спрайт не зареєстрований.")
        row={"version":1,"kind":kind,"file":str(path.relative_to(self.root)),"sha256":digest(path),
             "prompt":str(prompt),"options":asdict(spec),"sprite_id":sprite_id,"model":model}
        atomic_json(self.state,row)
        return row
