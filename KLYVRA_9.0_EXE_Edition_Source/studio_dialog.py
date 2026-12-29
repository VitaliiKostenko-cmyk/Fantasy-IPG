"""Deterministic Ukrainian dialog commands, with natural generation prompts."""
import re
from pathlib import Path
from character_art import VIEW_UA, POSE_UA

def parse(text,has_reference=False):
    original=text.strip()
    norm=original.rstrip('!.').strip()
    patterns=[
      (r'створи (?:гру|проєкт) (shopkeeper|adventure)\s*:\s*(.+)', 'project_create'),
      (r'список проєктів', 'projects'),
      (r'вибери проєкт\s+([a-f0-9]{12}|legacy)', 'project_select'),
      (r'перевір проєкт', 'project_check'),
      (r'онови shopkeeper', 'project_upgrade_shopkeeper'),
      (r'признач спрайт\s+([a-f0-9]{6,32})\s+npc\s+(guard|merchant|innkeeper)', 'project_bind_npc'),
      (r'(?:допомога|команди|що ти вмієш|help)', 'help'),
      (r'(?:список спрайтів|покажи кандидатів|кандидати)', 'assets'),
      (r'(?:діагностика|перевір систему|стан системи)', 'diagnose'),
      (r'(?:стан розробки|завдання|стан проєкту)', 'tasks'),
      (r'(?:віднови спрайт|скасуй інтеграцію|поверни попередній спрайт)', 'restore'),
      (r'(?:покажи|відкрий) спрайт(?:\s+([a-f0-9]{6,32}))?', 'show'),
      (r'(?:перевір|оціни) спрайт(?:\s+([a-f0-9]{6,32}))?', 'vision'),
      (r'(?:затверджую|затвердь|схвалюю) спрайт(?:\s+([a-f0-9]{6,32}))?', 'approve_sprite'),
      (r'(?:відхиляю|відхили) спрайт(?:\s+([a-f0-9]{6,32}))?(?:\s*:\s*(.+))?', 'reject_sprite'),
      (r'(?:встанови|інтегруй) спрайт\s+([a-f0-9]{6,32})', 'install'),
      (r'(?:виправ|доопрацюй) маскою(?:\s+([a-f0-9]{6,32}))?\s*:\s*(.+)', 'mask_refine'),
      (r'(?:виправ|доопрацюй) область\s+([a-f0-9]{6,32})\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*:\s*(.+)', 'region_refine'),
      (r'згенеруй\s+ракурс\s+([^\s:]+)\s+поза\s+([^\s:]+)(?:\s+(openpose|ескіз))?\s*:\s*(.+)', 'directed_sprite'),
      (r'(?:профілі персонажів|профілі)', 'character_profiles'),
      (r'стан профілів', 'roster_progress'),
      (r'стан профілю\s+([a-z0-9_-]+)', 'profile_progress'),
      (r'додай референс профілю\s+([a-z0-9_-]+)\s+до lora\s*:\s*(.+)', 'lora_stage_profile'),
      (r'збережи референс профілю\s+([a-z0-9_-]+)', 'profile_reference'),
      (r'згенеруй профіль\s+([a-z0-9_-]+)\s+ракурс\s+([^\s:]+)\s+поза\s+([^\s:]+)\s+режим\s+(баланс|деталізація)', 'profile_quality_sprite'),
      (r'згенеруй профіль\s+([a-z0-9_-]+)\s+ракурс\s+([^\s:]+)\s+поза\s+([^\s:]+)', 'profile_sprite'),
      (r'експортуй шар одягу\s+([a-f0-9]{6,32})', 'wardrobe_export'),
      (r'(?:доопрацюй|перероби) спрайт(?:\s+([a-f0-9]{6,32}))?\s*:\s*(.+)', 'refine'),
      (r'(?:повтори генерацію|згенеруй ще раз)', 'retry'),
      (r'(?:стан lora|готовність lora)', 'lora'),
      (r'додай спрайт\s+([a-f0-9]{6,32})\s+до lora\s+([^:]+):\s*(.+)', 'lora_stage_sprite'),
      (r'додай оригінал lora\s+([^:]+):\s*(.+)', 'lora_stage'),
      (r'затверджую lora\s+([a-f0-9]{6,32})\s*:\s*(owned|licensed_for_ml|public_domain)\s*;\s*(.+)', 'lora_review'),
      (r'підготуй датасет lora', 'lora_prepare'),
      (r'навчи lora', 'lora_train'),
      (r'порівняй lora\s+([a-f0-9]{6,32})', 'lora_compare'),
      (r'тестуй lora\s+([a-f0-9]{6,32})', 'lora_trial'),
      (r'вимкни lora', 'lora_disable'),
      (r'тест sdxl gpu(?:\s+(з референсом))?', 'gpu_smoke'),
    ]
    for pattern,action in patterns:
        m=re.fullmatch(pattern,norm,re.I|re.S)
        if m:
            args=tuple(x or '' for x in m.groups())
            if action in ('profile_reference','profile_progress','lora_stage_profile'):
                return action,(args[0].lower(),*args[1:])
            if action=='profile_quality_sprite':
                profile,view,pose,quality=args
                return 'profile_sprite',(profile.lower(),VIEW_UA.get(view.lower(),view.lower()),POSE_UA.get(pose.lower(),pose.lower()),
                                          'detail' if quality.lower()=='деталізація' else 'balanced')
            if action=='profile_sprite':
                profile,view,pose=args
                return action,(profile.lower(),VIEW_UA.get(view.lower(),view.lower()),POSE_UA.get(pose.lower(),pose.lower()))
            if action=='directed_sprite':
                view,pose,guided,prompt=args
                view=VIEW_UA.get(view.lower(),view.lower())
                pose=POSE_UA.get(pose.lower(),pose.lower())
                if guided.lower()=='ескіз':return 'draft_sprite',(view,pose,prompt)
                return action,(view,pose,bool(guided),prompt)
            return action,args
    # Explicit game creation commands are development, not image prompts.
    if re.match(r'^(?:створи|дороби|зроби)\s+(?:гру|додаток|програму|механіку|меню|інтерфейс)\b',norm,re.I):
        return 'develop',(original,)
    m=re.match(r'^(?:будь ласка[, ]+)?(?:намалюй|згенеруй|створи|draw|generate|create)\s+(.+)',original,re.I|re.S)
    if m:
        prompt=m.group(1).strip()
        style=bool(re.search(r'(?:у|в)\s+затвердженому\s+стилі|за\s+затвердженим\s+референсом',prompt,re.I))
        if style:prompt=re.sub(r'(?:у|в)\s+затвердженому\s+стилі|за\s+затвердженим\s+референсом','',prompt,flags=re.I).strip(' ,.:;')
        return 'generate',(prompt,style)
    from studio_controller import route_command
    action,task=route_command(original)
    if has_reference and action!='stop' and re.match(r'^(?:зміни|заміни|додай|прибери|перероби|відредагуй|виправ|edit|change|remove|add)\b',original,re.I):
        return 'generate',(original,False)
    return action,(task,)

HELP="""Керування повідомленнями:
• Створи гру Shopkeeper: Назва — єдина оригінальна гра з торгівлею, NPC, боєм та дослідженням.
• Онови Shopkeeper — переносить незмінений попередній шаблон зі збереженням резервної копії. Старі Adventure залишаються доступними.
• Список проєктів / Вибери проєкт ID / Вибери проєкт legacy — повернутися до Fantasy I.P.G. 2.
• Признач спрайт ID NPC guard/merchant/innkeeper — лише після затвердження відповідного оригінального профілю.
• Перевір проєкт — синтаксис та браузерна перевірка основних дій.
• У вибраному проєкті «Виправ ...», «Продовжуй», «Затверджую» — окрема черга, пам’ять і резервні копії.
• Згенеруй [опис персонажа] у затвердженому стилі
• Згенеруй ракурс три-чверті поза стоячи: опис дорослого персонажа в одязі.
  Ракурси: спереду, три-чверті, збоку, ззаду. Пози: стоячи, бойова, сидячи.
  Для фронтальної пози: «Згенеруй ракурс спереду поза бойова OpenPose: опис».
  OpenPose завантажує окрему модель SDXL; інші ракурси задаються текстом.
  «Згенеруй ракурс три-чверті поза стоячи ескіз: опис» — підказка композиції через SDXL img2img без додаткової моделі.
  З одним прикріпленим власним референсом ця команда застосовує IP-Adapter, а не img2img.
• Стан профілів / Стан профілю klyvra_dark_elf — перевірені ракурси і пози.
• Додай референс профілю klyvra_dark_elf до LoRA: точний опис зображення — локальна черга; права затверджуються окремо.
• Профілі персонажів — дев’ять оригінальних профілів TENKO та стан локальних референсів.
• Збережи референс профілю klyvra_dark_elf — прикріпіть один свій затверджений спрайт у костюмі; збереження лише локальне.
• Згенеруй профіль klyvra_dark_elf ракурс три-чверті поза стоячи — фіксований опис одягу й ідентичності (будь-який ID зі списку профілів). Для більшої схожості спочатку додайте референс.
  Додайте «режим деталізація» для 36–40 кроків SDXL лише для фіксованого профілю в костюмі. Звичайний режим 24–30 кроків. Якість потрібно оцінити.
  Це обмеження опису, не гарантія ідентичних пікселів; перевірте художню якість.
• Експортуй шар одягу ID — після затвердження бази і локальної правки одягу.
  Окремий PNG-шар, база, маска і точна перевірена композиція.
• Прикріпіть референс кнопкою «Файл» і напишіть потрібну зміну.
• Список спрайтів / Покажи спрайт ID / Перевір спрайт ID (аналіз локальним ШІ)
• Затверджую спрайт ID / Відхиляю спрайт ID: причина
• Доопрацюй спрайт ID: зміни / Повтори генерацію
• Виправ маскою ID: зміни — прикріпіть одну чорно-білу маску розміру спрайта (біле = зміни).
• Виправ область ID x1 y1 x2 y2: зміни — координати в пікселях оригіналу.
  Локальні правки зберігають точний фон, силует і всі пікселі поза областю.
• Встанови спрайт ID — лише після ручного затвердження; буде резервна копія і тест гри.
  Заміна основного спрайта може вимкнути старі візуальні накладки; перевірте одяг.
• Віднови спрайт — повернення попередньої версії, якщо гра не змінювалася.
• Запам'ятай ... / Виправ ... / Продовжуй / Затверджую / Стан розробки
• Діагностика / Тест SDXL GPU / Тест SDXL GPU з референсом / Стоп
  Тест завантажує реальну модель, не підміняє GPU процесором і не затверджує художню якість.
• Стан LoRA / Додай оригінал LoRA СІМЕЙСТВО: опис (одна прикріплена оригінальна робота).
• Додай спрайт ID до LoRA СІМЕЙСТВО: опис — тільки затверджений незалежний текстовий спрайт; дозвіл на навчання окремо.
• Затверджую LoRA ID: owned; підтверджую якість і права на локальне навчання
  Або licensed_for_ml / public_domain, якщо саме такі права. Споріднені варіанти мають одне сімейство.
• Підготуй датасет LoRA — лише перевірені роботи, окремі групи навчання й валідації; не запускає навчання.
• Навчи LoRA — явний запуск локального CUDA-пілота на дозволеному наборі; можливе тривале завантаження SDXL.
• Порівняй LoRA ID — CUDA A/B з однаковим seed, промптом і розміром; звіт та два спрайти.
• Тестуй LoRA ID — підключити перевірені за SHA-256 кандидатні ваги для пробних генерацій. Вимкни LoRA — повернути попередню конфігурацію.
  Технічне навчання не означає художнього затвердження.
ID можна скоротити до однозначних 6+ символів. Без ID переглядається останній спрайт.
Затвердження для гри не є дозволом на навчання LoRA."""

def approved_reference(root):
    p=Path(root)/'reference_assets'/'approved.png'
    if not p.is_file(): raise ValueError('Затверджений референс не знайдено. Прикріпіть власний файл.')
    return p

def translate_prompt(prompt,status=lambda s:None,stop=lambda:False):
    """Use local CPU Ollama for Ukrainian prompts; never replace an English description."""
    if not re.search(r'[А-Яа-яІіЇїЄєҐґ]',prompt): return prompt
    from chat_engine import request, MODEL
    from ollama_setup import ensure_server
    status('Перекладаю художній опис для SDXL локально…')
    try:
        models=ensure_server(request,status)
        if not any(x.get('name')==MODEL for x in models.get('models',[])):
            status('Завантаження локальної мовної моделі для перекладу…')
            r=request('/api/pull',{'model':MODEL,'stream':False},3600)
            if r.get('status')!='success':raise RuntimeError('Модель не завантажена')
        if stop():raise RuntimeError('Операцію зупинено.')
        data=request('/api/chat',{'model':MODEL,'stream':False,'keep_alive':0,'options':{'num_gpu':0,'temperature':0,'num_predict':160},'messages':[
            {'role':'system','content':'Translate the user visual description into concise English for Stable Diffusion. Preserve requested identity, clothes, colors, accessories and pose; do not add content or explanations. Output English prompt only.'},
            {'role':'user','content':prompt}]},120)
        result=data['message']['content'].strip()
        if not result or len(result)>1200 or re.search(r'[А-Яа-яІіЇїЄєҐґ]',result):raise ValueError('Невалідний переклад')
        if stop():raise RuntimeError('Операцію зупинено.')
        return result
    except Exception:
        if stop(): raise RuntimeError('Операцію зупинено.')
        status('Переклад недоступний; використовую початковий опис без підміни.')
        return prompt

# The legacy parser remains for existing project tooling, but the desktop routes
# only these art operations. No game-writing fallback is reachable.
ART_ACTIONS = frozenset(('help','assets','diagnose','show','vision','approve_sprite','reject_sprite',
    'character_profiles','roster_progress','profile_progress','profile_reference','profile_sprite',
    'generate','draft_sprite','directed_sprite','wardrobe_export','mask_refine','region_refine','refine','retry',
    'lora','lora_stage','lora_stage_sprite','lora_stage_profile','lora_review','lora_prepare','lora_train',
    'lora_trial','lora_compare','lora_disable','gpu_smoke','image','equipment','animation','idle',
    'lora_batch','chat','stop','art_only','art_outputs','sprite_format','sprite_export','natural_art'))

def parse_art(text, has_reference=False):
    norm=text.strip().rstrip('!.').strip()
    from art_options import parse_options
    # Explicit header before ':'; ordinary prose stays in the normal parser.
    m=re.fullmatch(r'(?:згенеруй|намалюй|створи)\s+(зображення|фон|ілюстрацію|екіпірування|предмет|спрайт|модель)\s+([^:]+):\s*(.+)',norm,re.I|re.S)
    if m:
        kind,head,prompt=m.groups()
        if re.search(r'\d+\s*[xх×]\s*\d+|\b(?:png|jpe?g|webp|tiff?|bmp|деталізація|баланс|чернетка|seed|anime|general|auto)\b',head,re.I):
            action='sprite_format' if kind.lower() in ('спрайт','модель') else 'equipment' if kind.lower() in ('екіпірування','предмет') else 'image'
            return action,(prompt,parse_options(head))
    m=re.fullmatch(r'експортуй спрайт\s+([a-f0-9]{6,32})\s*:\s*(.+)',norm,re.I|re.S)
    if m:return 'sprite_export',(m[1],parse_options(m[2]))
    patterns=[
        (r'(?:згенеруй|намалюй|створи)\s+(?:зображення|фон|ілюстрацію)(?:\s*:\s*|\s+)(.+)','image'),
        (r'(?:згенеруй|намалюй|створи)\s+(?:екіпірування|предмет)(?:\s*:\s*|\s+)(.+)','equipment'),
        (r'(?:збери|створи)\s+анімацію\s+(\d+)\s*fps(?:\s*:\s*([a-f0-9 ,]+))?','animation'),
        (r'(?:збери|створи)\s+анімацію спокою\s+(\d+)\s*fps(?:\s*:\s*([a-f0-9]{6,32}))?','idle'),
        (r'додай референси lora\s+([^:]+):\s*(.+)','lora_batch'),
        (r'(?:папка результатів|результати|експорт)','art_outputs'),
    ]
    for pattern, action in patterns:
        m=re.fullmatch(pattern,norm,re.I|re.S)
        if m:return action,tuple(x or '' for x in m.groups())
    action,args=parse(text,has_reference)
    if action not in ART_ACTIONS:return 'art_only',()
    return action,args

ART_HELP="""KLYVRA — локальна художня студія. Просто опишіть, що хочете побачити.
Локальна правка: «Зміни тканину на зелену в області 380,160,490,340».
Або додайте чорно-білу PNG-маску розміру зображення та напишіть «Зміни тканину за маскою».
Біле — редагується, чорне — захищено. Два файли: джерело, потім маска.
Для точного кольору без генерації: «Перефарбуй плащ у #386746 за маскою».

ПРИКЛАДИ ЗВИЧАЙНИХ ЗАПИТІВ
• Казковий ліс на світанку, горизонтальне зображення.
• Намалюй дорослу ельфійку в темно-пурпуровому плащі, на прозорому фоні.
• Хочу срібний меч із сапфіром.
• Зроби плащ синім. / Додай золотий візерунок. / Ще раз.
• Збережи у WebP 1920x1080. / Покажи останнє зображення.
• «Назад», «Вперед», «Покажи варіанти», «Покажи варіант 2».
• Прикріпіть власний референс і напишіть, що змінити.
• «Намалюй портрет за стилем референсу» — IP-Adapter, зовнішність/стиль без фіксації композиції.
• Для двох файлів: «Перше — композиція, друге — зовнішність. Намалюй портрет».
Формат, модель та розмір підбираються автоматично; можна уточнити їх у звичайному реченні.
Для анімацій прикріпіть послідовність кадрів або попросіть простий цикл спокою.

РОЗШИРЕНІ КОМАНДИ (необов'язкові)

ЗОБРАЖЕННЯ І МОДЕЛІ (2D)
• Згенеруй зображення: опис ілюстрації або фону. Можна прикріпити один власний референс.
• Згенеруй зображення 1920x1080 WebP деталізація: опис
• Згенеруй спрайт 1200x1800 PNG деталізація anime: опис
• Експортуй спрайт ID: 1600x2400 TIFF
  Формати: PNG, JPEG, WebP, TIFF, BMP. Розмір підбирається під RAM/VRAM; експорт має точні запитані пікселі.
  Режими: чернетка, баланс, деталізація; seed 42; anime/general/auto. Деталізація має два проходи для ілюстрації та спрайтів без референсу (з перевіркою силуету); великий експорт може масштабувати нативне зображення.
  PNG/WebP/TIFF підтримують альфа-канал; JPEG/BMP — біле тло для спрайта.
• Згенеруй дорослу ельфійку в костюмі — прозорий повнофігурний спрайт SDXL.
• Згенеруй ракурс три-чверті поза стоячи: опис — контроль пози і ракурсу.
• Профілі персонажів / Збережи референс профілю ID (один файл).
• Згенеруй профіль ID ракурс спереду поза стоячи режим деталізація.
• Список спрайтів / Покажи спрайт ID / Перевір спрайт ID / Затверджую спрайт ID.
• Доопрацюй спрайт ID: зміни / Повтори генерацію.
• Виправ маскою ID: зміни (одна чорно-біла маска, біле = редагувати).
• Виправ область ID x1 y1 x2 y2: зміни.

ЕКІПІРУВАННЯ
• Згенеруй екіпірування: опис одного предмета (зброя, плащ, обладунок тощо).
  Зберігаються оригінал і кандидат прозорого PNG, якщо маска придатна.
• Експортуй шар одягу ID — після затвердженої локальної правки одягу.

АНІМАЦІЯ
• Збери анімацію 8 FPS — прикріпіть 2–12 PNG у потрібному порядку, однакового розміру.
• Збери анімацію 8 FPS: ID1 ID2 ID3 — або використайте затверджені спрайти.
• Створи анімацію спокою 8 FPS: ID — плавний вертикальний рух одного спрайта; або прикріпіть один PNG.
  Експорт: APNG, прозорий атлас і JSON. Це монтаж кадрів, не модель AI-відео.

РЕФЕРЕНСИ І НАВЧАННЯ
• Додай оригінал LoRA СІМЕЙСТВО: опис — один власний прозорий спрайт.
• Додай референси LoRA СІМЕЙСТВО: опис — до 12 споріднених оригінальних спрайтів.
• Стан LoRA — список і готовність.
• Затверджую LoRA ID: owned; підтверджую якість і права на локальне навчання
  Або licensed_for_ml / public_domain, якщо це відповідає правам.
• Підготуй датасет LoRA / Навчи LoRA / Порівняй LoRA ID / Тестуй LoRA ID / Вимкни LoRA.
  Навчання — окрема явна команда, після перевірки прав та якості. Референс для генерації не є дозволом на навчання.

Діагностика / Тест SDXL GPU / Папка результатів / Стоп.
ID можна скоротити до однозначних 6+ символів. Старі ігрові проєкти збережені окремо."""
