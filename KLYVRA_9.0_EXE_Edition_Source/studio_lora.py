"""Local LoRA preparation: approved reference, explicit per-image rights, split audit."""
import json
from pathlib import Path
from uuid import uuid4
from PIL import Image
from studio_assets import atomic_json,digest,stamp
from local_engine import open_image
from lora_dataset import RIGHTS,prepare,reject_known_bad_sample
from lora_readiness import readiness
from studio_sprite_qc import inspect_sprite
from sprite_matte import looks_like_filled_panel
from sprite_composition import raw_edge_evidence

class TrainingStudio:
    def __init__(self,root,reference_root=None):
        self.root=Path(root).resolve();self.root.mkdir(parents=True,exist_ok=True)
        self.state=self.root/'reviews.json'
        self.reference_root=Path(reference_root).resolve() if reference_root else None
    def load(self):
        if not self.state.exists():return []
        rows=json.loads(self.state.read_text(encoding='utf-8'))
        if not isinstance(rows,list) or any(not isinstance(r,dict) for r in rows):raise ValueError('Пошкоджений журнал LoRA.')
        return rows
    def save(self,rows):atomic_json(self.state,rows)
    def stage(self,source,group,caption,*,seed_record=None,candidate_source=None,profile_source=None):
        group=group.strip();caption=caption.strip()
        if not group or len(group)>100 or not caption or len(caption)>2000:raise ValueError('Потрібні назва сімейства дизайну та опис зображення.')
        source=Path(source).resolve();sha=digest(source)
        if seed_record and sha!=seed_record.get('sha256'):raise ValueError('Затверджений референс змінився.')
        if candidate_source and sha!=candidate_source.get('candidate_sha256'):raise ValueError('Спрайт змінився під час підготовки.')
        if candidate_source:
            from lora_readiness import derivative_candidate
            if derivative_candidate(candidate_source):raise ValueError("Похідний або керований референсом спрайт не є незалежним джерелом LoRA.")
        if profile_source is not None:
            from lora_readiness import validate_profile_source
            validate_profile_source(profile_source,group,sha,profile_source.get("source_sha256"))
            reject_known_bad_sample(profile_source["source_sha256"],"")
        rows=self.load()
        if profile_source and any(r.get("original_source_sha256")==profile_source["source_sha256"] and r.get("source_family")!=group for r in rows):
            raise ValueError("Одне джерело не може належати різним сімействам LoRA.")
        for r in rows:
            if r.get('import_sha256')==sha:
                if profile_source and r.get("source_family")!=group:
                    raise ValueError("Цей референс уже в іншому сімействі; дублювання заборонено.")
                return r
        im=open_image(source)
        import hashlib
        original_pixels=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
        reject_known_bad_sample(sha,original_pixels)
        qc=inspect_sprite(im);preprocess=None
        # Manual originals may lack breathing room although the whole solid
        # silhouette is inside the frame. Pad without cropping/resampling.
        # Never rehabilitate a clipped or rejected generation this way.
        if ((seed_record is None or seed_record.get("allow_margin_padding") is True) and candidate_source is None and
            set(qc["issues"])=={"clipped_or_no_margin"} and not qc["frame_contact"]
            and not looks_like_filled_panel(im.getchannel("A")) and not raw_edge_evidence(im)):
            pad=max(16,round(min(im.size)*.04))
            size=(im.width+2*pad,im.height+2*pad)
            if size[0]*size[1]>16000000:raise ValueError("Оригінал завеликий після додавання відступів.")
            padded=Image.new("RGBA",size);padded.paste(im,(pad,pad))
            if padded.crop((pad,pad,pad+im.width,pad+im.height)).tobytes()!=im.tobytes():
                raise RuntimeError("Під час додавання відступів змінено пікселі.")
            preprocess={"method":"transparent_margin_only","pad_pixels":pad,"original_size":list(im.size),
                        "source_sha256":sha,"original_pixel_sha256":original_pixels,"new_size":list(size)}
            im=padded;qc=inspect_sprite(im)
        if not qc['passed'] or looks_like_filled_panel(im.getchannel('A')):raise ValueError('Потрібен окремий прозорий спрайт без технічного браку.')
        pixels=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
        reject_known_bad_sample(sha,pixels)
        for r in rows:
            if r.get('pixel_sha256')==pixels:
                if profile_source and r.get("source_family")==group:return r
                raise ValueError('Ті самі пікселі вже у наборі; дублікати не допускаються.')
        if digest(source)!=sha:raise ValueError('Джерело змінилося під час читання.')
        sid=uuid4().hex; png=self.root/(sid+'.png'); txt=self.root/(sid+'.txt')
        try:
            with png.open('xb') as f:im.save(f,format='PNG')
            with txt.open('x',encoding='utf-8') as f:f.write(caption)
            row={'sample_id':sid,'file':png.name,'caption_file':txt.name,
                 'prepared_sha256':digest(png),'caption_sha256':digest(txt),'size':list(im.size),
                 'import_sha256':sha,'pixel_sha256':pixels,'original_source_sha256':sha,
                 'source_family':group,'role':'original_single_character','rights_confirmed':False,
                 'rights':None,'permission_note':'','approved_for_training':False,'reviewer':'',
                 'staged_at':stamp(),'technical':qc}
            if preprocess:row['source_preprocess']=preprocess
            if seed_record:
                if seed_record.get('approved_for_training') is not True or seed_record.get('rights') not in RIGHTS or not seed_record.get('permission_note') or not seed_record.get('reviewer'):
                    raise ValueError('Немає явного дозволу для референсу.')
                row.update(original_source_sha256=seed_record['original_source_sha256'],rights_confirmed=True,
                           rights=seed_record['rights'],permission_note=seed_record['permission_note'],
                           approved_for_training=True,reviewer=seed_record['reviewer'])
            if candidate_source:
                row.update(original_source_sha256=candidate_source['raw_sha256'],
                           generated_candidate=candidate_source)
            if profile_source:
                row.update(original_source_sha256=profile_source["source_sha256"],
                           profile_reference=profile_source,style_review_status="pending")
            rows.append(row);self.save(rows);return row
        except Exception:
            png.unlink(missing_ok=True);txt.unlink(missing_ok=True);raise
    def stage_profile_reference(self,store,profile_id,caption):
        """Stage an explicitly imported local original, bind its family, never its rights."""
        from character_profiles import profile_record,profile_sha256,STYLE_LOCK
        p=profile_record(profile_id)
        found=store.get_record(profile_id)
        if found is None:raise ValueError("Спочатку імпортуйте власний затверджений референс профілю.")
        path,rec=found
        source={"profile_id":profile_id,"profile_sha256":profile_sha256(profile_id),
                "style_lock":STYLE_LOCK,"source_sha256":rec["source_sha256"],
                "reference_sha256":rec["sha256"],"rights_inherited":False}
        return self.stage(path,p["source_family"],caption,profile_source=source)

    def stage_reviewed_candidate(self,library,selector,group,caption):
        """Import a visually approved independent text-only sprite as pending ML review.
        Approval for game art is not permission to train. Reference-conditioned,
        derivative and LoRA-conditioned examples cannot masquerade as new families.
        """
        row,path,report=library.get(selector)
        if row.get('status')!='approved' or row.get('review',{}).get('human') is not True or report.get('passed') is not True:
            raise ValueError('Спочатку явно затвердіть художню якість спрайта.')
        generation=report.get('generation') or {}
        condition=row.get('conditioning') or {}
        scales=generation.get('adapter_scales') or {}
        if (report.get("auto_head_repair") or (report.get("ground_shadow_repair") or {}).get("applied") or (report.get("enclosed_gap_repair") or {}).get("applied") or condition.get("character_profile") or generation.get("character_profile") or row.get('parent') or row.get('references') or any(condition.get(k) for k in ('reference','identity','control','style','guided','draft'))
            or generation.get('mode')!='text' or not all(k in scales for k in ('identity','control','lora'))
            or any(scales.get(k) is not None for k in ('identity','control','lora'))):
            raise ValueError('Ця команда лише для незалежного текстового спрайта без референсу, правок і LoRA. Пов’язані роботи додавайте в одне сімейство.')
        raw=path.with_suffix('.raw.png')
        if not raw.is_file() or digest(raw)!=report.get('source_sha256'):
            raise ValueError('Відсутній або змінений вихідний кадр генерації.')
        if raw_edge_evidence(open_image(raw)):
            raise ValueError('Вихідний кадр має ознаки обрізання; до навчання не допускається.')
        provenance={'candidate_id':row['id'],'candidate_sha256':row['sha256'],
                    'raw_sha256':report['source_sha256'],'report_sha256':row['report_sha256'],
                    'model':generation.get('model'),'seed':generation.get('seed'),
                    'art_review_at':row['review'].get('at'),'rights_inherited':False}
        return self.stage(path,group,caption,candidate_source=provenance)
    def seed(self):
        if not self.reference_root:return None
        rec=json.loads((self.reference_root/'approved_training.json').read_text(encoding='utf-8'))
        if rec.get('schema')!=1 or rec.get('file')!='approved.png':raise ValueError('Некоректний запис дозволу.')
        return self.stage(self.reference_root/'approved.png',rec['source_family'],rec['caption'],seed_record=rec)
    def seed_all(self):
        first=self.seed()
        rows=[first] if first is not None else []
        if not self.reference_root:return rows
        path=self.reference_root/"approved_additional_training.json"
        if not path.exists():return rows
        spec=json.loads(path.read_text(encoding="utf-8"))
        entries=spec.get("references")
        if spec.get("schema")!=1 or not isinstance(entries,list) or not 1<=len(entries)<=16:
            raise ValueError("Некоректний реєстр додаткових дозволених референсів.")
        for rec in entries:
            name=rec.get("file")
            if not isinstance(name,str) or Path(name).name!=name or name=="approved.png":
                raise ValueError("Некоректний шлях додаткового референсу.")
            if rec.get("role")!="original_single_character" or rec.get("sha256")!=rec.get("original_source_sha256"):
                raise ValueError("Некоректне походження додаткового референсу.")
            rows.append(self.stage(self.reference_root/name,rec["source_family"],rec["caption"],seed_record=rec))
        return rows
    def review(self,selector,rights,note):
        if rights not in RIGHTS or not note.strip():raise ValueError('Потрібні тип прав та явне підтвердження дозволу на навчання.')
        rows=self.load(); matches=[r for r in rows if r['sample_id'].startswith(selector)]
        if len(selector)<6 or len(matches)!=1:raise ValueError('Укажіть однозначний ID LoRA (6+ символів).')
        row=matches[0]
        # Exact bytes (picture and caption) bind the user's review.
        for name,sha in (('file','prepared_sha256'),('caption_file','caption_sha256')):
            p=(self.root/row[name]).resolve()
            if p.parent!=self.root or not p.is_file() or digest(p)!=row[sha]:raise ValueError('Роботу або опис змінено після додавання.')
        if row.get("profile_reference") is not None:
            from lora_readiness import validate_profile_source
            validate_profile_source(row["profile_reference"],row["source_family"],row["import_sha256"],row["original_source_sha256"])
        im=open_image(self.root/row['file'])
        import hashlib
        reject_known_bad_sample(row["import_sha256"],hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest())
        reject_known_bad_sample(row["original_source_sha256"],"")
        qc=inspect_sprite(im)
        if not qc['passed'] or looks_like_filled_panel(im.getchannel('A')):
            raise ValueError('Спрайт не пройшов актуальний технічний контроль.')
        row.update(rights=rights,rights_confirmed=True,permission_note=note.strip()[:2000],
                   approved_for_training=True,style_review_status="approved",reviewer='Локальний користувач: явне затвердження художньої якості та прав',reviewed_at=stamp())
        self.save(rows);return row
    def status(self):
        return readiness(self.load(),self.root)
    def prepare(self,resolution=768):
        report=self.status()
        if not report['ready_for_training']:raise ValueError('LoRA не готова: '+', '.join(report['blockers']))
        manifest=self.root/('manifest-'+uuid4().hex+'.json')
        atomic_json(manifest,report['training_manifest'])
        folder=self.root/('dataset-'+uuid4().hex)
        audit=prepare(manifest,folder,resolution=resolution,canvas_mode="portrait")
        return folder,audit
