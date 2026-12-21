"""Local SDXL UNet-LoRA pilot training. Never downloads or starts without explicit call."""
import gc,json,math,random
from pathlib import Path
from uuid import uuid4
from studio_assets import atomic_json,digest,stamp
from lora_dataset import RIGHTS,within,dataset_canvas,reject_known_bad_sample
from local_engine import GenerationCancelled,open_image

STYLE_TRIGGER='klyvra_cel_rpg'
WEIGHTS='pytorch_lora_weights.safetensors'

def checked_dataset(folder):
    """Verify prepared bytes and captions before exposing anything to a trainer."""
    folder=Path(folder).resolve()
    if (folder/'HOLD_STYLE_REVIEW.txt').exists():raise ValueError('Dataset held for revised art approval; prepare a new dataset from current reviews')
    audit=json.loads((folder/'dataset_audit.json').read_text(encoding='utf-8'))
    resolution=audit['resolution']
    canvas=dataset_canvas(resolution,audit.get('canvas_mode','square'))
    if audit.get('canvas',list(canvas))!=list(canvas):raise ValueError('Invalid SDXL dataset canvas')
    result={};seen=set();prepared_seen=set();groups={};lineages={};originals={}
    for split in ('train','validation'):
        rows=[json.loads(x) for x in (folder/split/'metadata.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
        entries=[r for r in audit['entries'] if r['split']==split]
        index={r['file']:r for r in entries}
        if len(rows)!=len(entries) or len(index)!=len(entries) or len(rows)!=audit['counts'][split] or not rows or len({r['file_name'] for r in rows})!=len(rows):
            raise ValueError('Incomplete or duplicate dataset records')
        groups[split]=set();lineages[split]=set();originals[split]=set();result[split]=[]
        for row in rows:
            name=row['file_name']
            if Path(name).name!=name or name not in index:raise ValueError('Invalid dataset path')
            e=index[name]
            if e['rights'] not in RIGHTS or not e['permission_note'].strip():raise ValueError('Missing approved rights')
            import hashlib
            caption=row['text']
            if not caption.strip() or hashlib.sha256(caption.encode()).hexdigest()!=e['caption_sha256']:raise ValueError('Caption modified')
            path=within(folder/split,name)
            if digest(path)!=e['prepared_sha256'] or open_image(path).size!=canvas:raise ValueError('Image modified or incorrect dimensions')
            if e['prepared_sha256'] in prepared_seen:raise ValueError('Duplicate prepared image')
            prepared_seen.add(e['prepared_sha256'])
            review=e.get('review',{})
            if review.get('style_review_status') not in (None,'approved'):raise ValueError('Dataset style review pending')
            reject_known_bad_sample(review.get('source_sha256') or '', '')
            provenance=review.get('provenance')
            original=provenance.get('original_source_sha256') if isinstance(provenance,dict) else None
            if original:
                reject_known_bad_sample(original,'')
                originals[split].add(original)
            if e['pixel_sha256'] in seen:raise ValueError('Duplicate image in training split')
            seen.add(e['pixel_sha256'])
            groups[split].add(e['group']);lineages[split].add(e.get('source_family') or e['group'])
            result[split].append((path,STYLE_TRIGGER+', '+caption))
    if groups['train']&groups['validation'] or lineages['train']&lineages['validation'] or originals['train']&originals['validation']:raise ValueError('Related works cross training and validation')
    return resolution,result

def noise_loss(torch,unet,scheduler,record,device,generator):
    """One real SDXL denoising objective, shared by production and tiny-model test."""
    latent,hidden,pooled,time_ids=(x.to(device) for x in record)
    dtype=next(p for p in unet.parameters() if not p.requires_grad).dtype
    latent=latent.to(dtype);hidden=hidden.to(dtype);pooled=pooled.to(dtype);time_ids=time_ids.to(dtype)
    noise=torch.randn(latent.shape,device=device,dtype=dtype,generator=generator)
    timesteps=torch.randint(0,scheduler.config.num_train_timesteps,(latent.shape[0],),device=device,generator=generator,dtype=torch.long)
    noisy=scheduler.add_noise(latent,noise,timesteps)
    prediction=unet(noisy,timesteps,encoder_hidden_states=hidden,
                    added_cond_kwargs={'text_embeds':pooled,'time_ids':time_ids}).sample
    if scheduler.config.prediction_type=='epsilon':target=noise
    elif scheduler.config.prediction_type=='v_prediction':target=scheduler.get_velocity(latent,noise,timesteps)
    else:raise ValueError('Unsupported scheduler prediction type')
    return torch.nn.functional.mse_loss(prediction.float(),target.float())

def fit_lora(torch,unet,scheduler,train,validation,*,device,rank=8,steps=200,seed=42,status=lambda _:None,stop=lambda:False):
    """Fit only UNet attention adapters; validation loss is numeric, not artwork approval."""
    from peft import LoraConfig
    if rank not in (2,4,8,16) or type(steps) is not int or not 1<=steps<=2000 or not train or not validation:raise ValueError('Invalid training options')
    torch.manual_seed(seed)
    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=rank,lora_alpha=rank,target_modules=['to_q','to_k','to_v','to_out.0']))
    unet.to(device)
    if device=='cuda':
        for p in unet.parameters():
            if p.requires_grad:p.data=p.data.float()
        unet.enable_gradient_checkpointing()
    params=[p for p in unet.parameters() if p.requires_grad]
    if not params:raise RuntimeError('No LoRA trainable parameters')
    optimizer=torch.optim.AdamW(params,lr=1e-4)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024,enabled=device=='cuda' and next(p for p in unet.parameters() if not p.requires_grad).dtype==torch.float16)
    rng=torch.Generator(device=device).manual_seed(seed)
    def check():
        if stop():raise GenerationCancelled('Навчання зупинено; ваги не затверджено.')
    def validate():
        unet.eval();g=torch.Generator(device=device).manual_seed(seed+1)
        losses=[]
        with torch.no_grad():
            for r in validation[:8]:
                check()
                value=float(noise_loss(torch,unet,scheduler,r,device,g).item())
                if not math.isfinite(value):raise RuntimeError('Non-finite validation loss')
                losses.append(value)
        return sum(losses)/len(losses)
    before=validate();unet.train()
    losses=[];history=[];best=None;best_state=None;best_step=None
    # At most five fixed-seed held-out checks; save only trainable adapter
    # tensors on CPU, not another copy of the base UNet in VRAM.
    interval=max(1,math.ceil(steps/5))
    order=list(range(len(train)));shuffle=random.Random(seed)
    for step in range(steps):
        check()
        optimizer.zero_grad(set_to_none=True)
        if step%len(train)==0:shuffle.shuffle(order)
        loss=noise_loss(torch,unet,scheduler,train[order[step%len(train)]],device,rng)
        value=float(loss.item())
        if not math.isfinite(value):raise RuntimeError('Non-finite training loss')
        scaler.scale(loss).backward();scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
        scaler.step(optimizer);scaler.update()
        losses.append(value)
        status(f'LoRA: крок {step+1}/{steps}, loss={value:.4f}')
        if (step+1)%interval==0 or step+1==steps:
            value=validate();check()
            history.append({'step':step+1,'loss':value})
            if best is None or value<best:
                best=value;best_step=step+1
                best_state=[p.detach().cpu().clone() for p in params]
            status(f'LoRA: контроль валідації {step+1}/{steps}, loss={value:.4f}')
            unet.train()
    check()
    if best_state is None:raise RuntimeError('Missing validation checkpoint')
    with torch.no_grad():
        for p,snapshot in zip(params,best_state):p.copy_(snapshot)
    del best_state
    unet.eval();check()
    return {'steps':steps,'rank':rank,'seed':seed,'train_loss_first':losses[0],'train_loss_last':losses[-1],
            'validation_loss_before':before,'validation_loss_after':best,
            'validation_loss_last_step':history[-1]['loss'],'validation_history':history,
            'selected_checkpoint_step':best_step,'validation_improved':best<before,
            'selection':'minimum_fixed_seed_validation_loss_trained_checkpoint',
            'validation_examples':min(len(validation),8),'trainable_parameters':sum(p.numel() for p in params),
            'art_approved':False}

def encode_records(torch,pipe,rows,resolution,device,status,stop):
    """Freeze encoders and cache conditioning on CPU so they leave VRAM before training."""
    import numpy as np
    result={};dimensions={}
    generator=torch.Generator(device=device).manual_seed(42)
    def flush():
        gc.collect()
        if device=='cuda':torch.cuda.empty_cache()
    try:
        pipe.vae.requires_grad_(False).eval().to(device,dtype=torch.float32)
        for name,items in rows.items():
            result[name]=[];dimensions[name]=[]
            for n,(path,caption) in enumerate(items):
                if stop():raise GenerationCancelled('Підготовку навчання зупинено.')
                status(f'VAE {name}: {n+1}/{len(items)}')
                image=open_image(path,'RGB')
                dimensions[name].append((image.height,image.width))
                pixels=np.asarray(image,dtype=np.float32)/127.5-1
                tensor=torch.from_numpy(pixels.copy()).permute(2,0,1).unsqueeze(0).to(device)
                with torch.no_grad():
                    latent=pipe.vae.encode(tensor).latent_dist.sample(generator=generator)*pipe.vae.config.scaling_factor
                    result[name].append(latent.cpu().half())
                del tensor,latent
        pipe.vae.to('cpu');flush()
        pipe.text_encoder.requires_grad_(False).eval().to(device)
        pipe.text_encoder_2.requires_grad_(False).eval().to(device)
        for name,items in rows.items():
            for n,(_,caption) in enumerate(items):
                if stop():raise GenerationCancelled('Підготовку навчання зупинено.')
                status(f'Text {name}: {n+1}/{len(items)}')
                with torch.no_grad():
                    text,_,pool,_=pipe.encode_prompt(prompt=caption,device=device,num_images_per_prompt=1,do_classifier_free_guidance=False)
                h,w=dimensions[name][n]
                time_ids=torch.tensor([[h,w,0,0,h,w]],dtype=text.dtype)
                result[name][n]=(result[name][n],text.cpu().half(),pool.cpu().half(),time_ids)
                del text,pool
    finally:
        pipe.vae.to('cpu');pipe.text_encoder.to('cpu');pipe.text_encoder_2.to('cpu')
        flush()
    return result

def train_pilot(dataset,root,status=lambda _:None,stop=lambda:False,*,steps=200,rank=8):
    """CUDA-only pretrained SDXL training; bounded pilot, not a production quality claim."""
    import torch
    from diffusers import StableDiffusionXLPipeline,DDPMScheduler
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import get_peft_model_state_dict
    resolution,rows=checked_dataset(dataset)
    if sum(len(x) for x in rows.values())>128:raise ValueError('Пілот обмежено 128 зображеннями.')
    if not torch.cuda.is_available():raise RuntimeError('Для навчання потрібна CUDA GPU; CPU не використовується.')
    free,_=torch.cuda.mem_get_info()
    # Conservative guard, not a guarantee; training requires more memory than inference.
    if free<12*2**30:raise RuntimeError('Потрібно орієнтовно 12 ГіБ вільної VRAM для цього пілотного режиму.')
    from cpu_preflight import available_ram
    if available_ram()<12:raise RuntimeError('Пілот потребує орієнтовно 12 ГіБ доступної RAM для підготовки SDXL.')
    if stop():raise GenerationCancelled('Навчання зупинено.')
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    out=root/('training-'+uuid4().hex);out.mkdir()
    report={'kind':'sdxl_lora_pilot','created':stamp(),'status':'running','art_approved':False,
            'dataset_audit_sha256':digest(Path(dataset)/'dataset_audit.json'),'model':'stabilityai/stable-diffusion-xl-base-1.0',
            'style_trigger':STYLE_TRIGGER,'resolution':resolution,
            'canvas':list(open_image(rows['train'][0][0]).size)}
    atomic_json(out/'report.json',report)
    pipe=None;records=None
    try:
        status('Завантажую SDXL для локального навчання LoRA…')
        pipe=StableDiffusionXLPipeline.from_pretrained(report['model'],torch_dtype=torch.float16,variant='fp16',use_safetensors=True)
        records=encode_records(torch,pipe,rows,resolution,'cuda',status,stop)
        scheduler=DDPMScheduler.from_config(pipe.scheduler.config)
        unet=pipe.unet
        # Free CPU encoder weights and cached pipeline before allocating optimizer.
        del pipe;pipe=None;gc.collect();torch.cuda.empty_cache()
        metrics=fit_lora(torch,unet,scheduler,records['train'],records['validation'],device='cuda',rank=rank,steps=steps,status=status,stop=stop)
        if stop():raise GenerationCancelled('Навчання зупинено.')
        StableDiffusionXLPipeline.save_lora_weights(out,unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(unet)),safe_serialization=True)
        weights=out/WEIGHTS
        if not weights.is_file() or weights.stat().st_size==0:raise RuntimeError('Не створено ваги LoRA.')
        report.update(status='candidate',metrics=metrics,weights=WEIGHTS,sha256=digest(weights))
    except Exception as exc:
        report.update(status='cancelled' if isinstance(exc,GenerationCancelled) else 'failed',error=str(exc))
        (out/WEIGHTS).unlink(missing_ok=True)
    finally:
        pipe=None;records=None
        if 'unet' in locals(): del unet
        gc.collect()
        try:torch.cuda.empty_cache()
        except Exception:pass
        atomic_json(out/'report.json',report)
    return out,report

def checked_weights(root,selector):
    root=Path(root).resolve()
    if len(selector)<6 or any(c not in '0123456789abcdef' for c in selector):raise ValueError('Укажіть ID навчання (6+ символів).')
    matches=[p for p in root.glob('training-'+selector+'*') if p.is_dir() and p.resolve().parent==root]
    if len(matches)!=1:raise ValueError('Неоднозначний чи невідомий ID навчання.')
    folder=matches[0].resolve()
    report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
    if report.get('status')!='candidate' or report.get('weights')!=WEIGHTS:raise ValueError('Навчання не завершено.')
    p=(folder/WEIGHTS).resolve()
    if p.parent!=folder or not p.is_file() or digest(p)!=report.get('sha256'):raise ValueError('Ваги змінені чи відсутні.')
    return p,report
