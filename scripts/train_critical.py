"""Matched reduced-scale 0.5B baselines and latent compression on CUDA."""
import ast
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_from_disk

ROOT=Path('/root/autodl-tmp/interlat-run')
REPO=ROOT/'Interlat'
EXP=ROOT/'experiments/20261130_critical_05b'
LOG=EXP/'logs'
ART=EXP/'results'
DEVICE='cuda:0'
MAX_LENGTH=4096
K=8
SEED=42
EPOCHS=8
ACCUM=8
torch.set_num_threads(8)
sys.path[:0]=[str(REPO),str(REPO/'core_training')]
from core_training.hidden_model.custom_model import ModelWithInsertedHiddenState
from compression_training.compress import StudentOverTeacher
assert torch.cuda.is_available()
torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
config=json.loads((EXP/'config.json').read_text())
config.update({'epochs':EPOCHS,'micro_batch':2,'gradient_accumulation':ACCUM,'global_batch':16,
               'attention':'sdpa','parameter_dtype':'float32','autocast':'bfloat16',
               'actor_lr':1e-5,'compression_lr':5e-5,'compression_epochs':2,
               'negative_pool_size':2,'max_text_tokens':MAX_LENGTH})
(EXP/'config.json').write_text(json.dumps(config,indent=2))

def emit(event,**data):
    rec={'unix':time.time(),'time_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'event':event,**data}
    with (LOG/'training_events.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
    print(json.dumps(rec),flush=True)
    return rec

def amp():return torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False)

tokenizer=AutoTokenizer.from_pretrained(ROOT/'artifacts/actor_checkpoint')
tokenizer.padding_side='right'
source=ast.parse((ROOT/'run_demo.py').read_text())
names=['make_sample','collate','assemble','encoded_latent','generated_latent']
module=ast.Module(body=[n for n in source.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[])
exec(compile(ast.fix_missing_locations(module),str(ROOT/'run_demo.py'),'exec'))

while not (EXP/'data/hidden_576/hf_dataset/dataset_info.json').exists():
    if time.time()>config['deadline_unix']-3600:raise RuntimeError('Collection exceeded reserved training budget')
    time.sleep(10)
hidden_rows=load_from_disk(str(EXP/'data/hidden_576/hf_dataset'))
assert len(hidden_rows)==576
hidden={str(x['task_id']):x for x in hidden_rows}
rows=json.loads((EXP/'data/trajectories_576.json').read_text())
samples=[make_sample(row,hidden[str(row['id'])]) for row in rows]
train_samples=samples[:512];valid_samples=samples[512:]
assert len(set(s['id'] for s in train_samples)&set(s['id'] for s in valid_samples))==0
checks=[]
for s in samples:
    h=s['prepended_hidden_states'];assert h.shape[1]==896 and torch.isfinite(h).all() and h.std()>0
    checks.append({'id':s['id'],'hidden_length':h.shape[0],'source_length':s['source_length'],
                   'supervised_tokens':int((s['labels']!=-100).sum()),'truncated':s['truncated']})
(ART/'data_checks.json').write_text(json.dumps(checks,indent=2))
emit('data_ready',train=512,validation=64,truncated=sum(s['truncated'] for s in samples))

def fresh_actor(path=None):
    torch.manual_seed(SEED)
    p=path or ROOT/'models/Qwen2.5-0.5B'
    base=AutoModelForCausalLM.from_pretrained(p,torch_dtype=torch.float32,attn_implementation='sdpa')
    base.resize_token_embeddings(len(tokenizer),mean_resizing=False);base.config.use_cache=False
    model=ModelWithInsertedHiddenState(base,128,896,prepended_input_dim=896).to(DEVICE)
    model.tokenizer=tokenizer
    if path is not None:
        states=torch.load(Path(path)/'hidden_mha_state.pt',map_location=DEVICE,weights_only=True)
        for name in ['hidden_mha','pre_ln','post_ln','adaptive_proj']:getattr(model,name).load_state_dict(states[name])
    return model

def baseline_forward(model,batch,mode):
    if mode=='no_cot':
        return model.base_model(input_ids=batch['input_ids'],attention_mask=batch['attention_mask'],
                                labels=batch['labels'],use_cache=False)
    data=model.insert_plan_tokens(batch['input_ids'],batch['attention_mask'],batch['labels'],
                                  batch['human_end_positions'],batch['plans'])
    return model.base_model(**data,use_cache=False)

@torch.no_grad()
def score(model,mode,items):
    model.eval();losses=[]
    for s in items:
        batch=collate([s])
        with amp():
            if mode=='interlat':
                global actor
                actor=model
                latent=encoded_latent(s);emb,mask,labels=assemble(s,latent)
                out=model.base_model(inputs_embeds=emb,attention_mask=mask,labels=labels,use_cache=False)
            elif mode=='compressed':
                batch.pop('plans');out=model(**batch)
            else:out=baseline_forward(model,batch,mode)
        losses.append(out.loss.item())
        del out,batch
    return float(np.mean(losses))

prior=ART/'training_summary.json'
timings=json.loads(prior.read_text()) if prior.exists() else []
completed={r['method'] for r in timings}
for mode in ['no_cot','cot_full','interlat']:
    if mode in completed:
        emit('resumed_completed_method',method=mode)
        continue
    if time.time()>config['deadline_unix']-3000:raise RuntimeError('Training reached evaluation reserve')
    started=time.perf_counter();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    actor=fresh_actor()
    # Baselines update the base LM only; their unused adapter is frozen.
    if mode!='interlat':
        for name,p in actor.named_parameters():p.requires_grad_(name.startswith('base_model.'))
    opt=torch.optim.AdamW([p for p in actor.parameters() if p.requires_grad],lr=1e-5,weight_decay=0)
    loader=DataLoader(train_samples,batch_size=2,shuffle=True,collate_fn=collate,
                       generator=torch.Generator().manual_seed(SEED))
    best=float('inf');history=[];step=0
    before=next(p for n,p in actor.named_parameters() if n=='base_model.model.layers.0.self_attn.q_proj.weight').detach().flatten()[:4096].cpu().clone()
    for epoch in range(EPOCHS):
        actor.train();opt.zero_grad(set_to_none=True)
        for micro,batch in enumerate(loader):
            t=time.perf_counter()
            with amp():out=actor(**batch) if mode=='interlat' else baseline_forward(actor,batch,mode)
            loss=out.loss;assert torch.isfinite(loss)
            (loss/ACCUM).backward()
            if (micro+1)%ACCUM==0 or micro+1==len(loader):
                if mode=='interlat' and step==0:
                    q=actor.base_model.model.layers[0].self_attn.q_proj.weight
                    assert q.grad is not None and q.grad.abs().max()>0
                    emit('backbone_gradient_verified',method=mode,max_abs_gradient=q.grad.abs().max().item(),autocast_cache_enabled=False)
                norm=torch.nn.utils.clip_grad_norm_(actor.parameters(),1.0);assert torch.isfinite(norm)
                opt.step();opt.zero_grad(set_to_none=True);step+=1
                rec=emit('train_step',method=mode,epoch=epoch+1,step=step,loss=loss.item(),
                    gradient_norm=float(norm),allocated_GiB=torch.cuda.memory_allocated()/2**30,
                    components=getattr(actor,'demo_loss_components',{}))
                history.append(rec)
            del out,loss,batch
        val=score(actor,mode,valid_samples)
        emit('validation',method=mode,epoch=epoch+1,ce=val)
        if val<best:
            best=val;actor.save_pretrained(EXP/'checkpoints'/mode)
            tokenizer.save_pretrained(EXP/'checkpoints'/mode)
            (EXP/'checkpoints'/mode/'selection.json').write_text(json.dumps({'epoch':epoch+1,'validation_ce':val}))
        if time.time()>config['deadline_unix']-3000:break
    after=next(p for n,p in actor.named_parameters() if n=='base_model.model.layers.0.self_attn.q_proj.weight').detach().flatten()[:4096].cpu()
    delta=(before-after).abs().max().item();assert delta>0
    timing={'method':mode,'seconds':time.perf_counter()-started,'steps':step,
             'epochs_completed':epoch+1,'best_validation_ce':best,'sampled_parameter_max_delta':delta,
             'peak_allocated_GiB':torch.cuda.max_memory_allocated()/2**30,
             'peak_reserved_GiB':torch.cuda.max_memory_reserved()/2**30}
    timings.append(timing);emit('training_complete',**timing)
    (ART/f'{mode}_training.json').write_text(json.dumps(history,indent=2))
    (ART/'training_summary.json').write_text(json.dumps(timings,indent=2))
    del actor,opt;gc.collect();torch.cuda.empty_cache()

started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
actor=fresh_actor(EXP/'checkpoints/interlat')
student=AutoModelForCausalLM.from_pretrained(ROOT/'models/Qwen2.5-0.5B',torch_dtype=torch.float32,attn_implementation='sdpa')
student.resize_token_embeddings(len(tokenizer),mean_resizing=False);student.config.use_cache=False
compressed=StudentOverTeacher(actor,tokenizer,student,K=K).to(DEVICE)
compressed.lambda_ce=compressed.lambda_kl=compressed.lambda_align=1.0
bridge_before={k:v.detach().cpu().clone() for k,v in compressed.h2e.state_dict().items()}
bos_before=compressed.lat_bos.detach().cpu().clone()
torch.save({'h2e':bridge_before,'lat_bos':bos_before,'K':K},EXP/'checkpoints/compression_initial_bridge.pt')
assert not any(p.requires_grad for p in actor.parameters())
optimizer=torch.optim.AdamW([p for p in compressed.parameters() if p.requires_grad],lr=5e-5,weight_decay=0)
loader=DataLoader(train_samples,batch_size=1,shuffle=True,collate_fn=collate,generator=torch.Generator().manual_seed(SEED))
history=[];best=float('inf');steps=0
for epoch in range(2):
    compressed.train();optimizer.zero_grad(set_to_none=True)
    for micro,batch in enumerate(loader):
        batch.pop('plans')
        with amp():out=compressed(**batch)
        loss=out.loss;assert torch.isfinite(loss)
        (loss/16).backward()
        if (micro+1)%16==0:
            norm=torch.nn.utils.clip_grad_norm_(compressed.student_lm.parameters(),1.0)
            assert torch.isfinite(norm);optimizer.step();optimizer.zero_grad(set_to_none=True);steps+=1
            history.append(emit('train_step',method='compression',epoch=epoch+1,step=steps,
                loss=loss.item(),gradient_norm=float(norm),components=compressed.last_metrics))
        del out,loss,batch
    val=score(compressed,'compressed',valid_samples)
    emit('validation',method='compression',epoch=epoch+1,loss=val)
    if val<best:
        best=val
        compressed.student_lm.save_pretrained(EXP/'checkpoints/compressed')
        tokenizer.save_pretrained(EXP/'checkpoints/compressed')
        torch.save({'h2e':compressed.h2e.state_dict(),'lat_bos':compressed.lat_bos.detach().cpu(),'K':K},EXP/'checkpoints/compressed/latent_bridge.pt')
    if time.time()>config['deadline_unix']-2400:break
timings.append({'method':'compression','seconds':time.perf_counter()-started,'steps':steps,
    'epochs_completed':epoch+1,'best_validation_loss':best,
    'peak_allocated_GiB':torch.cuda.max_memory_allocated()/2**30,
    'peak_reserved_GiB':torch.cuda.max_memory_reserved()/2**30})
(ART/'compression_training.json').write_text(json.dumps(history,indent=2))
(ART/'training_summary.json').write_text(json.dumps(timings,indent=2))
(EXP/'TRAINING_DONE').write_text(str(time.time()))
emit('all_training_complete',summary=timings)
