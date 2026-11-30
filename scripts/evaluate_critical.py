"""Matched real ALFWorld rollouts, without scorer/expert information in prompts."""
import ast
import collections
import gc
import json
import os
from pathlib import Path
import random
import re
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

ROOT=Path('/root/autodl-tmp/interlat-run')
REPO=ROOT/'Interlat'
EXP=ROOT/'experiments/20261130_critical_05b'
DATA=ROOT/'alfworld_data'
ART=EXP/'results'
LOG=EXP/'logs'
DEVICE='cuda:0'
MAX_LENGTH=4096
K=8
SEED=42
os.environ['ALFWORLD_DATA']=str(DATA)
sys.path[:0]=[str(REPO),str(REPO/'core_training'),str(ROOT)]
from environment_smoke import config as environment_config
from alfworld.agents.environment import get_environment
from core_training.hidden_model.custom_model import ModelWithInsertedHiddenState
from compression_training.compress import StudentOverTeacher
torch.set_num_threads(8)
torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
config=json.loads((EXP/'config.json').read_text())
tokenizer=AutoTokenizer.from_pretrained(ROOT/'artifacts/actor_checkpoint')
SOURCE_ROWS=json.loads((ROOT/'data/alfworld_sft_full.json').read_text())
INSTRUCTION=SOURCE_ROWS[0]['conversations'][0]['value']

def emit(event,**data):
    rec={'unix':time.time(),'event':event,**data}
    with (LOG/'evaluation_events.jsonl').open('a') as f:f.write(json.dumps(rec,ensure_ascii=False)+'\n')
    print(json.dumps(rec,ensure_ascii=False),flush=True)
    return rec

def amp():return torch.autocast('cuda',dtype=torch.bfloat16)

source=ast.parse((ROOT/'run_demo.py').read_text())
names=['make_sample','assemble','encoded_latent','generated_latent']
exec(compile(ast.fix_missing_locations(ast.Module(body=[n for n in source.body
    if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[])),str(ROOT/'run_demo.py'),'exec'))
source=ast.parse((ROOT/'train_critical.py').read_text())
exec(compile(ast.fix_missing_locations(ast.Module(body=[n for n in source.body
    if isinstance(n,ast.FunctionDef) and n.name=='fresh_actor'],type_ignores=[])),str(ROOT/'train_critical.py'),'exec'))

def clean_observation(text):
    at=text.find('You are in the middle')
    return text[at:] if at>=0 else text

def make_factory(split,selected=None):
    factory=get_environment('AlfredTWEnv')(environment_config(),train_eval=split)
    if selected is not None:factory.game_files=selected;factory.num_games=len(selected)
    return factory

selection={}
for split in ['eval_in_distribution','eval_out_of_distribution']:
    factory=make_factory(split)
    groups=collections.defaultdict(list)
    for path in sorted(factory.game_files):
        info=json.loads((Path(path).parent/'traj_data.json').read_text())
        groups[info['task_type']].append(path)
    rng=random.Random(SEED)
    for group in groups.values():rng.shuffle(group)
    chosen=[]
    while len(chosen)<12:
        for task_type in sorted(groups):
            if groups[task_type] and len(chosen)<12:chosen.append(groups[task_type].pop())
    selection[split]=chosen
(EXP/'environment_tasks.json').write_text(json.dumps({k:[str(Path(p).relative_to(DATA)) for p in v]
                                                   for k,v in selection.items()},indent=2))

task_records=[]
for split,paths in selection.items():
    env=make_factory(split,paths).init_env(batch_size=1)
    env.seed(SEED)
    for _ in paths:
        obs,info=env.reset()
        path=info['extra.gamefile'][0]
        task_records.append({'id':str(Path(path).relative_to(DATA)),'split':split,
                             'observation':clean_observation(obs[0]),'gamefile':path})
    env.close()
assert len({r['id'] for r in task_records})==24
(ART/'evaluation_tasks.json').write_text(json.dumps(task_records,ensure_ascii=False,indent=2))

while not (EXP/'TRAINING_DONE').exists():
    if time.time()>config['deadline_unix']-1800:raise RuntimeError('Training did not finish in evaluation budget')
    time.sleep(10)

# Generate the same public-information plan once for text and full-latent cases.
planner=AutoModelForCausalLM.from_pretrained(ROOT/'models/Qwen2.5-0.5B-Instruct',
    torch_dtype=torch.bfloat16,attn_implementation='sdpa').to(DEVICE).eval()
planner_tok=AutoTokenizer.from_pretrained(ROOT/'models/Qwen2.5-0.5B-Instruct')
source=ast.parse((REPO/'data_collection/alfworld_collection.py').read_text())
fn=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='infer_chain')
template=next(n.value.value for n in fn.body if isinstance(n,ast.Assign)
              and any(isinstance(t,ast.Name) and t.id=='ALFWORLD_TEMPLATE' for t in n.targets))
messages={}
for record in task_records:
    prompt='<|im_start|>user\n'+template.format(task=record['observation'])+'<|im_end|>\n<|im_start|>assistant\n'
    inputs=planner_tok(prompt,return_tensors='pt').to(DEVICE)
    torch.cuda.synchronize();started=time.perf_counter()
    with torch.no_grad():
        output=planner.generate(**inputs,max_new_tokens=128,do_sample=False,repetition_penalty=1.0,
            num_beams=1,output_hidden_states=True,return_dict_in_generate=True,
            pad_token_id=planner_tok.eos_token_id,eos_token_id=planner_tok.eos_token_id)
    torch.cuda.synchronize()
    plan=planner_tok.decode(output.sequences[0,inputs.input_ids.size(1):],skip_special_tokens=True)
    hidden=torch.stack([x[-1][0,-1] for x in output.hidden_states]).float().cpu()
    sample=make_sample({'id':record['id'],'conversations':[
        {'from':'human','value':INSTRUCTION},{'from':'gpt','value':'OK'},
        {'from':'human','value':record['observation']},{'from':'gpt','value':'Action: look'}]},
        {'plan':plan,'hidden_state':hidden.numpy()})
    messages[record['id']]={'plan':plan,'hidden':hidden,'sample':sample,
                           'planner_seconds':time.perf_counter()-started}
    emit('evaluation_plan',id=record['id'],latent_length=len(hidden),planner_seconds=messages[record['id']]['planner_seconds'])
(ART/'evaluation_communications.json').write_text(json.dumps({k:{'plan':v['plan'],'planner_seconds':v['planner_seconds'],'hidden_length':len(v['hidden'])} for k,v in messages.items()},ensure_ascii=False,indent=2))
short_records={}
for record in task_records:
    prompt='<|im_start|>user\n'+template.format(task=record['observation'])+'<|im_end|>\n<|im_start|>assistant\n'
    short_inputs=planner_tok(prompt,return_tensors='pt').to(DEVICE)
    torch.cuda.synchronize();short_started=time.perf_counter()
    with torch.no_grad():
        short_output=planner.generate(**short_inputs,max_new_tokens=K,do_sample=False,repetition_penalty=1.0,num_beams=1,output_hidden_states=True,return_dict_in_generate=True,pad_token_id=planner_tok.eos_token_id,eos_token_id=planner_tok.eos_token_id)
    torch.cuda.synchronize()
    seconds=time.perf_counter()-short_started
    h=torch.stack([x[-1][0,-1] for x in short_output.hidden_states]).float().cpu()
    message=messages[record['id']]
    error=(h-message['hidden'][:len(h)]).abs().max().item()
    assert len(h)==K and error<1e-5,(record['id'],len(h),error)
    message['planner_k8_seconds']=seconds
    short_records[record['id']]={'seconds':seconds,'hidden_length':len(h),'full_prefix_max_abs_error':error,'text':planner_tok.decode(short_output.sequences[0,short_inputs.input_ids.size(1):],skip_special_tokens=True)}
    emit('short_plan_prefix_verified',id=record['id'],seconds=seconds,max_error=error)
(ART/'evaluation_short_communications.json').write_text(json.dumps(short_records,ensure_ascii=False,indent=2))
del short_output,short_inputs,h

del planner,output,inputs;gc.collect();torch.cuda.empty_cache()

class StopAction(StoppingCriteria):
    def __call__(self,input_ids,scores,**kwargs):
        text=tokenizer.decode(input_ids[0],skip_special_tokens=True)
        return bool(re.search(r'Action\s*:\s*[^\n]+\n',text,re.IGNORECASE))

def parse_action(text,admissible):
    matches=re.findall(r'(?:^|\n)\s*(?:>\s*)?Action\s*:\s*([^\n]+)',text,re.IGNORECASE)
    if matches:action=matches[0].strip().strip('`').strip()
    elif text.strip() in admissible:action=text.strip()
    else:return 'invalid action',False,'missing_action_field'
    action=re.sub(r'^put\s+(.+?)\s+(?:in/on|into|in|on)\s+(.+)$',r'move \1 to \2',action)
    return action,action in admissible,None if action in admissible else 'inadmissible_action'

def input_embeddings(history,latent,plan_ids=None):
    first=INSTRUCTION+'\n'+history[0]['content']
    first+='\nNow, you are given a step-by-step plan to complete this task as follow: '
    prompt=[{'role':'system','content':'You are a helpful assistant.'},{'role':'user','content':first}]+history[1:]
    trimmed=0
    while True:
        ids=tokenizer.apply_chat_template(prompt,tokenize=True,add_generation_prompt=True)
        if len(ids)<=MAX_LENGTH or len(prompt)<=2:break
        del prompt[2:4];trimmed+=1
    prefix=tokenizer.apply_chat_template(prompt[:2],tokenize=True,add_generation_prompt=True)
    eot=tokenizer.convert_tokens_to_ids('<|im_end|>')
    pos=max(i for i,v in enumerate(prefix) if v==eot)
    ids=torch.tensor([ids],device=DEVICE)
    emb=actor.get_input_embeddings()(ids)
    if plan_ids is not None:latent=actor.get_input_embeddings()(torch.tensor(plan_ids,device=DEVICE))
    if latent is not None:
        weights=actor.get_input_embeddings().weight
        bop=tokenizer.convert_tokens_to_ids('<bop>');eop=tokenizer.convert_tokens_to_ids('<eop>')
        middle=torch.cat([weights[bop].view(1,-1),latent.to(weights.dtype),weights[eop].view(1,-1)]).unsqueeze(0)
        emb=torch.cat([emb[:,:pos],middle,emb[:,pos:]],dim=1)
    return emb,torch.ones(emb.shape[:2],device=DEVICE,dtype=torch.long),trimmed

variants=['no_cot','cot_full','interlat_full','compressed_after','interlat_no_comm','latent_truncated_k8']
all_results=json.loads((ART/'episodes.json').read_text()) if (ART/'episodes.json').exists() else []
for variant in variants:
    previous=[r for r in all_results if r['variant']==variant]
    if len(previous)==len(task_records):
        emit('variant_reused',variant=variant,episodes=len(previous))
        continue
    completed_ids={r['task_id'] for r in previous}
    started=time.perf_counter();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    if time.time()>config['deadline_unix']-300:raise RuntimeError('Evaluation budget reached')
    compressed=None
    if variant!='random_admissible':
        actor=fresh_actor(EXP/'checkpoints'/('no_cot' if variant=='no_cot' else 'cot_full' if variant=='cot_full' else 'interlat')).eval()
    if variant.startswith('compressed'):
        p=EXP/'checkpoints/compressed' if variant=='compressed_after' else ROOT/'models/Qwen2.5-0.5B'
        student=AutoModelForCausalLM.from_pretrained(p,torch_dtype=torch.float32,attn_implementation='sdpa')
        student.resize_token_embeddings(len(tokenizer),mean_resizing=False);student.config.use_cache=False
        compressed=StudentOverTeacher(actor,tokenizer,student,K=K).to(DEVICE)
        bridge=torch.load(EXP/('checkpoints/compressed/latent_bridge.pt' if variant=='compressed_after'
                              else 'checkpoints/compression_initial_bridge.pt'),map_location=DEVICE,weights_only=True)
        compressed.h2e.load_state_dict(bridge['h2e']);compressed.lat_bos.data.copy_(bridge['lat_bos'])
        compressed.eval()
    results=list(previous)
    for split,paths in selection.items():
        env=make_factory(split,paths).init_env(batch_size=1)
        env.seed(SEED)
        rng=random.Random(SEED)
        for episode in range(len(paths)):
            obs,info=env.reset();path=info['extra.gamefile'][0]
            task_id=str(Path(path).relative_to(DATA));message=messages[task_id]
            if task_id in completed_ids:continue
            history=[{'role':'user','content':clean_observation(obs[0])}]
            latent=None;plan_ids=None;communication_seconds=0.0
            if variant=='cot_full':plan_ids=tokenizer.encode(message['plan'],add_special_tokens=False)
            if variant=='interlat_full':
                with torch.no_grad(),amp():latent=encoded_latent(message['sample'])
            if variant=='latent_truncated_k8':
                short={**message['sample'],'prepended_hidden_states':message['sample']['prepended_hidden_states'][:K]}
                with torch.no_grad(),amp():latent=encoded_latent(short)
            if variant=='interlat_cross_task':
                index=next(i for i,r in enumerate(task_records) if r['id']==task_id)
                mismatch=messages[task_records[(index+7)%len(task_records)]['id']]
                with torch.no_grad(),amp():latent=encoded_latent(mismatch['sample'])
            if compressed is not None:
                torch.cuda.synchronize();t=time.perf_counter()
                with torch.no_grad(),amp():latent=generated_latent(compressed,message['sample'])
                torch.cuda.synchronize();communication_seconds=time.perf_counter()-t
            elif latent is not None or plan_ids is not None:communication_seconds=message['planner_k8_seconds'] if variant=='latent_truncated_k8' else message['planner_seconds']
            ep_started=time.perf_counter();trace=[];success=False;valid_actions=0;generated_tokens=0
            failure='step_limit';total_trimmed=0
            for step in range(20):
                admissible=info['admissible_commands'][0]
                if variant=='random_admissible':text='';action=rng.choice(admissible);valid=True;reason=None;seconds=0
                else:
                    torch.cuda.synchronize();t=time.perf_counter()
                    with torch.no_grad(),amp():
                        emb,mask,trimmed=input_embeddings(history,latent,plan_ids)
                        ids=actor.base_model.generate(inputs_embeds=emb,attention_mask=mask,
                            max_new_tokens=96,do_sample=False,repetition_penalty=1.0,num_beams=1,use_cache=True,
                            stopping_criteria=StoppingCriteriaList([StopAction()]),
                            pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
                    torch.cuda.synchronize();seconds=time.perf_counter()-t
                    text=tokenizer.decode(ids[0],skip_special_tokens=True);generated_tokens+=ids.shape[1]
                    action,valid,reason=parse_action(text,admissible);total_trimmed+=trimmed
                valid_actions+=int(valid)
                try:
                    observations,reward,done,next_info=env.step([action])
                except Exception as exc:
                    trace.append({'step':step+1,'text':text,'action':action,'exception':repr(exc)})
                    failure='environment_exception';break
                trace.append({'step':step+1,'observation':history[-1]['content'],'generated_text':text,
                              'action':action,'valid':valid,'parse_failure':reason,
                              'response':observations[0],'reward':float(reward[0]),
                              'won':bool(next_info.get('won',[False])[0]),'generation_seconds':seconds})
                history += [{'role':'assistant','content':text or 'Action: '+action},
                            {'role':'user','content':'Observation: '+observations[0]}]
                info=next_info
                if bool(info.get('won',[False])[0]):success=True;failure=None;break
                if bool(done[0]):failure='environment_done_without_success';break
                if time.time()>config['deadline_unix']-180:raise RuntimeError('Hard wall-clock budget reached')
            result={'variant':variant,'split':split,'task_id':task_id,'success':int(success),
                    'steps':len(trace),'valid_actions':valid_actions,'action_validity':valid_actions/max(1,len(trace)),
                    'actor_rollout_seconds':time.perf_counter()-ep_started,
                    'communication_seconds':communication_seconds,'generated_tokens':int(generated_tokens),
                    'communication_length':len(plan_ids) if plan_ids is not None else len(latent) if latent is not None else 0,
                    'communication_bytes':len(message['plan'].encode()) if plan_ids is not None else latent.numel()*latent.element_size() if latent is not None else 0,
                    'failure':failure,'trimmed_history_pairs':total_trimmed}
            results.append(result);all_results.append(result)
            trace_id=f'{variant}_{split}_{episode:02d}.json'
            (EXP/'traces'/trace_id).write_text(json.dumps({'result':result,'steps':trace},ensure_ascii=False,indent=2))
            emit('episode_complete',**result)
            (ART/'episodes.json').write_text(json.dumps(all_results,indent=2))
        env.close()
    aggregate={'variant':variant,'seconds':time.perf_counter()-started,
        'peak_allocated_GiB':torch.cuda.max_memory_allocated()/2**30,
        'peak_reserved_GiB':torch.cuda.max_memory_reserved()/2**30,'splits':{}}
    assert len(results)==24 and len({r['task_id'] for r in results})==24
    for split in selection:
        group=[r for r in results if r['split']==split]
        aggregate['splits'][split]={'tasks':len(group),'successes':sum(r['success'] for r in group),
            'success_rate':float(np.mean([r['success'] for r in group])),
            'mean_steps':float(np.mean([r['steps'] for r in group])),
            'action_validity':sum(r['valid_actions'] for r in group)/max(1,sum(r['steps'] for r in group)),
            'mean_actor_seconds':float(np.mean([r['actor_rollout_seconds'] for r in group])),
            'mean_communication_seconds':float(np.mean([r['communication_seconds'] for r in group]))}
    (ART/f'{variant}_summary.json').write_text(json.dumps(aggregate,indent=2))
    emit('variant_complete',**aggregate)
    if variant!='random_admissible':del actor
    if compressed is not None:del compressed,student,latent
    gc.collect();torch.cuda.empty_cache()
(EXP/'EVALUATION_DONE').write_text(str(time.time()))
emit('all_evaluation_complete',episodes=len(all_results))
