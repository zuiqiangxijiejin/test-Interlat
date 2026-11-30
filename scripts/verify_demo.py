"""Independent checkpoint reload and causal hidden-state alignment checks."""
import ast
import contextlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_from_disk

ROOT=Path('/root/autodl-tmp/interlat-run')
REPO=ROOT/'Interlat'
ART=ROOT/'artifacts'
sys.path[:0]=[str(REPO),str(REPO/'core_training')]
from core_training.hidden_model.custom_model import ModelWithInsertedHiddenState
DEVICE='cuda:0'
MAX_LENGTH=4096
torch.set_num_threads(8)
tokenizer=AutoTokenizer.from_pretrained(ART/'actor_checkpoint')

def amp(): return torch.autocast('cuda',dtype=torch.bfloat16)

source=ast.parse((ROOT/'run_demo.py').read_text())
functions=ast.Module(body=[n for n in source.body if isinstance(n,ast.FunctionDef)
    and n.name in ['make_sample','assemble','encoded_latent']],type_ignores=[])
exec(compile(ast.fix_missing_locations(functions),str(ROOT/'run_demo.py'),'exec'))

rows=json.loads((ROOT/'data/demo_40.json').read_text())
hidden={str(x['task_id']):x for x in load_from_disk(str(ROOT/'data/hidden_40/hf_dataset'))}
expected=json.loads((ART/'full_latent_evaluation.json').read_text())
base=AutoModelForCausalLM.from_pretrained(ART/'actor_checkpoint',torch_dtype=torch.float32,
                                      attn_implementation='sdpa').to(DEVICE)
actor=ModelWithInsertedHiddenState(base,128,896,prepended_input_dim=896).to(DEVICE)
actor.tokenizer=tokenizer
states=torch.load(ART/'actor_checkpoint/hidden_mha_state.pt',map_location=DEVICE,weights_only=True)
for name in ['hidden_mha','pre_ln','post_ln','adaptive_proj']:
    getattr(actor,name).load_state_dict(states[name])
actor.eval()
records=[]
for ref in expected:
    row=next(r for r in rows if str(r['id'])==ref['id'])
    s=make_sample(row,hidden[ref['id']])
    with torch.no_grad(),amp():
        latent=encoded_latent(s)
        emb,mask,labels=assemble(s,latent)
        out=actor.base_model(inputs_embeds=emb,attention_mask=mask,labels=labels,use_cache=False)
        ce=out.loss.item()
        emb,mask,_=assemble(s,latent,prefix=True)
        ids=actor.base_model.generate(inputs_embeds=emb,attention_mask=mask,max_new_tokens=64,
            do_sample=False,use_cache=True,pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id)
        text=tokenizer.decode(ids[0],skip_special_tokens=True)
    assert abs(ce-ref['ce'])<1e-6
    assert text==ref['generated_text']
    records.append({'id':ref['id'],'ce_absolute_error':abs(ce-ref['ce']),
                    'generated_text_exact_match':True})

(ART/'actor_reload_verification.json').write_text(json.dumps(records,indent=2))
del actor,base,states,out
torch.cuda.empty_cache()
# A direct replay checks that saved states correspond to positions immediately
# preceding each generated token, including the very first generation step.
sender=AutoModelForCausalLM.from_pretrained(ROOT/'models/Qwen2.5-0.5B-Instruct',
    torch_dtype=torch.bfloat16,attn_implementation='sdpa').to(DEVICE).eval()
sender_tok=AutoTokenizer.from_pretrained(ROOT/'models/Qwen2.5-0.5B-Instruct')
first=rows[0]
task=first['conversations'][2]['value']
collector_ast=ast.parse((REPO/'data_collection/alfworld_collection.py').read_text())
fn=next(n for n in collector_ast.body if isinstance(n,ast.FunctionDef) and n.name=='infer_chain')
template=next(n.value.value for n in fn.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ALFWORLD_TEMPLATE' for t in n.targets))
prompt=template.format(task=task)
prompt='<|im_start|>user\n'+prompt+'<|im_end|>\n<|im_start|>assistant\n'
inputs=sender_tok(prompt,return_tensors='pt').to(DEVICE)
with torch.no_grad():
    generated=sender.generate(**inputs,max_new_tokens=128,do_sample=False,repetition_penalty=1.0,num_beams=1,
        output_hidden_states=True,return_dict_in_generate=True,
        pad_token_id=sender_tok.eos_token_id,eos_token_id=sender_tok.eos_token_id)
    replay=torch.stack([x[-1][0,-1,:] for x in generated.hidden_states])
stored=torch.tensor(np.array(hidden[str(first['id'])]['hidden_state']),device=DEVICE,dtype=torch.float32)
assert replay.shape==stored.shape
max_error=(replay.float()-stored).abs().max().item()
print('REPLAY_MAX_ERROR',max_error,flush=True)
print('PLAN_MATCH',sender_tok.decode(generated.sequences[0,inputs.input_ids.size(1):],skip_special_tokens=True)==hidden[str(first['id'])]['plan'],flush=True)
print('REPLAY_PLAN',repr(sender_tok.decode(generated.sequences[0,inputs.input_ids.size(1):],skip_special_tokens=True)[:300]),flush=True)
print('FIRST_VECTOR_MAX_ERROR',(replay[0].float()-stored[0]).abs().max().item(),flush=True)
assert torch.allclose(replay.float(),stored,atol=0,rtol=0)
checks={'actor_reload':records,'hidden_replay':{'id':str(first['id']),
    'shape':list(stored.shape),'max_abs_error':max_error,'first_step_included':True}}
(ART/'independent_verification.json').write_text(json.dumps(checks,indent=2))
print(json.dumps(checks),flush=True)
