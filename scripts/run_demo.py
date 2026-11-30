"""Small CUDA demonstration using Interlat's original model implementations."""
import argparse
import contextlib
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import psutil
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_from_disk

ROOT = Path('/root/autodl-tmp/interlat-run')
REPO = ROOT / 'Interlat'
sys.path[:0] = [str(REPO), str(REPO / 'core_training')]
from core_training.hidden_model.custom_model import ModelWithInsertedHiddenState
from compression_training.compress import StudentOverTeacher

ART = ROOT / 'artifacts'
ART.mkdir(exist_ok=True)
LOG = ROOT / 'logs'
DEVICE = 'cuda:0'
SEED = 42
MAX_LENGTH = 4096
K = 8
torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(8)
assert torch.cuda.is_available(), 'CUDA is required for this demonstration'
SUMMARY = {'seed': SEED, 'device': DEVICE, 'gpu': torch.cuda.get_device_name(0),
           'torch': torch.__version__, 'cuda': torch.version.cuda,
           'max_length': MAX_LENGTH, 'K': K, 'stages': [], 'checks': {}}


def emit(event, **data):
    record = {'time_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'event': event, **data}
    with (LOG / 'events.jsonl').open('a') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')
    print(json.dumps(record, ensure_ascii=False), flush=True)
    return record


@contextlib.contextmanager
def stage(name):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    emit('stage_start', stage=name)
    yield
    torch.cuda.synchronize()
    result = {'name': name, 'seconds': time.perf_counter() - started,
              'peak_allocated_GiB': torch.cuda.max_memory_allocated() / 2**30,
              'peak_reserved_GiB': torch.cuda.max_memory_reserved() / 2**30,
              'host_rss_GiB': psutil.Process().memory_info().rss / 2**30}
    SUMMARY['stages'].append(result)
    (ART / 'summary.json').write_text(json.dumps(SUMMARY, indent=2))
    emit('stage_end', **result)


def amp():
    return torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False)


tokenizer = AutoTokenizer.from_pretrained(ROOT / 'models/Qwen2.5-0.5B-Instruct')
tokenizer.add_special_tokens({'additional_special_tokens': ['<FIRST_HUMAN_END>', '<bop>', '<eop>']})
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = 'right'
tokenizer.save_pretrained(ART / 'tokenizer')


def make_sample(row, hidden):
    original = row['conversations']
    text = original[0]['value'] + '\n' + original[2]['value']
    text += '\nNow, you are given a step-by-step plan to complete this task as follow: '
    messages = [{'role': 'system', 'content': 'You are a helpful assistant.'},
                {'role': 'user', 'content': text}]
    messages += [{'role': 'assistant' if t['from'] == 'gpt' else 'user', 'content': t['value']}
                 for t in original[3:]]
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    full_length = len(ids)
    labels = [-100] * len(ids)
    for i, message in enumerate(messages):
        if message['role'] == 'assistant':
            begin = len(tokenizer.apply_chat_template(messages[:i], tokenize=True, add_generation_prompt=True))
            end = len(tokenizer.apply_chat_template(messages[:i+1], tokenize=True, add_generation_prompt=False))
            labels[begin:end] = ids[begin:end]
    prefix = tokenizer.apply_chat_template(messages[:2], tokenize=True, add_generation_prompt=True)
    eot = tokenizer.convert_tokens_to_ids('<|im_end|>')
    pos = max(i for i, v in enumerate(prefix) if v == eot)
    ids, labels = ids[:MAX_LENGTH], labels[:MAX_LENGTH]
    assert pos < len(ids) and any(v != -100 for v in labels)
    return {'id': str(row['id']), 'input_ids': torch.tensor(ids),
            'labels': torch.tensor(labels), 'human_end_positions': pos,
            'plan': tokenizer.encode(hidden['plan'], add_special_tokens=False),
            'prepended_hidden_states': torch.tensor(np.array(hidden['hidden_state']), dtype=torch.float32),
            'prefix_ids': torch.tensor(prefix), 'source_length': full_length,
            'truncated': full_length > MAX_LENGTH, 'task': original[2]['value']}


def collate(samples):
    ids = torch.nn.utils.rnn.pad_sequence([s['input_ids'] for s in samples], batch_first=True,
                                        padding_value=tokenizer.pad_token_id)
    labels = torch.nn.utils.rnn.pad_sequence([s['labels'] for s in samples], batch_first=True, padding_value=-100)
    mask = torch.zeros_like(ids)
    for b, s in enumerate(samples):
        mask[b, :len(s['input_ids'])] = 1
    return {'input_ids': ids.to(DEVICE), 'labels': labels.to(DEVICE), 'attention_mask': mask.to(DEVICE),
            'human_end_positions': torch.tensor([s['human_end_positions'] for s in samples], device=DEVICE),
            'plans': [s['plan'] for s in samples],
            'prepended_hidden_states': [s['prepended_hidden_states'].to(DEVICE) for s in samples]}


with stage('validate_hidden_states'):
    hidden_dir = ROOT / 'data/hidden_40'
    candidates = [hidden_dir / 'hf_dataset', hidden_dir]
    ds = next(load_from_disk(str(p)) for p in candidates if (p / 'dataset_info.json').exists())
    hidden_by_id = {str(r['task_id']): r for r in ds}
    rows = json.loads((ROOT / 'data/demo_40.json').read_text())
    assert len(ds) == len(rows) == 40
    samples = [make_sample(row, hidden_by_id[str(row['id'])]) for row in rows]
    checks = []
    for s in samples:
        h = s['prepended_hidden_states']
        assert h.ndim == 2 and h.shape[1] == 896 and 0 < h.shape[0] <= 128
        assert torch.isfinite(h).all() and h.std() > 0
        checks.append({'id': s['id'], 'latent_length': h.shape[0], 'hidden_dim': h.shape[1],
                       'hidden_mean': h.mean().item(), 'hidden_std': h.std().item(),
                       'sequence_length': len(s['input_ids']), 'source_length': s['source_length'],
                       'supervised_tokens': int((s['labels'] != -100).sum()), 'truncated': s['truncated']})
    (ART / 'data_checks.json').write_text(json.dumps(checks, indent=2))
    train_samples, validation_samples, test_samples = samples[:32], samples[32:36], samples[36:]
    (ART / 'splits.json').write_text(json.dumps({k: [s['id'] for s in v] for k, v in
        [('train', train_samples), ('validation', validation_samples), ('test', test_samples)]}, indent=2))
    SUMMARY['checks']['hidden_finite_nonconstant_correct_shape'] = True
    SUMMARY['samples'] = {'train': 32, 'validation': 4, 'test': 4,
                          'truncated': sum(s['truncated'] for s in samples)}


def load_base(path):
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32, attn_implementation='sdpa')
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    model.config.use_cache = False
    return model.to(DEVICE)


base = load_base(ROOT / 'models/Qwen2.5-0.5B')
actor = ModelWithInsertedHiddenState(base, prepended_length=128, hidden_size=896,
                                  prepended_input_dim=896).to(DEVICE)
actor.tokenizer = tokenizer


def parameter_sample(model, needle):
    name, param = next((n, p) for n, p in model.named_parameters() if needle in n)
    return name, param.detach().flatten()[:4096].float().cpu().clone()


def train_loop(model, name, epochs, batch_size, lr, compression=False):
    loader = DataLoader(train_samples, batch_size=batch_size, shuffle=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(SEED))
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=0.0)
    needle = 'h2e.1.weight' if compression else 'hidden_mha.in_proj_weight'
    param_name, before = parameter_sample(model, needle)
    records = []
    step = 0
    for epoch in range(epochs):
        model.train()
        for batch in loader:
            if compression:
                batch.pop('plans')
            started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with amp():
                output = model(**batch)
                loss = output.loss
            if not torch.isfinite(loss):
                raise RuntimeError(f'{name} nonfinite loss at {step}')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            assert torch.isfinite(norm) and norm > 0
            optimizer.step()
            torch.cuda.synchronize()
            step += 1
            metrics = dict(model.last_metrics if compression else getattr(model, 'demo_loss_components', {}))
            record = emit('train_step', stage=name, epoch=epoch+1, step=step, loss=loss.item(),
                          gradient_norm=float(norm), seconds=time.perf_counter()-started,
                          allocated_GiB=torch.cuda.memory_allocated()/2**30,
                          reserved_GiB=torch.cuda.memory_reserved()/2**30, **{'components': metrics})
            records.append(record)
            del output, loss, batch
    _, after = parameter_sample(model, needle)
    delta = (after - before).abs()
    assert delta.max() > 0, f'{param_name} did not change'
    SUMMARY['checks'][name + '_parameter_updated'] = {'name': param_name,
        'sampled_elements': before.numel(), 'max_abs_delta': delta.max().item(),
        'mean_abs_delta': delta.mean().item()}
    (ART / (name + '_training.json')).write_text(json.dumps(records, indent=2))
    with (ART / (name + '_training.csv')).open('w', newline='') as f:
        fields = ['epoch', 'step', 'loss', 'gradient_norm', 'seconds', 'allocated_GiB', 'reserved_GiB']
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    del optimizer, parameters
    gc.collect()


def assemble(sample, latent, prefix=False):
    ids = (sample['prefix_ids'] if prefix else sample['input_ids']).unsqueeze(0).to(DEVICE)
    labels = None if prefix else sample['labels'].unsqueeze(0).to(DEVICE)
    embeddings = actor.get_input_embeddings()(ids)
    if latent is None:
        return embeddings, torch.ones(embeddings.shape[:2], device=DEVICE, dtype=torch.long), labels
    pos = sample['human_end_positions']
    embedding = actor.get_input_embeddings().weight
    boundary_ids = [tokenizer.convert_tokens_to_ids(x) for x in ['<bop>', '<eop>']]
    middle = torch.cat([embedding[boundary_ids[0]].view(1,-1), latent.to(embedding.dtype),
                        embedding[boundary_ids[1]].view(1,-1)], dim=0).unsqueeze(0)
    embeddings = torch.cat([embeddings[:,:pos], middle, embeddings[:,pos:]], dim=1)
    if labels is not None:
        ignored = torch.full((1,middle.shape[1]),-100,device=DEVICE,dtype=torch.long)
        labels = torch.cat([labels[:,:pos],ignored,labels[:,pos:]],dim=1)
    return embeddings, torch.ones(embeddings.shape[:2],device=DEVICE,dtype=torch.long), labels


@torch.no_grad()
def encoded_latent(sample):
    return actor.process_hidden_states(sample['prepended_hidden_states'].to(DEVICE))


@torch.no_grad()
def generated_latent(model, sample):
    pos = sample['human_end_positions']
    require = tokenizer('Please generate a plan to solve this task: ',return_tensors='pt').input_ids.to(DEVICE)
    ctx = torch.cat([require,sample['prefix_ids'][:pos].unsqueeze(0).to(DEVICE)],dim=1)
    out = model.student_lm.model(input_ids=ctx,use_cache=True,return_dict=True)
    cache = out.past_key_values
    length = ctx.size(1)
    inp = model.lat_bos.view(1,1,-1)
    z = []
    for _ in range(K):
        out = model.student_lm.model(inputs_embeds=inp,past_key_values=cache,
            attention_mask=torch.ones((1,length+1),device=DEVICE,dtype=torch.long),
            position_ids=torch.tensor([[length]],device=DEVICE),use_cache=True,return_dict=True)
        h = out.last_hidden_state[:,-1,:]
        z.append(h.squeeze(0)); cache=out.past_key_values; length+=1
        inp=model.h2e(h).view(1,1,-1)
    return model.process_hidden_state(torch.stack(z))


@torch.no_grad()
def evaluate(name, compression_model=None, include_generation=False):
    actor.eval()
    if compression_model is not None:
        compression_model.eval()
    records = []
    for sample in test_samples:
        started = time.perf_counter()
        with amp():
            latent = (None if name == 'no_comm' else generated_latent(compression_model,sample)
                      if compression_model is not None else encoded_latent(sample))
            emb,mask,labels=assemble(sample,latent)
            out=actor.base_model(inputs_embeds=emb,attention_mask=mask,labels=labels,use_cache=False)
            ce=out.loss.item()
            pred=out.logits[:,:-1].argmax(-1)
            valid=labels[:,1:]!=-100
            accuracy=((pred==labels[:,1:])&valid).sum().item()/valid.sum().item()
            del out
            text=None
            if include_generation:
                emb,mask,_=assemble(sample,latent,prefix=True)
                result=actor.base_model.generate(inputs_embeds=emb,attention_mask=mask,
                    max_new_tokens=64,do_sample=False,use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
                text=tokenizer.decode(result[0],skip_special_tokens=True)
        record={'id':sample['id'],'variant':name,'ce':ce,'token_accuracy':accuracy,
                'latent_length':0 if latent is None else latent.shape[0],
                'seconds':time.perf_counter()-started,'generated_text':text,
                'task':sample['task'],'reference_first_response':next(r for r in rows if str(r['id'])==sample['id'])['conversations'][3]['value']}
        records.append(record)
        emit('evaluation',**record)
    (ART/(name+'_evaluation.json')).write_text(json.dumps(records,ensure_ascii=False,indent=2))
    return sum(x['ce'] for x in records)/len(records)


with stage('communication_training'):
    train_loop(actor,'communication',epochs=2,batch_size=2,lr=1e-5)
    actor.save_pretrained(ART/'actor_checkpoint')
    tokenizer.save_pretrained(ART/'actor_checkpoint')

with stage('communication_evaluation'):
    SUMMARY['full_latent_test_ce']=evaluate('full_latent',include_generation=True)
    SUMMARY['no_comm_test_ce']=evaluate('no_comm',include_generation=True)

with stage('compression_initialization'):
    student=load_base(ROOT/'models/Qwen2.5-0.5B')
    compressed=StudentOverTeacher(actor,tokenizer,student,K=K).to(DEVICE)
    compressed.lambda_ce=compressed.lambda_kl=compressed.lambda_align=1.0
    assert sum(p.numel() for p in actor.parameters() if p.requires_grad)==0
    SUMMARY['checks']['actor_frozen_during_compression']=True
    SUMMARY['compression_before_ce']=evaluate('compressed_before',compressed)

with stage('compression_training'):
    train_loop(compressed,'compression',epochs=1,batch_size=1,lr=5e-5,compression=True)
    compressed.student_lm.save_pretrained(ART/'sender_checkpoint')
    tokenizer.save_pretrained(ART/'sender_checkpoint')
    torch.save({'h2e':compressed.h2e.state_dict(),'lat_bos':compressed.lat_bos.detach().cpu(),
                'K':K},ART/'sender_checkpoint/latent_bridge.pt')

with stage('compression_evaluation'):
    SUMMARY['compression_after_ce']=evaluate('compressed_after',compressed,include_generation=True)

with stage('checkpoint_reload_verification'):
    sample=test_samples[0]
    compressed.eval()
    with torch.no_grad(),amp():
        before=generated_latent(compressed,sample).float().cpu()
    original_student=compressed.student_lm
    compressed.student_lm=load_base(ART/'sender_checkpoint')
    saved=torch.load(ART/'sender_checkpoint/latent_bridge.pt',map_location=DEVICE,weights_only=True)
    compressed.h2e.load_state_dict(saved['h2e'])
    compressed.lat_bos.data.copy_(saved['lat_bos'])
    compressed.eval()
    with torch.no_grad(),amp():
        after=generated_latent(compressed,sample).float().cpu()
    error=(before-after).abs().max().item()
    assert torch.allclose(before,after,atol=1e-4,rtol=1e-4)
    SUMMARY['checks']['sender_reload_latent_max_abs_error']=error
    del original_student

SUMMARY['status']='completed'
SUMMARY['scope']='40-trajectory flow demonstration; offline held-out teacher-forced metrics and generated responses; not paper benchmark reproduction'
(ART/'summary.json').write_text(json.dumps(SUMMARY,indent=2))
subprocess.run([sys.executable,'-m','pip','freeze'],stdout=(ART/'requirements-frozen.txt').open('w'),check=True)
emit('demo_complete',summary=SUMMARY)
