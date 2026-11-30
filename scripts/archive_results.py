"""Validate raw experiment records, then package code/logs without model weights."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import zipfile
import time
import torch
from safetensors import safe_open

ROOT=Path('/root/autodl-tmp/interlat-run')
EXP=ROOT/'experiments/20261130_critical_05b'
REPO=ROOT/'Interlat'
assert (EXP/'EVALUATION_DONE').exists(), 'Environment evaluation is not complete'
episodes=json.loads((EXP/'results/episodes.json').read_text())
configuration=json.loads((EXP/'config.json').read_text())
seen_count=configuration['seen_tasks']
unseen_count=configuration['unseen_tasks']
task_count=seen_count+unseen_count
variants=sorted({r['variant'] for r in episodes})
expected_variants=configuration['evaluation_variants']
assert set(variants)==set(expected_variants) and len(episodes)==len(expected_variants)*task_count
traces={}
for path in (EXP/'traces').glob('*.json'):
    record=json.loads(path.read_text())
    key=(record['result']['variant'],record['result']['task_id'])
    assert key not in traces, 'Duplicate episode trace'
    traces[key]=record
assert len(traces)==len(episodes)
reference=None
for variant in variants:
    rows=[r for r in episodes if r['variant']==variant]
    keys={r['task_id'] for r in rows}
    assert len(rows)==len(keys)==task_count
    assert sum(r['split']=='eval_in_distribution' for r in rows)==seen_count
    assert sum(r['split']=='eval_out_of_distribution' for r in rows)==unseen_count
    if reference is None:reference=keys
    assert keys==reference,'Unmatched evaluation tasks'
    for r in rows:
        assert r['success'] in (0,1) and 1<=r['steps']<=20
        assert 0<=r['valid_actions']<=r['steps']
        assert math.isfinite(r['actor_rollout_seconds'])
        trace=traces[(variant,r['task_id'])]
        assert trace['result']==r and len(trace['steps'])==r['steps']
        assert bool(r['success'])==any(step.get('won',False) for step in trace['steps'])
    summary=json.loads((EXP/f'results/{variant}_summary.json').read_text())
    assert sum(x['tasks'] for x in summary['splits'].values())==task_count
    summary['total_actor_rollout_seconds']=sum(r['actor_rollout_seconds'] for r in rows)
    summary['total_communication_seconds']=sum(r['communication_seconds'] for r in rows)
    summary['seconds_definition']='Wall time of the last process phase for this variant; may exclude episodes completed before resume. Per-episode timers cover every retained episode.'
    (EXP/f'results/{variant}_summary.json').write_text(json.dumps(summary,indent=2))

for line in (EXP/'logs/training_events.jsonl').read_text().splitlines():
    r=json.loads(line)
    if r['event']=='train_step':
        assert math.isfinite(r['loss']) and math.isfinite(r['gradient_norm'])

timings=json.loads((EXP/'results/training_summary.json').read_text())
assert {x['method'] for x in timings}=={'no_cot','cot_full','interlat','compression'}
for x in timings:
    assert x['steps']>0 and x['peak_allocated_GiB']>0

parameter_checks=[]
key='model.layers.0.self_attn.q_proj.weight'
with safe_open(ROOT/'models/Qwen2.5-0.5B/model.safetensors',framework='pt',device='cpu') as source:
    original=source.get_tensor(key).float()
for name in ['no_cot','cot_full','interlat','compressed']:
    with safe_open(EXP/'checkpoints'/name/'model.safetensors',framework='pt',device='cpu') as checkpoint:
        value=checkpoint.get_tensor(key).float()
        assert torch.isfinite(value).all()
        delta=(value-original).abs().max().item()
        assert delta>0, f'{name}: backbone did not update'
        parameter_checks.append({'model':name,'parameter':key,'max_abs_delta':delta})
(EXP/'results/backbone_parameter_checks.json').write_text(json.dumps(parameter_checks,indent=2))

manifest=[]
for p in sorted((EXP/'checkpoints').rglob('*')):
    if p.is_file() and p.suffix in ('.safetensors','.pt'):
        digest=hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda:f.read(2**23),b''):digest.update(chunk)
        manifest.append({'path':str(p.relative_to(EXP)),'bytes':p.stat().st_size,'sha256':digest.hexdigest(),
                         'storage':'server only; excluded from GitHub at user request'})
(EXP/'results/checkpoint_manifest.json').write_text(json.dumps(manifest,indent=2))
validation={'status':'passed','matched_variants':len(variants),'episodes':len(episodes),
            'tasks_per_variant':task_count,'max_steps':20,'training_losses_finite':True,
            'training_gradients_finite':True,'cuda_training_verified':True,
            'models':'Qwen2.5-0.5B backbone in all LLM conditions',
            'scope':f'reduced-scale, single seed; 512 training, 64 validation, {seen_count} seen + {unseen_count} unseen',
            'excluded':'Model weights are retained on the server and not uploaded.'}
validation['scope_of_validation']='Record integrity, CUDA training, finite gradients, updated backbone parameters and matched evaluation tasks; not a claim of performance superiority.'
(EXP/'results/record_validation.json').write_text(json.dumps(validation,indent=2))
configuration.update({'status':'completed','completed_unix':time.time()})
(EXP/'config.json').write_text(json.dumps(configuration,indent=2))
with (EXP/'requirements-frozen.txt').open('w') as out:
    subprocess.run([str(ROOT/'venv/bin/python'),'-m','pip','freeze'],stdout=out,check=True)
patch=subprocess.run(['git','diff','--binary'],cwd=REPO,text=True,capture_output=True,check=True).stdout
(EXP/'source_changes.patch').write_text(patch)
(EXP/'upstream_commit.txt').write_text(subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True))

target=ROOT/'verified_results_no_weights.zip'
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
    tracked=subprocess.check_output(['git','ls-files'],cwd=REPO,text=True).splitlines()
    for name in tracked:
        path=REPO/name
        if path.is_file():z.write(path,'source/'+name)
    for name in ['run_demo.py','prepare_demo.py','verify_demo.py','train_critical.py',
                 'evaluate_critical.py','environment_smoke.py','prepare_alfworld.py','archive_results.py',
                 'scorer_control.py','grammar_control.py']:
        path=ROOT/name
        if path.exists():z.write(path,'scripts/'+name)
    for p in EXP.rglob('*'):
        if not p.is_file() or 'checkpoints' in p.parts:continue
        if 'data' in p.relative_to(EXP).parts and p.name!='trajectories_576.json':continue
        z.write(p,'experiments/20261130_critical_05b/'+str(p.relative_to(EXP)))
    for p in (ROOT/'artifacts').glob('*.json'):z.write(p,'demo40/results/'+p.name)
    for p in (ROOT/'artifacts').glob('*.csv'):z.write(p,'demo40/results/'+p.name)
    for p in (ROOT/'logs').glob('*'):
        if p.is_file():z.write(p,'demo40/logs/'+p.name)
    z.write(ROOT/'data/demo_40.json','demo40/data/demo_40.json')
    z.write(ROOT/'data/source_metadata.json','demo40/data/source_metadata.json')
print(json.dumps({'archive':str(target),'bytes':target.stat().st_size,'validation':validation}),flush=True)
