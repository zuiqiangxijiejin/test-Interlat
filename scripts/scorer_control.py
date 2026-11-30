import json,sys
from pathlib import Path
r=Path('/root/autodl-tmp/interlat-run');sys.path.insert(0,str(r))
from environment_smoke import config
from alfworld.agents.environment import get_environment
x=json.loads((r/'experiments/20261130_critical_05b/environment_tasks.json').read_text())
paths=[r/'alfworld_data'/p for p in x['eval_in_distribution'] if 'pick_and_place_simple-' in p][:3]
records=[]
for path in paths:
 c=config();c['general']['training_method']='dagger';c['dagger']={'training':{'max_nb_steps_per_episode':20}};c['env']['task_types']=[1]
 factory=get_environment('AlfredTWEnv')(c,train_eval='train');factory.game_files=[str(path)];factory.num_games=1
 env=factory.init_env(batch_size=1);env.seed(42);obs,info=env.reset();trace=[]
 for step in range(20):
  plan=info['extra.expert_plan'][0];action=plan[0] if plan else 'look'
  obs,reward,done,info=env.step([action]);trace.append({'action':action,'reward':float(reward[0]),'won':bool(info['won'][0]),'observation':obs[0]})
  if done[0]:break
 record={'task':str(path),'success':bool(info['won'][0]),'steps':len(trace),'trace':trace};records.append(record);print(json.dumps(record),flush=True);env.close()
(r/'experiments/20261130_critical_05b/results/scorer_positive_control.json').write_text(json.dumps(records,indent=2))
assert any(x['success'] for x in records),'Positive control did not achieve a goal'
print('POSITIVE_SCORER_CONTROL_PASSED',flush=True)
