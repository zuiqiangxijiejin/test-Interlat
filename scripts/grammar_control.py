import json,sys
from pathlib import Path
r=Path('/root/autodl-tmp/interlat-run');sys.path.insert(0,str(r))
from environment_smoke import config
from alfworld.agents.environment import get_environment
x=json.loads((r/'experiments/20261130_critical_05b/results/scorer_positive_control.json').read_text())[-1]
f=get_environment('AlfredTWEnv')(config(),train_eval='eval_in_distribution');f.game_files=[x['task']];f.num_games=1
env=f.init_env(batch_size=1);env.seed(42);obs,info=env.reset()
for t in x['trace'][:-1]:obs,reward,done,info=env.step([t['action']])
last=x['trace'][-1]['action'];obj,recep=last[5:].split(' to ',1);legacy='put '+obj+' in/on '+recep
obs,reward,done,info=env.step([legacy]);print('LEGACY',legacy,obs,reward,info['won'],flush=True)
if not info['won'][0]:
 obs,reward,done,info=env.step([last]);print('MODERN',last,obs,reward,info['won'],flush=True)
env.close()
