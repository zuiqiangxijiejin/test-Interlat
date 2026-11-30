import json
import os
from pathlib import Path
ROOT=Path('/root/autodl-tmp/interlat-run')
DATA=ROOT/'alfworld_data'
os.environ['ALFWORLD_DATA']=str(DATA)
from alfworld.agents.environment import get_environment

def config():
    def folder(name):return str(next(p for p in DATA.rglob(name) if p.is_dir()))
    return {'dataset':{'data_path':folder('train'),'eval_id_data_path':folder('valid_seen'),
        'eval_ood_data_path':folder('valid_unseen'),'num_train_games':-1,'num_eval_games':-1},
        'env':{'goal_desc_human_anns_prob':0,'task_types':[1,2,3,4,5,6],
               'domain_randomization':False,'expert_type':'handcoded'},
        'general':{'training_method':'dqn'},'rl':{'training':{'max_nb_steps_per_episode':20}},
        'logic':{'domain':str(DATA/'logic/alfred.pddl'),'grammar':str(DATA/'logic/alfred.twl2')}}

if __name__=='__main__':
    for split in ['eval_in_distribution','eval_out_of_distribution']:
        factory=get_environment('AlfredTWEnv')(config(),train_eval=split)
        factory.game_files=sorted(factory.game_files)[:1]
        env=factory.init_env(batch_size=1)
        obs,info=env.reset()
        print(json.dumps({'split':split,'available_games':factory.num_games,'observation':obs[0],
                          'admissible_count':len(info['admissible_commands'][0])}),flush=True)
        obs,reward,done,info=env.step(['look'])
        print('STEP_OK',split,reward,done,flush=True)
        env.close()
