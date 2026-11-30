import concurrent.futures
import json
from pathlib import Path
import shutil
import time
import zipfile
import requests

ROOT=Path('/root/autodl-tmp/interlat-run')
DATA=ROOT/'alfworld_data'
DATA.mkdir(exist_ok=True)
files=[('0.2.2','json_2.1.1_json.zip'),('0.2.2','json_2.1.1_pddl.zip'),('0.4.0','json_2.1.2_tw-pddl.zip')]

def get_file(item):
    release,name=item
    path=DATA/name
    url=f'https://github.com/alfworld/alfworld/releases/download/{release}/{name}'
    started=time.perf_counter()
    if not path.exists():
        with requests.get(url,stream=True,timeout=(20,180)) as r:
            r.raise_for_status()
            with path.with_suffix('.part').open('wb') as f:
                for block in r.iter_content(2**20): f.write(block)
        path.with_suffix('.part').replace(path)
    with zipfile.ZipFile(path) as z: z.extractall(DATA)
    print(json.dumps({'file':name,'bytes':path.stat().st_size,'seconds':time.perf_counter()-started}),flush=True)

with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(get_file,files))
from alfworld.info import ALFRED_PDDL_PATH,ALFRED_TWL2_PATH
(DATA/'logic').mkdir(exist_ok=True)
shutil.copy(ALFRED_PDDL_PATH,DATA/'logic/alfred.pddl')
shutil.copy(ALFRED_TWL2_PATH,DATA/'logic/alfred.twl2')
url='https://raw.githubusercontent.com/alfworld/alfworld/master/configs/base_config.yaml'
r=requests.get(url,timeout=30);r.raise_for_status()
(DATA/'base_config.yaml').write_text(r.text)
print('ALFWORLD_DATA_READY',flush=True)
