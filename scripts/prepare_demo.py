import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import time

import requests

ROOT = Path('/root/autodl-tmp/interlat-run')
MODELS = ROOT / 'models'
MODELS.mkdir(exist_ok=True)
DATA = ROOT / 'data'
DATA.mkdir(exist_ok=True)
MANIFEST = []


def download(urls, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return path
    errors = []
    for url in urls:
        started = time.perf_counter()
        try:
            with requests.get(url, stream=True, timeout=(15, 120)) as response:
                response.raise_for_status()
                with path.with_suffix(path.suffix + '.part').open('wb') as output:
                    for chunk in response.iter_content(2**20):
                        output.write(chunk)
            path.with_suffix(path.suffix + '.part').replace(path)
            rec = {'url': url, 'path': str(path), 'bytes': path.stat().st_size,
                   'seconds': time.perf_counter() - started}
            MANIFEST.append(rec)
            print(json.dumps(rec), flush=True)
            return path
        except Exception as exc:
            errors.append(f'{url}: {type(exc).__name__}: {exc}')
            print(errors[-1], flush=True)
    raise RuntimeError('\n'.join(errors))


def model_file(job):
    model, filename = job
    return download([
        f'https://www.modelscope.cn/models/Qwen/{model}/resolve/master/{filename}',
        f'https://hf-mirror.com/Qwen/{model}/resolve/main/{filename}',
    ], MODELS / model / filename)


files = ['config.json', 'generation_config.json', 'tokenizer.json',
         'tokenizer_config.json', 'vocab.json', 'merges.txt', 'model.safetensors']
jobs = [(model, filename) for model in ['Qwen2.5-0.5B', 'Qwen2.5-0.5B-Instruct'] for filename in files]
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(model_file, jobs))

trajectory = download([
    'https://hf-mirror.com/datasets/agent-eto/eto-sft-trajectory/resolve/main/data/alfworld_sft.json',
    'https://huggingface.co/datasets/agent-eto/eto-sft-trajectory/resolve/main/data/alfworld_sft.json',
], DATA / 'alfworld_sft_full.json')
rows = json.loads(trajectory.read_text())
print('SOURCE_ROWS', len(rows), flush=True)
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(MODELS / 'Qwen2.5-0.5B-Instruct')
# Preserve complete expert trajectories; sample records without length filtering.
import random
selected = random.Random(42).sample(rows, 40)
(DATA / 'demo_40.json').write_text(json.dumps(selected, ensure_ascii=False, indent=2))
(DATA / 'source_metadata.json').write_text(json.dumps({
    'source': 'agent-eto/eto-sft-trajectory/data/alfworld_sft.json',
    'source_rows': len(rows),
    'selected_ids': [str(x['id']) for x in selected],
    'sha256': hashlib.sha256(trajectory.read_bytes()).hexdigest(),
    'selection': 'random.sample seed=42; no trajectory-length filtering',
}, indent=2))
(ROOT / 'artifacts' / 'download_manifest.json').write_text(json.dumps(MANIFEST, indent=2))
print('PREPARE_OK', flush=True)
