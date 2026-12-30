"""Shared, standard-library-only contracts. Never writes to the DDA5001 source."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PANEL_SHA = '984f5e8ab2e03c60e192089334d8cb1b43638d5e34af75a5319a1f3709e614db'
STUDENT_REV = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
POLICY = dict(temperature=.7, top_p=.8, top_k=20, min_p=0., presence_penalty=0., frequency_penalty=0., repetition_penalty=1.)
PROTOCOL_SHA = {'common.py':'d64a9b4e2ac58e76bfec7515cb6a83d577b0ebbd3662ee7e8d77d97eb5683fb0', 'evaluate.py':'628fb61c468e5977be930dadc05776861726bb635f779a8d5e74a74febc4da60', 'pass_rates.py':'06021080f0b21d3e3f80c9f672ec4d3cc34f4c306ab1a755439cf8432a154921'}

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def rows(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]

def write_json(path, value, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive and path.exists():
        raise FileExistsError(path)
    temp = path.with_name(path.name + '.writing')
    with temp.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)

def code_sha():
    files = sorted([*ROOT.glob('*.py'), *ROOT.glob('*.sh'), *ROOT.glob('protocol/*.py')])
    return hashlib.sha256(''.join(str(p.relative_to(ROOT)) + ':' + sha(p) + '\n' for p in files).encode()).hexdigest()

def data_signature():
    names = ['train160.jsonl','dev64.jsonl','ood128.jsonl','math500.jsonl','manifest.json']
    return {name: sha(ROOT/'data'/name) for name in names}

def validate_package():
    if sha(ROOT/'data/train160.jsonl') != PANEL_SHA:
        raise ValueError('Training panel differs from the original 160-question panel')
    for name, digest in PROTOCOL_SHA.items():
        if sha(ROOT/'protocol'/name) != digest:
            raise ValueError('Protected evaluator changed: ' + name)
    manifest = read_json(ROOT/'data/manifest.json')
    for name, digest in manifest['output_sha256'].items():
        if sha(ROOT/'data'/name) != digest:
            raise ValueError('Bundled data changed: ' + name)
    for name, n in [('train160',160),('dev64',64),('ood128',128),('math500',500)]:
        data = rows(ROOT/f'data/{name}.jsonl')
        key = 'id' if name == 'train160' else 'unique_id'
        if len(data) != n or len({r[key] for r in data}) != n:
            raise ValueError('Invalid data IDs/count: ' + name)
    return manifest

def eval_seed(index, draw, seed=42, benchmark='math'):
    return int.from_bytes(hashlib.sha256(f'{seed}/{benchmark}/{index}/{draw}'.encode()).digest()[:4], 'big')

def validate_scores(path, dataset, *, samples=4, task='math', variant='sft'):
    key = 'unique_id' if task == 'math' else 'key'
    ids = [r[key] for r in dataset]
    index = {key: i for i, key in enumerate(ids)}
    data = rows(path)
    if len(data) != len(ids) * samples:
        raise ValueError(f'Incomplete scores {path}: {len(data)} rows, expected {len(ids)*samples}')
    groups = {key:{} for key in ids}
    for r in data:
        qid = r['id']
        draw = r.get('draw', 0)
        if qid not in index or draw not in range(samples) or draw in groups[qid]:
            raise ValueError('Unknown ID, invalid draw or duplicate in ' + str(path))
        if type(r['correct']) is not bool or r['variant'] != variant or r['benchmark'] != task:
            raise ValueError('Score schema mismatch')
        if r['budget'] != (4096 if task == 'math' else 3072):
            raise ValueError('Generation token budget mismatch')
        if samples == 4:
            if r['sampling'] != POLICY or r['seed'] != eval_seed(index[qid], draw, benchmark=task):
                raise ValueError('Sampling policy or per-question seed mismatch')
        groups[qid][draw] = r
    if any(set(g) != set(range(samples)) for g in groups.values()):
        raise ValueError('Missing draws')
    return groups

def metrics(groups):
    from math import comb
    n = len(next(iter(groups.values())))
    correct = [sum(r['correct'] for r in g.values()) for g in groups.values()]
    result = {'questions':len(groups),'samples':n, 'pass@1':sum(correct)/(n*len(groups))}
    for k in (2,4):
        if k <= n:
            result[f'pass@{k}'] = sum(1-comb(n-c,k)/comb(n,k) for c in correct)/len(groups)
    return result

def dataset_file(name, deployment):
    if name == 'ifeval':
        return Path(deployment['p2'])/'assets/ifeval.jsonl'
    return ROOT/'data'/({'dev':'dev64','ood':'ood128','math':'math500'}[name]+'.jsonl')

def train_config(method, seed, lam=.1, *, smoke=False):
    if method not in ['B0','B1','B2','B3'] or seed not in [42,43]:
        raise ValueError('Use B0..B3 and seed 42/43')
    return {'method':method,'seed':seed,'lambda':lam if method=='B2' else (1. if method=='B3' else 0.),
            'steps':2 if smoke else 64,'lr':1e-5,'batch':8,'cap':3072,'thinking':False,
            'panel_sha256':PANEL_SHA,'code_sha256':code_sha(),'smoke':smoke}

def run_key(cfg):
    suffix = f"-l{int(round(cfg['lambda']*100)):03d}" if cfg['method']=='B2' else ''
    return f"{cfg['method']}-seed{cfg['seed']}{suffix}" + ('-SMOKE' if cfg['smoke'] else '')

def assert_freeze(freeze, deployment):
    if freeze['code_sha256'] != code_sha() or freeze['data_sha256'] != data_signature():
        raise ValueError('Freeze does not match this code/data package')
    if freeze['lambda'] not in [.1,.25] or freeze['step'] != 64 or freeze['eval_seed'] != 42:
        raise ValueError('Invalid frozen protocol')
    if freeze['student_signature'] != deployment['student_signature']:
        raise ValueError('Student model/tokenizer identity differs between workstations')
    return freeze
