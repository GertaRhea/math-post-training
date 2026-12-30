"""Rebuild the bundled development/OOD subsets on CPU from pinned public parquet files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from urllib.request import urlopen
from b6core import ROOT, PANEL_SHA, rows, sha, write_json

MATH_REV='21a5633873b6a120296cce3e2df9d5550074f4a3'
GSM_REV='740312add88f781978c0658806c59bc2815b9866'
MATH500_URL='https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl'
SUBJECTS=['algebra','counting_and_probability','geometry','intermediate_algebra','number_theory','prealgebra','precalculus']


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC',text).split())

def grams(text):
    tokens=re.findall(r'\\[A-Za-z]+|[A-Za-z0-9]+|[^\s]',normalize(text))
    return {tuple(tokens[i:i+5]) for i in range(len(tokens)-4)}

def near(left,right,threshold=.8):
    if not left or not right:return False
    if min(len(left),len(right))/max(len(left),len(right))<threshold:return False
    return len(left & right)/len(left | right)>=threshold

def last_box(solution):
    matches=list(re.finditer(r'\\(?:boxed|fbox)\s*\{',solution))
    if not matches:return None
    m=matches[-1];start=m.end();depth=1;i=start
    while i<len(solution):
        if solution[i]=='{':depth+=1
        elif solution[i]=='}':
            depth-=1
            if depth==0:return solution[start:i].strip()
        i+=1
    return None

def download(url,path):
    if not path.exists():
        temp=path.with_suffix('.partial')
        if temp.exists():raise FileExistsError('Remove or inspect interrupted download: '+str(temp))
        with urlopen(url,timeout=90) as response,temp.open('xb') as target:
            while block:=response.read(1024*1024):target.write(block)
        temp.replace(path)
    return path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    a=p.parse_args();a.cache.mkdir(parents=True,exist_ok=True)
    if (ROOT/'data/manifest.json').exists():raise FileExistsError('Bundled data already exists; do not silently resample')
    import pyarrow.parquet as pq
    from math_verify import parse
    jobs=[('math500.jsonl',MATH500_URL)]
    for subject in SUBJECTS:
        jobs.append((subject+'.parquet',f'https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/{MATH_REV}/{subject}/train-00000-of-00001.parquet'))
    jobs.append(('gsm8k-test.parquet',f'https://huggingface.co/datasets/openai/gsm8k/resolve/{GSM_REV}/main/test-00000-of-00001.parquet'))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda job:download(job[1],a.cache/job[0]),jobs))
    train=rows(ROOT/'data/train160.jsonl');test=rows(a.cache/'math500.jsonl')
    assert sha(ROOT/'data/train160.jsonl')==PANEL_SHA and len(test)==500
    exclude=[normalize(r.get('problem',r.get('question',''))) for r in train+test]
    exact=set(exclude);excluded_grams=[grams(t) for t in exclude]
    candidates=[]
    for subject in SUBJECTS:
        for index,row in enumerate(pq.read_table(a.cache/(subject+'.parquet')).to_pylist()):
            source=f'{subject}/train/{index}'
            candidates.append((hashlib.sha256(('B6-dev-v1/'+source).encode()).hexdigest(),source,row))
    candidates.sort()
    quota={1:13,2:13,3:13,4:13,5:12};selected=[];audit=[];rejected=[]
    for _,source,row in candidates:
        match=re.search(r'([1-5])',str(row['level']))
        if not match:continue
        level=int(match[1])
        if not quota[level]:continue
        text=normalize(row['problem']);features=grams(text)
        if text in exact or any(near(features,x) for x in excluded_grams):
            rejected.append({'source':source,'reason':'exact or 5-gram near overlap'});continue
        answer=last_box(row['solution'])
        if not answer or not parse('$'+answer+'$'):
            rejected.append({'source':source,'reason':'gold extraction/parser failure'});continue
        selected.append({'unique_id':'dev:'+source,'problem':row['problem'],'answer':answer,'level':level,'source_path':source})
        audit.append({'id':'dev:'+source,'problem':row['problem'],'answer':answer,'source_solution':row['solution']})
        exact.add(text);excluded_grams.append(features);quota[level]-=1
        if len(selected)==64:break
    if len(selected)!=64:raise ValueError('Could not satisfy fixed development quotas; do not substitute final-test items')
    gsm=pq.read_table(a.cache/'gsm8k-test.parquet').to_pylist()
    order=sorted(range(len(gsm)),key=lambda i:hashlib.sha256(('B6-ood-v1/'+str(i)).encode()).hexdigest())
    ood=[];ood_audit=[]
    # Pre-declared selected IDs. No model correctness is read; dataset duplication is audited below.
    for index in order[:128]:
        row=gsm[index];answer=row['answer'].split('####')[-1].strip().replace(',','')
        if not parse('$'+answer+'$'):raise ValueError('GSM8K gold parse failed')
        text=normalize(row['question']);features=grams(text)
        if text in exact or any(near(features,x) for x in excluded_grams):raise ValueError('OOD overlaps visible train/dev/final data')
        ood.append({'unique_id':f'gsm8k-test:{index}','problem':row['question'],'answer':answer,'level':0,'source_path':f'main/test/{index}'})
        ood_audit.append({'id':f'gsm8k-test:{index}','problem':row['question'],'answer':answer,'source_solution':row['answer']})
        exact.add(text);excluded_grams.append(features)
    def write_rows(name,data):
        with (ROOT/'data'/name).open('x',encoding='utf-8') as f:
            for r in data:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    write_rows('dev64.jsonl',selected);write_rows('ood128.jsonl',ood)
    (ROOT/'data/math500.jsonl').write_bytes((a.cache/'math500.jsonl').read_bytes())
    write_json(ROOT/'data/gold_audit.json',{'dev':audit,'ood':ood_audit},exclusive=True)
    outputs={name:sha(ROOT/'data'/name) for name in ['train160.jsonl','dev64.jsonl','ood128.jsonl','math500.jsonl','gold_audit.json']}
    write_json(ROOT/'data/manifest.json',{'sampling_version':'B6-dev-v1 / B6-ood-v1',
        'math_revision':MATH_REV,'gsm8k_revision':GSM_REV,'sources':[{'url':u,'sha256':sha(a.cache/n)} for n,u in jobs],
        'output_sha256':outputs,'dev_level_counts':{str(l):sum(r['level']==l for r in selected) for l in range(1,6)},
        'dev_ids':[r['unique_id'] for r in selected],'ood_ids':[r['unique_id'] for r in ood],
        'rejected_dev_candidates':rejected,'decontamination':'NFKC/whitespace exact and token-5gram Jaccard >= .8 against train160, MATH500, dev and selected OOD',
        'gold_validation':'Last balanced boxed/fbox for MATH; GSM8K #### numeric answer; all parsed by math-verify 0.9.0. See gold_audit.json.',
        'pretraining_contamination_unknown':True},exclusive=True)
    print('PREPARED dev64 and OOD128; no model training/evaluation. source hashes recorded.')

if __name__=='__main__':main()
