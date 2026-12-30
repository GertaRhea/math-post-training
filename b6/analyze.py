"""Question-paired analysis. Four draws stay together; two seeds are not four draws."""
import argparse
import csv
import random
from pathlib import Path
from b6core import read_json, rows, write_json, validate_scores, metrics, assert_freeze, dataset_file
from b6 import location


def paired(left,right,repeats=10000):
    if set(left)!=set(right):raise ValueError('Unpaired question IDs')
    ids=sorted(left,key=str);d=[];wins=losses=ties=0
    for key in ids:
        a,b=left[key],right[key]
        if set(a)!=set(b):raise ValueError('Unpaired draws')
        if any(a[j]['prompt']!=b[j]['prompt'] or a[j].get('seed')!=b[j].get('seed') for j in a):
            raise ValueError('Prompt/decoding seed mismatch')
        value=(sum(r['correct'] for r in a.values())-sum(r['correct'] for r in b.values()))/len(a)
        d.append(value);wins+=value>0;losses+=value<0;ties+=value==0
    rng=random.Random(2026)
    bootstrap=sorted(sum(rng.choices(d,k=len(d)))/len(d) for _ in range(repeats))
    return {'difference_pp':100*sum(d)/len(d),'question_bootstrap_95ci_pp':
        [100*bootstrap[int(.025*(repeats-1))],100*bootstrap[int(.975*(repeats-1))]],
        'wins':wins,'losses':losses,'ties':ties,'questions':len(ids),
        'bootstrap_repeats':repeats,'bootstrap_seed':2026,
        'interpretation':'Question uncertainty conditional on this trained seed; not training-seed population uncertainty.'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--repeats',type=int,default=10000)
    a=p.parse_args()
    if a.repeats<100:raise ValueError('Use at least 100 bootstrap repeats (default 10000)')
    dep=read_json(a.workspace/'deployment.json');freeze=assert_freeze(read_json(a.workspace/'evidence/freeze.json'),dep)
    result={'frozen_lambda':freeze['lambda'],'metrics':[],'paired':[],'missing':[],
            'limitations':['Two seeds do not reliably estimate the population distribution of training randomness.',
                           'pass@4 does not establish performance at k=16/64.',
                           'Inherited B0 costs must not be treated as zero; no pretrained contamination guarantee.']}
    groups={}
    timing=[]
    for ledger in [a.workspace/'evidence/timing.jsonl',a.workspace/'imports/workstation_B/timing.jsonl']:
        if ledger.exists():timing.extend(rows(ledger))
    for seed in [42,43]:
        for method in ['B0','B1','B2','B3']:
            run=location(dep,method,seed,freeze['lambda'] if method=='B2' else .1)
            for name in ['math','ood','ifeval']:
                path=a.workspace/'scores'/run.name/(name+'.jsonl')
                key=(seed,method,name)
                if not path.exists():
                    result['missing'].append({'seed':seed,'method':method,'dataset':name});continue
                meta=read_json(path.with_suffix('.meta.json'))
                from b6core import sha
                if meta['score_sha256']!=sha(path) or meta['dataset_sha256']!=sha(dataset_file(name,dep)):
                    raise ValueError('Score/data file changed after evaluation')
                groups[key]=validate_scores(path,rows(dataset_file(name,dep)),task='ifeval' if name=='ifeval' else 'math')
                data=rows(path)
                lengths=sorted(r['response_tokens'] for r in data)
                record={'seed':seed,'method':method,'dataset':name,**metrics(groups[key]),
                        'response_tokens_p50':lengths[len(lengths)//2],
                        'response_tokens_p95':lengths[int(.95*(len(lengths)-1))],
                        'length_cap_rate':sum(r['finish_reason']=='length' for r in data)/len(data),
                        'inherited':meta['inherited']}
                if (run/'summary.json').exists():
                    s=read_json(run/'summary.json')
                    record.update(train_wall_seconds_last_invocation=s['wall_seconds_this_invocation'],peak_cuda_gib=s['peak_cuda_gib'],peak_reserved_gib=s['peak_reserved_gib'])
                elif (run/'source_summary.json').exists():
                    s=read_json(run/'source_summary.json');record.update(inherited_train_wall_seconds=s['wall_seconds'],peak_cuda_gib=s['peak_cuda_gib'])
                training=[t['wall_seconds'] for t in timing if t['name']=='train-'+run.name]
                if training:record['train_wall_seconds_recorded_total']=sum(training)
                evaluation=[t['wall_seconds'] for t in timing if t['name']=='eval-'+run.name+'-'+name]
                if evaluation:record['evaluation_wall_seconds_recorded_total']=sum(evaluation)
                result['metrics'].append(record)
    for seed in [42,43]:
        for name in ['math','ood','ifeval']:
            for left,right in [('B2','B1'),('B2','B0'),('B1','B0'),('B2','B3')]:
                if (seed,left,name) in groups and (seed,right,name) in groups:
                    result['paired'].append({'seed':seed,'dataset':name,'comparison':left+'-'+right,
                        **paired(groups[(seed,left,name)],groups[(seed,right,name)],a.repeats)})
    seeds=sorted({r['seed'] for r in result['metrics'] if r['dataset']=='math'})
    for name in ['math','ood']:
        pairs=[r for r in result['paired'] if r['comparison']=='B2-B1' and r['dataset']==name]
        if pairs:
            result[name+'_B2_B1_seed_summary']={'seeds':[r['seed'] for r in pairs],
                'mean_difference_pp':sum(r['difference_pp'] for r in pairs)/len(pairs),
                'range_difference_pp':[min(r['difference_pp'] for r in pairs),max(r['difference_pp'] for r in pairs)],
                'both_positive':len(pairs)==2 and all(r['difference_pp']>0 for r in pairs)}
    result['scope']='two-seed paired results' if seeds==[42,43] and all((s,m,n) in groups for s in seeds for m in ['B0','B1','B2','B3'] for n in ['math','ood']) else 'PRELIMINARY / incomplete; see missing'
    target=a.workspace/'exports/analysis.json';write_json(target,result)
    csv_path=a.workspace/'exports/metrics.csv'
    fields=sorted({key for r in result['metrics'] for key in r})
    with csv_path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(result['metrics'])
    print(result['scope']);print('RESULTS:',target,csv_path)
    for r in result['paired']:
        if r['comparison']=='B2-B1':print(r)

if __name__=='__main__':main()
