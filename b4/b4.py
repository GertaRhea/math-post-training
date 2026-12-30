#!/usr/bin/env python3
"""One exploratory B4 control. Parent B6 code, datasets and results are read-only."""
import argparse
import datetime
import difflib
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
TRAIN_SHA='d78a42bac478244edd0ed14f004d68862dbe241fce91083ccca1b465d295fc0b'
SOURCE_SHA={'train_b6.py':TRAIN_SHA,'losses.py':'55676778becddbfd395dc121387a1cb53af11dfd141dfabe117dc84c26fdaf47','b6core.py':'2de50bcbff47772d0fa05cfd47c5aea3ee497984077885b32bf7bb09a82f0fa9'}
DEFAULT_WORK=Path.home()/'work/b4-shuffle'


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_name(p.name+'.writing')
    with temp.open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
        f.flush();os.fsync(f.fileno())
    os.replace(temp,p)

def addon_sha():
    paths=[ROOT/'b4.py',ROOT/'b4_loss.py',ROOT/'b4.sh',ROOT/'preregister.json']
    return hashlib.sha256(''.join(p.name+':'+sha(p)+'\n' for p in sorted(paths)).encode()).hexdigest()

def bind(base):
    base=Path(base).expanduser().resolve()
    for name,digest in SOURCE_SHA.items():
        if sha(base/name)!=digest:raise ValueError('Unsupported parent source: '+name)
    sys.path.insert(0,str(base))
    core=importlib.import_module('b6core')
    if Path(core.__file__).resolve()!=base/'b6core.py':raise ValueError('Another parent module was already loaded')
    core.validate_package()
    return core

def worker_source(base):
    text=(Path(base)/'train_b6.py').read_text()
    replacements={
      'from losses import make_loss':'from b4_loss import make_loss, set_update',
      "if cfg['method'] in ['B2','B3'] else {}":"if cfg['method']=='B4' else {}",
      'self.probe(model,state.global_step)\n        def on_step_end':
        'set_update(state.global_step)\n            self.probe(model,state.global_step)\n        def on_step_begin(self,a,state,control,**kw):\n            set_update(state.global_step)\n        def on_step_end'
    }
    for before,after in replacements.items():
        if text.count(before)!=1:raise ValueError('Parent patch anchor changed; stop instead of guessing')
        text=text.replace(before,after)
    header="import os,sys\nsys.path.insert(0,os.environ['B4_BASE_CODE'])\nsys.path.insert(0,os.environ['B4_ADDON_CODE'])\n"
    return header+text

def old_scores(core,base_run,freeze):
    refs=[]
    for method in ['B0','B1','B2','B3']:
        for seed in [42,43]:
            cfg=core.train_config(method,seed,freeze['lambda'] if method=='B2' else .1)
            key=core.run_key(cfg)
            for ds,file in [('math','math500.jsonl'),('ood','ood128.jsonl')]:
                path=base_run/'scores'/key/(ds+'.jsonl');meta_path=path.with_suffix('.meta.json')
                meta=read(meta_path)
                if (meta['method'],meta['train_seed'],meta['dataset'],meta['samples'])!=(method,seed,ds,4):
                    raise ValueError('Parent score metadata mismatch: '+str(path))
                if sha(path)!=meta['score_sha256'] or sha(core.ROOT/'data'/file)!=meta['dataset_sha256']:
                    raise ValueError('Parent score/data checksum mismatch')
                core.validate_scores(path,core.rows(core.ROOT/'data'/file))
                refs.append({'method':method,'seed':seed,'dataset':ds,'file':str(path),
                             'sha256':sha(path),'meta_file':str(meta_path),'meta_sha256':sha(meta_path)})
    return refs

def prepare(a):
    base=a.base_code.expanduser().resolve();parent=a.base_run.expanduser().resolve();work=a.work.expanduser().resolve()
    if work==base or work==parent or work.is_relative_to(base) or work.is_relative_to(parent):
        raise ValueError('Choose a new workspace outside both parent code and parent results')
    core=bind(base);dep=read(parent/'deployment.json');freeze=core.assert_freeze(read(parent/'evidence/freeze.json'),dep)
    if core.code_sha()!=freeze['code_sha256']:raise ValueError('Parent code differs from its frozen results')
    refs=old_scores(core,parent,freeze)
    protocol=read(ROOT/'preregister.json')
    entry=worker_source(base)
    plan={'protocol':protocol,'base_code':str(base),'base_run':str(parent),
          'parent_freeze_sha256':sha(parent/'evidence/freeze.json'),'parent_code_sha256':core.code_sha(),
          'parent_data_sha256':core.data_signature(),'student_signature':dep['student_signature'],
          'addon_sha256':addon_sha(),'worker_sha256':hashlib.sha256(entry.encode()).hexdigest(),
          'reference_files':refs,'budget_hours':a.budget_hours}
    if (work/'plan.json').exists():
        if read(work/'plan.json')!=plan:raise ValueError('Existing B4 plan differs; do not overwrite or retune')
        print('Existing identical plan verified:',work);return
    if work.exists():raise FileExistsError('Use a fresh B4 workspace: '+str(work))
    work.mkdir(parents=True)
    for name in ['code','configs','runs','scores','logs','evidence','exports','cache','tmp','views']:(work/name).mkdir()
    (work/'code/train_b4.py').write_text(entry)
    (work/'code/worker.diff').write_text(''.join(difflib.unified_diff((base/'train_b6.py').read_text().splitlines(True),entry.splitlines(True),fromfile='parent/train_b6.py (read-only)',tofile='new/code/train_b4.py')))
    dep=dict(dep,workspace=str(work))
    # Preserve interpreter symlinks: resolving env/bin/python would lose the venv.
    for role,override in [('sft',a.sft_python),('eval',a.eval_python)]:
        dep[role+'_python']=str(Path(override or dep[role+'_python']).expanduser().absolute())
    if a.student:dep['student']=str(a.student.expanduser().resolve())
    write(work/'deployment.json',dep);write(work/'plan.json',plan)
    write(work/'evidence/plan_receipt.json',{'plan_sha256':sha(work/'plan.json'),
        'frozen_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'note':'Exploratory follow-up; all parameters fixed before B4 results. Parent files are not changed.'})
    print('PREPARED',work,'plan SHA256',sha(work/'plan.json'))

def guard(work,check_refs=False):
    plan=read(work/'plan.json');dep=read(work/'deployment.json');core=bind(plan['base_code'])
    if addon_sha()!=plan['addon_sha256'] or sha(work/'code/train_b4.py')!=plan['worker_sha256']:
        raise ValueError('B4 source changed after registration')
    if core.code_sha()!=plan['parent_code_sha256'] or core.data_signature()!=plan['parent_data_sha256']:
        raise ValueError('Parent code/data changed')
    if sha(work/'plan.json')!=read(work/'evidence/plan_receipt.json')['plan_sha256']:
        raise ValueError('B4 registered plan changed')
    if sha(Path(plan['base_run'])/'evidence/freeze.json')!=plan['parent_freeze_sha256']:
        raise ValueError('Parent freeze changed')
    if check_refs:
        for ref in plan['reference_files']:
            if sha(ref['file'])!=ref['sha256'] or sha(ref['meta_file'])!=ref['meta_sha256']:
                raise ValueError('A parent result changed after B4 registration')
    return core,dep,plan

def env_for(work,dep,plan):
    env=dict(os.environ)
    env.update(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',VLLM_NO_USAGE_STATS='1',
       P2_STUDENT=dep['student'],B4_BASE_CODE=plan['base_code'],B4_ADDON_CODE=str(ROOT),
       TMPDIR=str(work/'tmp'),XDG_CACHE_HOME=str(work/'cache'),HF_HOME=str(work/'cache/hf'),
       TRITON_CACHE_DIR=str(work/'cache/triton'),CUDA_CACHE_PATH=str(work/'cache/cuda'),
       VLLM_WORKER_MULTIPROC_METHOD='spawn',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    env.pop('P2_STUDENT_TOKENIZER',None);env.pop('PYTHONPATH',None)
    return env

def execute(work,dep,plan,cmd,name,gpu=False,extra_env=None):
    timeout=None
    if gpu:
        busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        if busy:raise RuntimeError('GPU is occupied; wait for your assigned GPU, do not kill others: '+busy)
        clock=work/'evidence/clock.json'
        if not clock.exists():write(clock,{'start_epoch':time.time(),'hours':plan['budget_hours']})
        remaining=read(clock)['hours']*3600-(time.time()-read(clock)['start_epoch'])
        if remaining<35*60:raise RuntimeError('Stop line: reserve the last 30 minutes for analysis and backup')
        timeout=remaining-30*60
    log=work/'logs'/f'{name}-{time.time_ns()}.log'
    env=env_for(work,dep,plan);env.update(extra_env or {})
    started=time.time();interrupted=False
    print('RUN',name,'log',log,flush=True)
    with log.open('x') as output:
        child=subprocess.Popen([str(x) for x in cmd],cwd=ROOT,env=env,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
        try:code=child.wait(timeout=timeout)
        except (KeyboardInterrupt,subprocess.TimeoutExpired):
            interrupted=True;os.killpg(child.pid,signal.SIGINT)
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
            code=child.returncode
    with (work/'evidence/timing.jsonl').open('a') as f:f.write(json.dumps(dict(name=name,command=[str(x) for x in cmd],wall_seconds=time.time()-started,exit_code=code,interrupted=interrupted,gpu=gpu,log=str(log)))+'\n')
    if interrupted:raise RuntimeError('Interrupted. Preserve checkpoint/partial and inspect before retrying')
    if code:
        print(log.read_text(errors='replace')[-6000:]);raise RuntimeError(f'{name} failed; see {log}')
    print('DONE',name,flush=True)
    return log

def selftest(base,python):
    bind(base)
    environment=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',B4_BASE_CODE=str(Path(base).resolve()),B4_ADDON_CODE=str(ROOT),B4_TRAIN_SEED='42')
    command=[str(Path(python).expanduser().absolute()),'-m','unittest','discover','-s',str(ROOT/'tests'),'-v']
    print('CPU-only small-sample tests; no pretrained checkpoint is loaded.',flush=True)
    subprocess.run(command,cwd=ROOT,env=environment,check=True)

def check(work,cpu_only=False):
    core,dep,plan=guard(work,True)
    selftest(plan['base_code'],dep['sft_python'])
    if cpu_only:
        print('CPU CHECK PASS. CUDA, actual base weights and vLLM remain unverified.');return
    student=Path(dep['student'])
    for name,wanted in plan['student_signature'].items():
        if name in ['revision','model_weight_sha256']:continue
        if sha(student/name)!=wanted:raise ValueError('Student file mismatch: '+name)
    for name,wanted in plan['student_signature']['model_weight_sha256'].items():
        if sha(student/name)!=wanted:raise ValueError('Student weight mismatch: '+name)
    script="""import torch,importlib.metadata as m,json,sys
required={'transformers':'4.57.3','peft':'0.18.1'}
if sys.argv[1]=='sft': required.update(torch='2.9.1',trl='0.25.1',datasets='4.0.0',accelerate='1.12.0')
else: required.update(vllm='0.12.0',**{'math-verify':'0.9.0'})
versions={k:m.version(k) for k in required}
assert all(versions[k].split('+')[0]==v for k,v in required.items()),versions
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
assert torch.cuda.device_count()==1,'Expose one assigned GPU'
if sys.argv[1]=='eval':
 from vllm import LLM
 import math_verify
print(json.dumps({'role':sys.argv[1],'versions':versions,'gpu':torch.cuda.get_device_name()}))"""
    for role in ['sft','eval']:
        log=execute(work,dep,plan,[dep[role+'_python'],'-c',script,role],'check-'+role)
        print(log.read_text().strip()[-2000:])
    # The actual generated training entry must parse correctly without loading a model.
    execute(work,dep,plan,[dep['sft_python'],work/'code/train_b4.py','--help'],'worker-help')
    if shutil.disk_usage(work).free<12*2**30:raise RuntimeError('Need at least 12 GiB free for transient merge and outputs')
    write(work/'evidence/readiness.json',{'plan_sha256':sha(work/'plan.json'),'checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'gpu_ready':True})
    print('CHECK PASS. No formal GPU training has run.')

def config(work,plan,seed,smoke=False):
    return {'method':'B4','seed':seed,'lambda':0.,'steps':2 if smoke else 64,'lr':1e-5,'batch':8,'cap':3072,'thinking':False,
       'panel_sha256':'984f5e8ab2e03c60e192089334d8cb1b43638d5e34af75a5319a1f3709e614db',
       'code_sha256':plan['addon_sha256'],'smoke':smoke,'experiment':'B4_shuffled_DFT_v1',
       'parent_code_sha256':plan['parent_code_sha256'],'plan_sha256':sha(work/'plan.json')}

def train(work,seed,smoke=False,resume=None):
    core,dep,plan=guard(work)
    ready=read(work/'evidence/readiness.json')
    if ready['plan_sha256']!=sha(work/'plan.json') or not ready['gpu_ready']:raise ValueError('Run a full check first')
    cfg=config(work,plan,seed,smoke);key=f'B4-seed{seed}'+('-SMOKE' if smoke else '')
    out=work/'runs'/key;cfg_path=work/'configs'/(key+'.json')
    if cfg_path.exists() and read(cfg_path)!=cfg:raise ValueError('Stored run configuration differs')
    if not cfg_path.exists():write(cfg_path,cfg)
    if (out/'summary.json').exists():
        summary=read(out/'summary.json')
        if any(summary.get(k)!=v for k,v in cfg.items()) or summary['global_step']!=cfg['steps']:raise ValueError('Incomplete or mismatched run')
        if summary['adapter_sha256']!=sha(out/'adapter/adapter_model.safetensors') or summary['adapter_config_sha256']!=sha(out/'adapter/adapter_config.json'):
            raise ValueError('B4 adapter was modified')
        print('SKIP verified completed',key);return out
    if out.exists() and not resume:raise ValueError('Incomplete run exists; inspect then pass its full --resume checkpoint explicitly')
    command=[dep['sft_python'],work/'code/train_b4.py','--config',cfg_path,'--deployment',work/'deployment.json','--out',out]
    if resume:command+=['--resume',str(Path(resume).resolve())]
    execute(work,dep,plan,command,'train-'+key,True,{'B4_TRAIN_SEED':str(seed)})
    return out

def score(work,seed,dataset):
    core,dep,plan=guard(work)
    for paired_seed in [42,43]:
        summary=read(work/f'runs/B4-seed{paired_seed}/summary.json')
        if summary['smoke'] or summary['global_step']!=64:raise ValueError('Train both full seeds before any final evaluation')
    run=work/f'runs/B4-seed{seed}';data_file=core.ROOT/'data'/('math500.jsonl' if dataset=='math' else 'ood128.jsonl')
    data=core.rows(data_file);out=work/f'scores/B4-seed{seed}/{dataset}.jsonl';out.parent.mkdir(exist_ok=True)
    identity={'method':'B4','train_seed':seed,'dataset':dataset,'samples':4,'adapter_sha256':sha(run/'adapter/adapter_model.safetensors'),
       'adapter_config_sha256':sha(run/'adapter/adapter_config.json'),'dataset_sha256':sha(data_file),'plan_sha256':sha(work/'plan.json')}
    if out.exists():
        meta=read(out.with_suffix('.meta.json'))
        if any(meta.get(k)!=v for k,v in identity.items()) or meta['score_sha256']!=sha(out):raise ValueError('Existing evaluation differs')
        core.validate_scores(out,data);print('SKIP verified',out);return
    if out.with_suffix('.partial').exists():raise ValueError('Partial evaluation exists: preserve and inspect it; do not overwrite')
    view=work/'views'/f'seed{seed}-{dataset}'
    if not view.exists():
        (view/'assets').mkdir(parents=True)
        for name in ['common.py','evaluate.py']:shutil.copy2(core.ROOT/'protocol'/name,view/name)
        shutil.copy2(data_file,view/'assets/math.jsonl')
    command=[dep['eval_python'],'-c','import os,runpy,sys; os.chdir(sys.argv.pop(1)); runpy.run_path("evaluate.py",run_name="__main__")',str(view),
        'sft','math','--adapter',str(run/'adapter'),'--out',str(out),'--samples','4','--seed','42','--tokens','4096','--batch','32']
    execute(work,dep,plan,command,f'eval-B4-seed{seed}-{dataset}',True)
    core.validate_scores(out,data)
    write(out.with_suffix('.meta.json'),dict(identity,score_sha256=sha(out)))

def paired_difference(core,left,right):
    if set(left)!=set(right):raise ValueError('Unpaired IDs')
    result={}
    for key in left:
        for draw in range(4):
            if any(left[key][draw][f]!=right[key][draw][f] for f in ['prompt','seed','sampling','budget']):raise ValueError('Unpaired decoding protocol')
        result[key]=(sum(r['correct'] for r in left[key].values())-sum(r['correct'] for r in right[key].values()))/4
    return result

def bootstrap(values):
    rng=random.Random(2026);n=len(values)
    distribution=sorted(sum(rng.choices(values,k=n))/n for _ in range(10000))
    return [100*distribution[int(.025*9999)],100*distribution[int(.975*9999)]]

def analyze(work):
    core,dep,plan=guard(work,True)
    groups={};result={'scope':'exploratory follow-up on already observed benchmarks','plan_sha256':sha(work/'plan.json'),
        'metrics':[],'paired':[],'missing':[],'interpretation':'No B4 conclusion until all paired outcomes are available. No automatic retuning.'}
    for seed in [42,43]:
        for ds,file in [('math','math500.jsonl'),('ood','ood128.jsonl')]:
            path=work/f'scores/B4-seed{seed}/{ds}.jsonl'
            if not path.exists():result['missing'].append(str(path));continue
            meta=read(path.with_suffix('.meta.json'))
            if meta['score_sha256']!=sha(path) or meta['plan_sha256']!=sha(work/'plan.json'):raise ValueError('B4 result changed')
            groups[('B4',seed,ds)]=core.validate_scores(path,core.rows(core.ROOT/'data'/file))
            data=core.rows(path);lengths=sorted(r['response_tokens'] for r in data)
            result['metrics'].append(dict(method='B4',seed=seed,dataset=ds,**core.metrics(groups[('B4',seed,ds)]),
                response_tokens_p50=lengths[len(lengths)//2],response_tokens_p95=lengths[int(.95*(len(lengths)-1))],
                length_cap_rate=sum(r['finish_reason']=='length' for r in data)/len(data)))
    if result['missing']:
        result['scope']='INCOMPLETE; no support decision';write(work/'exports/B4_analysis.json',result);print(result['scope']);return
    for ref in plan['reference_files']:
        dataset=core.ROOT/'data'/('math500.jsonl' if ref['dataset']=='math' else 'ood128.jsonl')
        groups[(ref['method'],ref['seed'],ref['dataset'])]=core.validate_scores(ref['file'],core.rows(dataset))
    for ds in ['math','ood']:
        for other in ['B1','B3','B0','B2']:
            per_seed=[];all_diff=[]
            for seed in [42,43]:
                d=paired_difference(core,groups[('B4',seed,ds)],groups[(other,seed,ds)])
                point=100*sum(d.values())/len(d);per_seed.append(point);all_diff.append(d)
                result['paired'].append({'dataset':ds,'comparison':'B4-'+other,'seed':seed,'difference_pp':point,
                    'question_bootstrap_95ci_pp':bootstrap(list(d.values()))})
            joint=[(all_diff[0][key]+all_diff[1][key])/2 for key in all_diff[0]]
            record={'dataset':ds,'comparison':'B4-'+other,'seed':'42+43 conditional',
                'difference_pp':100*sum(joint)/len(joint),'question_bootstrap_95ci_pp':bootstrap(joint)}
            result['paired'].append(record)
            if ds=='math' and other=='B1':
                support=all(v>0 for v in per_seed) and record['difference_pp']>=1.0 and record['question_bootstrap_95ci_pp'][0]>0
                result['primary_decision']={'rule':plan['protocol']['primary']['support_rule'],'support':support,
                    'seed_differences_pp':per_seed,'joint':record,
                    'meaning':'Preliminary support that probability-to-token alignment hurts this setting' if support else 'Evidence insufficient under the pre-registered rule; retain limited/negative B2 finding'}
    result['limitations']=['Post-hoc mechanism follow-up; these benchmarks were already inspected for B0-B3.',
        'Only two training/permutation streams; intervals describe question uncertainty conditional on them.',
        'Within-forward weight multiset is preserved, not the entire trajectories, gradient norms or AdamW updates.',
        'A non-significant B4-B3 difference is not proof of equivalence.', 'No new IFEval, large-k, data/model sweep or permutation-seed search was run.']
    write(work/'exports/B4_analysis.json',result)
    print(json.dumps(result['primary_decision'],ensure_ascii=False,indent=2));print('RESULT',work/'exports/B4_analysis.json')

def backup(work):
    import tarfile
    guard(work)
    path=work/'exports'/('B4-only-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S')+'.tar.gz')
    if path.exists():raise FileExistsError(path)
    with tarfile.open(path,'x:gz') as archive:
        for name in ['plan.json','deployment.json','code','configs','runs','scores','logs','evidence']:
            archive.add(work/name,arcname=name)
        for name in ['b4.py','b4_loss.py','b4.sh','preregister.json','DESIGN_中文.md','RUN_机房.md','tests']:
            archive.add(ROOT/name,arcname='addon/'+name)
        analysis=work/'exports/B4_analysis.json'
        if analysis.exists():archive.add(analysis,arcname='exports/B4_analysis.json')
    path.with_name(path.name+'.sha256').write_text(sha(path)+'  '+path.name+'\n')
    print('BACKUP',path,'SHA256',sha(path));print('Copy it to a second physical destination. Original B6 results are not included or modified.')

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--work',type=Path,default=DEFAULT_WORK)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('--base-code',type=Path,default=Path.home()/'B6_Ready');p.add_argument('--base-run',type=Path,default=Path.home()/'work/b6-study')
    p.add_argument('--budget-hours',type=int,choices=[1,2,3,4],default=3);p.add_argument('--sft-python');p.add_argument('--eval-python');p.add_argument('--student',type=Path)
    p=sub.add_parser('selftest');p.add_argument('--base-code',type=Path,default=Path.home()/'B6_Ready');p.add_argument('--python',default=sys.executable)
    p=sub.add_parser('check');p.add_argument('--cpu-only',action='store_true')
    sub.add_parser('smoke');sub.add_parser('run');sub.add_parser('evaluate');sub.add_parser('analyze');sub.add_parser('backup')
    p=sub.add_parser('train');p.add_argument('--seed',type=int,choices=[42,43],required=True);p.add_argument('--resume',type=Path)
    a=parser.parse_args(argv)
    if a.command=='prepare':return prepare(a)
    if a.command=='selftest':return selftest(a.base_code,a.python)
    work=a.work.expanduser().resolve();guard(work)
    import fcntl
    with (work/'.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another B4 command is active')
        if a.command=='check':check(work,a.cpu_only)
        elif a.command=='smoke':train(work,42,True)
        elif a.command=='train':train(work,a.seed,resume=a.resume)
        elif a.command in ['run','evaluate']:
            if a.command=='run':
                train(work,42);train(work,43)
            for seed in [42,43]:
                for ds in ['math','ood']:score(work,seed,ds)
            analyze(work)
        elif a.command=='analyze':analyze(work)
        elif a.command=='backup':backup(work)

if __name__=='__main__':
    try:main()
    except (ValueError,RuntimeError,FileNotFoundError,FileExistsError) as exc:raise SystemExit('STOP: '+str(exc))
