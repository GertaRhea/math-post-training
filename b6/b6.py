#!/usr/bin/env python3
"""B6 workstation CLI. All writes stay in its new workspace; source/backups are inputs."""
import argparse
import contextlib
import datetime
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from b6core import (ROOT, PANEL_SHA, STUDENT_REV, read_json, rows, sha, write_json,
                    validate_package, validate_scores, metrics, dataset_file,
                    code_sha, data_signature, train_config, run_key, assert_freeze)
DEFAULT_WORK = Path.home()/'work/b6-study'


def candidate(candidates, label, predicate):
    for p in candidates:
        if p:
            path = Path(p).expanduser().absolute()
            if predicate(path):
                return str(path)
    raise ValueError('Cannot locate '+label+'; supply its explicit setup option')


def setup(a):
    validate_package()
    p2 = a.p2.expanduser().resolve()
    backup = a.backup.expanduser().resolve() if a.backup else None
    if backup and not (backup/'project2/booking-run/sft/summary.json').is_file():
        raise ValueError('--backup must be the Part2 backup ROOT containing project2/booking-run/sft/summary.json; check the mounted USB path')
    if not (p2/'assets/math.jsonl').is_file() or not (p2/'schema_sft.py').is_file():
        raise ValueError('--p2 must be the course project2 directory with assets/')
    if sha(p2/'data/math-panel.jsonl') != PANEL_SHA or sha(p2/'assets/math.jsonl') != sha(ROOT/'data/math500.jsonl'):
        raise ValueError('Course training/benchmark data differs from the packaged protocol')
    work = a.workspace.expanduser().resolve()
    if work == p2 or work.is_relative_to(p2) or (backup and (work == backup or work.is_relative_to(backup))):
        raise ValueError('Workspace must be outside the original project and backup')
    shared = (p2/'.project2').resolve() if (p2/'.project2').exists() else None
    roots = [shared,p2,Path('/opt/dda5001/project2')]
    student = candidate([a.student, *(r/'models/student' for r in roots if r), backup/'models/student' if backup else None],
                        'student snapshot',lambda p:(p/'config.json').is_file() and (p/'tokenizer.json').is_file())
    config = read_json(Path(student)/'config.json')
    if config.get('model_type') != 'qwen3' or config.get('num_hidden_layers') != 28:
        raise ValueError('Expected Qwen3-1.7B snapshot')
    sft = candidate([a.sft_python,*(r/'env/sft/bin/python' for r in roots if r)],'SFT interpreter',lambda p:p.is_file())
    ev = candidate([a.eval_python,*(r/'env/eval/bin/python' for r in roots if r)],'eval interpreter',lambda p:p.is_file())
    if backup:
        m = backup/'environment/metadata.json'
        if m.exists() and read_json(m)['student']['revision'] != STUDENT_REV:
            raise ValueError('Backup uses a different student revision')
    signature = {'revision':STUDENT_REV, **{f:sha(Path(student)/f) for f in ['config.json','tokenizer.json','tokenizer_config.json','model.safetensors.index.json']}}
    model_index = read_json(Path(student)/'model.safetensors.index.json')
    shard_names=sorted(set(model_index['weight_map'].values()))
    if any(not (Path(student)/name).is_file() for name in shard_names):
        raise ValueError('Missing student weight shard')
    print('Hashing student weight shards once for exact baseline/two-workstation identity...',flush=True)
    signature['model_weight_sha256']={name:sha(Path(student)/name) for name in shard_names}
    if backup and (backup/'SHA256SUMS.txt').exists():
        saved={}
        for line in (backup/'SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines():
            if line.strip():
                digest,name=line.split(None,1);saved[name.strip().lstrip('*')]=digest
        for name,digest in signature['model_weight_sha256'].items():
            expected=saved.get('models/student/'+name)
            if expected is None or expected!=digest:
                raise ValueError('Student weight differs from completed 5001 backup: '+name)

    source_run = (backup/'project2/booking-run') if backup else (p2/'booking-run')
    dep = {'workspace':str(work),'p2':str(p2),'backup':str(backup) if backup else None,
           'student':student,'student_signature':signature,'sft_python':sft,'eval_python':ev,
           'source_run':str(source_run),'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    if (work/'deployment.json').exists():
        existing=read_json(work/'deployment.json')
        if any(existing[k]!=dep[k] for k in dep if k!='created_utc'):
            raise ValueError('Workspace already has another deployment; choose a fresh --workspace')
        print('Deployment already configured:',work)
        return
    work.mkdir(parents=True,exist_ok=False)
    for name in ['configs','runs','scores','imports','evidence','tmp','cache','exports','eval_views','logs']:
        (work/name).mkdir()
    write_json(work/'deployment.json',dep,exclusive=True)
    (work/'DEPLOYED_FROM.txt').write_text(str(ROOT)+'\n')
    print('SETUP COMPLETE:',work)
    print('Existing 5001 source/backup kept read-only. Next: bash b6.sh check')


def environment(dep):
    work=Path(dep['workspace'])
    env=dict(os.environ)
    env.update(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',
        VLLM_NO_USAGE_STATS='1',P2_STUDENT=dep['student'],
        XDG_CACHE_HOME=str(work/'cache'),HF_HOME=str(work/'cache/hf'),
        TRITON_CACHE_DIR=str(work/'cache/triton'),CUDA_CACHE_PATH=str(work/'cache/cuda'),
        TMPDIR=str(work/'tmp'),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        VLLM_WORKER_MULTIPROC_METHOD='spawn',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    env.pop('P2_STUDENT_TOKENIZER',None)
    env.pop('PYTHONPATH',None)
    return env


def run_process(cmd, dep, name, *, gpu=False):
    work=Path(dep['workspace'])
    timeout=None
    if gpu:
        busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        if busy:
            raise RuntimeError('GPU is busy; do not terminate other users jobs: '+busy)
        clock=work/'evidence/session_clock.json'
        if not clock.exists():
            write_json(clock,{'start_epoch':time.time(),'limit_hours':10,'backup_reserve_hours':1},exclusive=True)
        session=read_json(clock)
        remaining=session['limit_hours']*3600-(time.time()-session['start_epoch'])
        if remaining<3600+300:
            raise RuntimeError('Time stop line: reserve the last hour for backup; no new GPU job')
        timeout=max(1,remaining-3600)
    log=work/'logs'/f'{name}-{time.time_ns()}.log'
    started=time.time()
    print('RUN',name,'| log:',log,flush=True)
    interrupted=False
    code=-1
    with log.open('x') as output:
        process=subprocess.Popen([str(x) for x in cmd],cwd=ROOT,env=environment(dep),stdout=output,
                                 stderr=subprocess.STDOUT,start_new_session=True)
        try:
            code=process.wait(timeout=timeout)
        except (KeyboardInterrupt,subprocess.TimeoutExpired):
            interrupted=True
            os.killpg(process.pid,signal.SIGINT)
            try: process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGTERM)
                try: process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGKILL);process.wait()
            code=process.returncode
    with (work/'evidence/timing.jsonl').open('a') as f:
        f.write(json.dumps({'name':name,'command':[str(x) for x in cmd], 'log':str(log),
            'start_epoch':started,'wall_seconds':time.time()-started,'exit_code':code,'gpu_job':gpu})+'\n')
    if interrupted:
        raise RuntimeError('Interrupted safely; inspect log/checkpoints/partial before repeating')
    if code:
        print(log.read_text(errors='replace')[-8000:])
        raise RuntimeError(f'{name} failed with exit {code}; details in {log}')
    print('DONE',name,flush=True)
    return log


def check(dep):
    validate_package()
    work=Path(dep['workspace'])
    version_code=r'''import importlib.metadata as m,json,torch,sys
role=sys.argv[1]
required={'transformers':'4.57.3','peft':'0.18.1'}
if role=='sft': required.update(torch='2.9.1',trl='0.25.1',datasets='4.0.0',accelerate='1.12.0')
else: required.update(vllm='0.12.0',**{'math-verify':'0.9.0'})
versions={k:m.version(k) for k in required}
assert all(versions[k].split('+')[0]==v for k,v in required.items()),versions
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA/BF16 unavailable'
assert torch.cuda.device_count()==1,'Expose one assigned GPU using CUDA_VISIBLE_DEVICES'
if role=='sft':
 from trl import SFTConfig
 from trl.trainer.sft_trainer import dft_loss
else:
 from vllm import LLM,SamplingParams
 import math_verify
print(json.dumps({'role':role,'versions':versions,'gpu':torch.cuda.get_device_name(),'cuda':torch.version.cuda}))'''
    for role in ['sft','eval']:
        log=run_process([dep[role+'_python'],'-c',version_code,role],dep,'preflight-'+role)
        print(log.read_text().strip()[-2500:])
    run_process([dep['sft_python'],'-m','unittest','discover','-s',str(ROOT/'tests'),'-v'],dep,'cpu-contract-tests')
    import_baseline(dep)
    free=shutil.disk_usage(work).free/2**30
    if free<20:
        raise RuntimeError(f'Only {free:.1f} GiB free; need at least 20 GiB')
    print('CHECK PASS: data, versions, loss tests and baseline validated; no model training executed.')


def import_baseline(dep):
    work=Path(dep['workspace']); source=Path(dep['source_run'])
    summary_path=source/'sft/summary.json'
    if not summary_path.exists():
        print('No prior SFT baseline found: seed42 B0 will be trained afresh.')
        return False
    if dep.get('backup') and (Path(dep['backup'])/'SHA256SUMS.txt').exists():
        expected_backup={}
        for line in (Path(dep['backup'])/'SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines():
            if line.strip():
                digest,name=line.split(None,1);expected_backup[name.strip().lstrip('*')]=digest
        required=[summary_path,source/'sft/adapter/adapter_config.json',source/'sft/adapter/adapter_model.safetensors']
        required += [file for file in (source/'scores').glob('sft-*.jsonl')]
        for file in required:
            relative=str(file.relative_to(Path(dep['backup']))).replace(os.sep,'/')
            if expected_backup.get(relative)!=sha(file):raise ValueError('Backup checksum mismatch: '+relative)
    summary=read_json(summary_path)
    expected={'questions':160,'panel_sha256':PANEL_SHA,'steps':64,'lr':1e-5,'batch':8,'seed':42,'thinking':False}
    if any(summary.get(k)!=v for k,v in expected.items()) or sha(source/'data/math-panel.jsonl')!=PANEL_SHA:
        raise ValueError('Prior SFT does not match B0 protocol; use a new workspace without this backup, or fix the source')
    adapter=source/'sft/adapter'; config=read_json(adapter/'adapter_config.json')
    if (config['r'],config['lora_alpha'],config['lora_dropout'])!=(16,32,0) or set(config['target_modules'])!={'q_proj','k_proj','v_proj','o_proj'}:
        raise ValueError('Prior adapter LoRA configuration mismatch')
    if (adapter/'tokenizer.json').exists() and sha(adapter/'tokenizer.json')!=dep['student_signature']['tokenizer.json']:
        raise ValueError('Prior SFT tokenizer vocabulary differs from this student snapshot')
    if not (adapter/'adapter_model.safetensors').is_file():
        raise FileNotFoundError('Missing original SFT adapter')
    dest=work/'imports/B0-seed42'
    receipt={'source':str(source),'source_summary_sha256':sha(summary_path),
             'adapter_sha256':sha(adapter/'adapter_model.safetensors'),'adapter_config_sha256':sha(adapter/'adapter_config.json'),'student_signature':dep['student_signature']}
    if dest.exists():
        if read_json(dest/'receipt.json')!=receipt or sha(dest/'adapter/adapter_model.safetensors')!=receipt['adapter_sha256'] or sha(dest/'adapter/adapter_config.json')!=receipt['adapter_config_sha256']:
            raise ValueError('Baseline import identity changed')
    else:
        dest.mkdir();shutil.copytree(adapter,dest/'adapter');shutil.copy2(summary_path,dest/'source_summary.json')
        write_json(dest/'receipt.json',receipt,exclusive=True)
    for name,task in [('math','math'),('ifeval','ifeval')]:
        src=source/f'scores/sft-{task}.jsonl'
        if not src.exists():
            continue
        dataset=rows(dataset_file(name,dep));validate_scores(src,dataset,task=task)
        directory=work/'scores/B0-seed42';directory.mkdir(exist_ok=True)
        out=directory/f'{name}.jsonl'
        if out.exists():
            if sha(out)!=sha(src):raise ValueError('Imported scores changed')
        else:shutil.copy2(src,out)
        meta={'method':'B0','train_seed':42,'dataset':name,'samples':4,'adapter_sha256':receipt['adapter_sha256'],'adapter_config_sha256':receipt['adapter_config_sha256'],
              'dataset_sha256':sha(dataset_file(name,dep)),'score_sha256':sha(out),'inherited':True,'file':str(out)}
        if not out.with_suffix('.meta.json').exists():write_json(out.with_suffix('.meta.json'),meta,exclusive=True)
    print('REUSED B0 seed42: original adapter and matching final evaluation files.')
    return True


def location(dep,method,seed,lam=.1,smoke=False):
    if method=='B0' and seed==42 and not smoke and (Path(dep['workspace'])/'imports/B0-seed42/receipt.json').exists():
        return Path(dep['workspace'])/'imports/B0-seed42'
    return Path(dep['workspace'])/'runs'/run_key(train_config(method,seed,lam,smoke=smoke))


def train(dep,method,seed,lam=.1,smoke=False,resume=None):
    cfg=train_config(method,seed,lam,smoke=smoke)
    out=location(dep,method,seed,lam,smoke)
    if out.parent.name=='imports':return out
    config_path=Path(dep['workspace'])/'configs'/(run_key(cfg)+'.json')
    if config_path.exists() and read_json(config_path)!=cfg:raise ValueError('Run configuration changed')
    if not config_path.exists():write_json(config_path,cfg,exclusive=True)
    if (out/'summary.json').exists():
        summary=read_json(out/'summary.json')
        if any(summary.get(k)!=v for k,v in cfg.items()):raise ValueError('Completed run config mismatch')
        if summary['student_signature']!=dep['student_signature'] or summary['global_step']!=cfg['steps']:
            raise ValueError('Completed run identity/steps mismatch')
        if summary['adapter_sha256']!=sha(out/'adapter/adapter_model.safetensors') or summary['adapter_config_sha256']!=sha(out/'adapter/adapter_config.json'):
            raise ValueError('Completed adapter changed')
        print('SKIP verified complete run:',out.name);return out
    command=[dep['sft_python'],ROOT/'train_b6.py','--config',config_path,'--deployment',Path(dep['workspace'])/'deployment.json','--out',out]
    if resume:command+=['--resume',Path(resume).resolve()]
    elif out.exists():raise ValueError(f'Incomplete run exists: {out}; inspect it and pass --resume with a full checkpoint, or use a fresh workspace')
    run_process(command,dep,'train-'+out.name,gpu=True)
    return out


def score(dep,method,seed,dataset,lam=.1, *, greedy=False,batch=32):
    run=location(dep,method,seed,lam)
    if not (run/'adapter/adapter_model.safetensors').exists():raise ValueError('Missing trained adapter: '+str(run))
    samples=1 if greedy else 4
    view_name='dev-'+run.name if greedy else dataset
    directory=Path(dep['workspace'])/'scores'/run.name
    directory.mkdir(exist_ok=True)
    out=directory/(view_name+'.jsonl')
    source=dataset_file(dataset,dep);data=rows(source);task='ifeval' if dataset=='ifeval' else 'math'
    identity={'method':method,'train_seed':seed,'dataset':dataset,'samples':samples,
              'adapter_sha256':sha(run/'adapter/adapter_model.safetensors'),'adapter_config_sha256':sha(run/'adapter/adapter_config.json'),'dataset_sha256':sha(source)}
    if out.exists():
        meta=read_json(out.with_suffix('.meta.json'))
        if any(meta.get(k)!=v for k,v in identity.items()) or meta['score_sha256']!=sha(out):raise ValueError('Score identity mismatch')
        groups=validate_scores(out,data,samples=samples,task=task)
        print('SKIP verified scores:',out.name)
        return metrics(groups)
    if out.with_suffix('.partial').exists():
        raise ValueError(f'Partial evaluation exists at {out.with_suffix(".partial")}; preserve it and inspect before rerunning in a fresh workspace')
    view=Path(dep['workspace'])/'eval_views'/(run.name+'-'+dataset)
    if not view.exists():
        (view/'assets').mkdir(parents=True)
        for file in ['common.py','evaluate.py']:
            shutil.copy2(ROOT/'protocol'/file,view/file)
        if task=='math':shutil.copy2(source,view/'assets/math.jsonl')
        else:
            shutil.copy2(source,view/'assets/ifeval.jsonl')
            for name in ['instruction_following_eval','nltk']:
                (view/'assets'/name).symlink_to((Path(dep['p2'])/'assets'/name).resolve(),target_is_directory=True)
    # Existing evaluator uses relative assets. A tiny subprocess wrapper changes cwd only in its process.
    command=[dep['eval_python'],'-c','import os,runpy,sys; os.chdir(sys.argv.pop(1)); runpy.run_path("evaluate.py",run_name="__main__")',str(view),
             'sft',task,'--adapter',str(run/'adapter'),'--out',str(out),'--samples',str(samples),'--seed','42',
             '--tokens',str(3072 if task=='ifeval' else 4096),'--batch',str(batch)]
    run_process(command,dep,'eval-'+run.name+'-'+view_name,gpu=True)
    groups=validate_scores(out,data,samples=samples,task=task)
    write_json(out.with_suffix('.meta.json'),dict(identity,score_sha256=sha(out),inherited=False,file=str(out)),exclusive=True)
    return metrics(groups)


def freeze(dep,lam,decision,*,source=None):
    target=Path(dep['workspace'])/'evidence/freeze.json'
    if source:
        result=assert_freeze(read_json(source),dep)
    else:
        result={'lambda':lam,'step':64,'eval_seed':42,'code_sha256':code_sha(),'data_sha256':data_signature(),
                'student_signature':dep['student_signature'],'decision':decision,
                'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    if target.exists():
        if read_json(target)!=result:raise ValueError('Final protocol already frozen; do not retune after final evaluation')
    else:write_json(target,result,exclusive=True)
    return result


def pilot(dep,allow_alt=False):
    target=Path(dep['workspace'])/'evidence/freeze.json'
    if target.exists():
        assert_freeze(read_json(target),dep);print('Already frozen:',target);return
    if list((Path(dep['workspace'])/'scores').glob('B[123]*/math.jsonl')):
        raise ValueError('Final scores exist before freeze; do not select on final tests')
    import_baseline(dep)
    dev={}
    for method in ['B0','B1','B2','B3']:
        train(dep,method,42)
        dev[method]=score(dep,method,42,'dev',greedy=True)
    chosen=.1
    trigger=round(64*(dev['B1']['pass@1']-dev['B2']['pass@1']))>=2
    probes=rows(location(dep,'B2',42)/'probes.jsonl')
    tail_present=probes[-1]['fraction_p_lt_0_01']>=.01
    if allow_alt and trigger and tail_present:
        train(dep,'B2',42,.25)
        dev['B2-alt']=score(dep,'B2',42,'dev',.25,greedy=True)
        if round(64*(dev['B2-alt']['pass@1']-dev['B2']['pass@1']))>=2 and round(64*(dev['B1']['pass@1']-dev['B2-alt']['pass@1']))<=1:
            chosen=.25
    decision={'development_only':True,'dev_metrics':dev,'alt_allowed_by_user':allow_alt,'alt_dev_threshold_triggered':trigger,'low_confidence_target_fraction':probes[-1]['fraction_p_lt_0_01'],'tail_probe_gate':tail_present,
              'note':'No final MATH/OOD/IFEval score was used for selection. Loss/probe diagnostics require interpretation.'}
    freeze(dep,chosen,decision)
    print('FROZEN lambda=',chosen,'; copy this file to workstation B:',target)


def final(dep,seed,ifeval=False,batch=32):
    protocol=assert_freeze(read_json(Path(dep['workspace'])/'evidence/freeze.json'),dep)
    for method in ['B0','B1','B2','B3']:
        lam=protocol['lambda'] if method=='B2' else .1
        train(dep,method,seed,lam)
        for dataset in ['math','ood']+(['ifeval'] if ifeval else []):
            score(dep,method,seed,dataset,lam,batch=batch)
    print('FINAL seed',seed,'complete. Run analyze and backup; no assignment was submitted.')


def backup(dep):
    import tarfile
    work=Path(dep['workspace'])
    destination=work/'exports'/('B6-results-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S')+'.tar.gz')
    if destination.exists():raise FileExistsError(destination)
    with tarfile.open(destination,'x:gz') as archive:
        for name in ['deployment.json','DEPLOYED_FROM.txt','configs','runs','scores','imports','evidence','logs']:
            archive.add(work/name,arcname=name)
        for name in ['b6.py','b6core.py','train_b6.py','losses.py','analyze.py','make_data.py','b6.sh','README_机房运行.md','THIRD_PARTY.md','data','protocol','tests']:
            archive.add(ROOT/name,arcname='code/'+name)
    destination.with_suffix(destination.suffix+'.sha256').write_text(sha(destination)+'  '+destination.name+'\n')
    print('BACKUP',destination,'SHA256',sha(destination))
    print('Copy this archive AND its .sha256 to a second physical destination before leaving.')


def merge(dep,source):
    source=source.expanduser().resolve();work=Path(dep['workspace'])
    if source==work:raise ValueError('Cannot merge a workspace into itself')
    other=read_json(source/'deployment.json')
    if other['student_signature']!=dep['student_signature']:raise ValueError('Other workstation student differs')
    their=assert_freeze(read_json(source/'evidence/freeze.json'),dep)
    ours=assert_freeze(read_json(work/'evidence/freeze.json'),dep)
    if their!=ours:raise ValueError('Both stations must use exactly the same copied freeze.json')
    def copy_verified(src,dst):
        if not src.exists():return
        if dst.exists():
            if src.is_file():
                if sha(src)!=sha(dst):raise ValueError('Merge conflict: '+str(dst))
            else:
                left={str(p.relative_to(src)):sha(p) for p in src.rglob('*') if p.is_file()}
                right={str(p.relative_to(dst)):sha(p) for p in dst.rglob('*') if p.is_file()}
                if left!=right:raise ValueError('Merge conflict: '+str(dst))
            return
        if src.is_dir():shutil.copytree(src,dst)
        else:dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    copied=[]
    for method in ['B0','B1','B2','B3']:
        cfg=train_config(method,43,ours['lambda'] if method=='B2' else .1)
        key=run_key(cfg);run=source/'runs'/key
        if not (run/'summary.json').exists():continue
        summary=read_json(run/'summary.json')
        if any(summary.get(k)!=v for k,v in cfg.items()) or summary['global_step']!=64:raise ValueError('Other run identity mismatch')
        if summary['adapter_sha256']!=sha(run/'adapter/adapter_model.safetensors'):raise ValueError('Other adapter changed')
        copy_verified(run,work/'runs'/key)
        copy_verified(source/'configs'/(key+'.json'),work/'configs'/(key+'.json'))
        copy_verified(source/'scores'/key,work/'scores'/key)
        copied.append(key)
    if not copied:raise ValueError('No complete seed43 runs found')
    provenance=work/'imports/workstation_B'
    provenance.mkdir(exist_ok=True)
    copy_verified(source/'deployment.json',provenance/'deployment.json')
    copy_verified(source/'evidence/timing.jsonl',provenance/'timing.jsonl')
    print('MERGED',copied,'; no existing differing file was overwritten. Run analyze next.')


def new_session(dep,hours):
    work=Path(dep['workspace']);clock=work/'evidence/session_clock.json'
    if clock.exists():
        old=read_json(clock)
        zone=datetime.timezone(datetime.timedelta(hours=8))
        old_day=datetime.datetime.fromtimestamp(old['start_epoch'],zone).date()
        if datetime.datetime.now(zone).date()<=old_day:
            raise ValueError('Cannot reset the ten-hour budget within the same China calendar day')
        clock.rename(clock.with_name('session_clock-'+str(int(old['start_epoch']))+'.json'))
    write_json(clock,{'start_epoch':time.time(),'limit_hours':hours,'backup_reserve_hours':1},exclusive=True)
    print('NEW BOOKING CLOCK:',hours,'hours; final hour reserved for backup.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',type=Path,default=DEFAULT_WORK)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('setup',help='Resolve existing assets/interpreters, create a fresh workspace; no install/training')
    p.add_argument('--p2',type=Path,default=Path.home()/'work/project2')
    p.add_argument('--backup',type=Path)
    for name in ['student','sft-python','eval-python']:p.add_argument('--'+name)
    sub.add_parser('check',help='Pinned imports and CPU contract tests, GPU availability, import baseline; no real training')
    sub.add_parser('smoke',help='Two-step GPU SMOKE, distinct output; not a formal result')
    p=sub.add_parser('pilot',help='Train seed42, score only development data, freeze lambda')
    p.add_argument('--allow-alt',action='store_true',help='Allow exactly one lambda=.25 candidate, only if dev threshold triggers')
    p=sub.add_parser('train',help='One method/seed, explicit resume of incomplete full checkpoints')
    p.add_argument('--method',choices=['B0','B1','B2','B3'],required=True);p.add_argument('--seed',type=int,choices=[42,43],required=True)
    p.add_argument('--resume',type=Path)
    p=sub.add_parser('adopt-freeze',help='Import workstation A freeze; data/code/model identity must match')
    p.add_argument('file',type=Path)
    p=sub.add_parser('final',help='Finish required models and evaluate final MATH500/OOD128')
    p.add_argument('--seed',type=int,choices=[42,43],required=True);p.add_argument('--ifeval',action='store_true');p.add_argument('--batch',type=int,choices=[8,16,32],default=32)
    p=sub.add_parser('analyze',help='Paired effects and question bootstrap; after final protocol freeze')
    p.add_argument('--repeats',type=int,default=10000)
    p=sub.add_parser('merge',help='Import complete seed43 runs from workstation B or its extracted backup')
    p.add_argument('--from-workspace',type=Path,required=True)
    p=sub.add_parser('new-session',help='Explicit next-day booking clock; cannot reset within the same China day')
    p.add_argument('--hours',type=int,choices=[5,10],required=True)
    sub.add_parser('backup',help='Archive models/adapters/results/state, excluding base weights/cache')
    args=parser.parse_args()
    if args.command=='setup':return setup(args)
    work=args.workspace.expanduser().resolve()
    dep=read_json(work/'deployment.json')
    if Path(dep['workspace'])!=work:raise ValueError('Workspace location changed; keep paths stable or set up a fresh workspace')
    import fcntl
    with (work/'.b6.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another B6 command is active in this workspace')
        validate_package()
        if args.command=='check':check(dep)
        elif args.command=='smoke':train(dep,'B2',42,smoke=True)
        elif args.command=='pilot':pilot(dep,args.allow_alt)
        elif args.command=='adopt-freeze':freeze(dep,None,None,source=args.file)
        elif args.command=='train':
            lam=.1
            if args.method=='B2':
                if (work/'evidence/freeze.json').exists():lam=assert_freeze(read_json(work/'evidence/freeze.json'),dep)['lambda']
                elif args.seed==42:
                    lam=read_json(args.resume.parent/'run_config.json')['lambda'] if args.resume else .1
                    if lam not in [.1,.25]:raise ValueError('Only the pre-registered two candidates are allowed')
                else:raise ValueError('Seed43 B2 requires the copied freeze.json first')
            train(dep,args.method,args.seed,lam,resume=args.resume)
        elif args.command=='final':final(dep,args.seed,args.ifeval,args.batch)
        elif args.command=='analyze':
            run_process([sys.executable,ROOT/'analyze.py','--workspace',work,'--repeats',str(args.repeats)],dep,'paired-analysis')
        elif args.command=='new-session':new_session(dep,args.hours)
        elif args.command=='merge':merge(dep,args.from_workspace)
        elif args.command=='backup':backup(dep)

if __name__=='__main__':
    try:main()
    except (ValueError,FileNotFoundError,FileExistsError,RuntimeError) as exc:
        raise SystemExit('STOP: '+str(exc))
