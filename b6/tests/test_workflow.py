"""Filesystem/orchestration fixtures only. Every model/score here is SYNTHETIC."""
import argparse
import contextlib
import io
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from b6core import ROOT,PANEL_SHA,POLICY,rows,sha,eval_seed,write_json,read_json
from b6 import setup,import_baseline,score,freeze,backup

class WorkflowContracts(unittest.TestCase):
    def fixture(self,root):
        p2=root/'original/project2';backup=root/'backup';student=root/'student'
        (p2/'assets').mkdir(parents=True);(p2/'data').mkdir()
        shutil.copy2(ROOT/'data/train160.jsonl',p2/'data/math-panel.jsonl')
        shutil.copy2(ROOT/'data/math500.jsonl',p2/'assets/math.jsonl')
        (p2/'schema_sft.py').write_text('# SYNTHETIC: never execute\n')
        ifeval=[{'key':i,'prompt':f'SYNTHETIC fixture {i}'} for i in range(541)]
        import json
        (p2/'assets/ifeval.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in ifeval))
        student.mkdir();write_json(student/'config.json',{'model_type':'qwen3','num_hidden_layers':28})
        for name in ['tokenizer.json','tokenizer_config.json']:write_json(student/name,{'fixture':'SYNTHETIC'})
        write_json(student/'model.safetensors.index.json',{'weight_map':{'SYNTHETIC':'fake.safetensors'}})
        (student/'fake.safetensors').write_text('SYNTHETIC ONLY: not a model')
        run=backup/'project2/booking-run'
        (run/'data').mkdir(parents=True);shutil.copy2(ROOT/'data/train160.jsonl',run/'data/math-panel.jsonl')
        (run/'sft/adapter').mkdir(parents=True)
        write_json(run/'sft/adapter/adapter_config.json',dict(r=16,lora_alpha=32,lora_dropout=0,target_modules=['q_proj','k_proj','v_proj','o_proj']))
        (run/'sft/adapter/adapter_model.safetensors').write_text('SYNTHETIC ONLY: not a model')
        write_json(run/'sft/summary.json',dict(questions=160,panel_sha256=PANEL_SHA,steps=64,lr=1e-5,batch=8,seed=42,thinking=False,wall_seconds=1,peak_cuda_gib=0))
        (run/'scores').mkdir()
        for name,data,key,budget in [('math',rows(ROOT/'data/math500.jsonl'),'unique_id',4096),('ifeval',ifeval,'key',3072)]:
            result=[]
            for i,row in enumerate(data):
                for draw in range(4):result.append(dict(id=row[key],draw=draw,seed=eval_seed(i,draw,benchmark=name),
                    correct=False,variant='sft',benchmark=name,budget=budget,sampling=POLICY,
                    prompt='SYNTHETIC fixture',response='SYNTHETIC',response_tokens=1,finish_reason='stop'))
            (run/f'scores/sft-{name}.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in result))
        a=argparse.Namespace(p2=p2,backup=backup,workspace=root/'b6-work',student=str(student),sft_python=sys.executable,eval_python=sys.executable)
        return a
    def snapshots(self,root):return {str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()}
    def test_setup_import_reuse_source_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=self.fixture(root)
            before=self.snapshots(a.p2);backup_before=self.snapshots(a.backup)
            with contextlib.redirect_stdout(io.StringIO()):
                setup(a);setup(a)
                dep=read_json(a.workspace/'deployment.json');self.assertTrue(import_baseline(dep));self.assertTrue(import_baseline(dep))
                result=score(dep,'B0',42,'math')
                freeze(dep,.1,{'test':'SYNTHETIC'})
            self.assertEqual(result['questions'],500)
            self.assertEqual(before,self.snapshots(a.p2));self.assertEqual(backup_before,self.snapshots(a.backup))
            (a.workspace/'imports/B0-seed42/adapter/adapter_config.json').write_text('{}')
            with self.assertRaises(ValueError):import_baseline(dep)
    def test_backup_contains_every_runtime_source(self):
        import tarfile
        with tempfile.TemporaryDirectory() as d:
            a=self.fixture(Path(d))
            with contextlib.redirect_stdout(io.StringIO()):
                setup(a);dep=read_json(a.workspace/'deployment.json');import_baseline(dep);freeze(dep,.1,{'test':'SYNTHETIC'});backup(dep)
            archive=next((a.workspace/'exports').glob('*.tar.gz'))
            with tarfile.open(archive) as tar:
                for file in [*ROOT.glob('*.py'),*ROOT.glob('*.sh'),*ROOT.glob('protocol/*.py')]:
                    packed=tar.extractfile('code/'+str(file.relative_to(ROOT))).read()
                    self.assertEqual(packed,file.read_bytes())
    def test_explicit_backup_typo_is_not_silent_fresh_training(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.fixture(Path(d));a.backup=Path(d)/'missing-usb-folder'
            with self.assertRaises(ValueError):setup(a)
    def test_no_output_inside_original(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.fixture(Path(d));a.workspace=a.p2/'forbidden'
            with self.assertRaises(ValueError):setup(a)
    def test_wrong_legacy_seed_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.fixture(Path(d))
            with contextlib.redirect_stdout(io.StringIO()):setup(a)
            p=a.backup/'project2/booking-run/sft/summary.json';s=read_json(p);s['seed']=43;write_json(p,s)
            with self.assertRaises(ValueError):import_baseline(read_json(a.workspace/'deployment.json'))

if __name__=='__main__':unittest.main()
