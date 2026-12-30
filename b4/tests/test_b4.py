"""Small CPU contracts and tiny RANDOM-model tests, never real experiment scores."""
import contextlib
import importlib.util
import io
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

BASE=Path(os.environ['B4_BASE_CODE']).resolve()
sys.path.insert(0,str(BASE))
import torch
from trl.trainer.sft_trainer import dft_loss
from transformers import TrainerCallback
from b6core import ROOT as BASE_ROOT, POLICY, eval_seed, rows
from losses import make_loss as parent_loss, token_terms
import b4_loss
import b4

class PermutationContracts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.x=torch.randn(2,7,9,dtype=torch.float64,requires_grad=True)
        self.labels=torch.tensor([[-100,-100,2,3,4,5,-100],[-100,7,1,-100,-100,-100,-100]])
        b4_loss.set_update(0)
    def test_exact_within_answer_multisets(self):
        logp,mask,w,p,f=b4_loss.shuffled_terms(SimpleNamespace(logits=self.x),self.labels,42,0)
        for i in range(2):torch.testing.assert_close(w[i,mask[i]].sort().values,p[i,mask[i]].sort().values,rtol=0,atol=0)
        self.assertFalse(w.requires_grad);self.assertEqual(float(w[~mask].abs().sum()),0.)
        self.assertGreaterEqual(f,0.);self.assertLessEqual(f,1.)
    def test_global_rng_unchanged(self):
        before=torch.random.get_rng_state().clone()
        b4_loss.shuffled_terms(SimpleNamespace(logits=self.x),self.labels,42,0)
        self.assertTrue(torch.equal(before,torch.random.get_rng_state()))
    def test_schedule_reproducible_and_step_specific(self):
        ids=list(range(32))
        a=b4_loss.permutation(ids,42,0);b=b4_loss.permutation(ids,42,0)
        self.assertTrue(torch.equal(a,b))
        self.assertFalse(torch.equal(a,b4_loss.permutation(ids,42,1)))
        self.assertFalse(torch.equal(a,b4_loss.permutation(ids,43,0)))
    def test_identity_permutation_equals_stock_dft_gradient(self):
        from unittest.mock import patch
        with patch('b4_loss.permutation',side_effect=lambda ids,seed,step:torch.arange(len(ids))):
            a=b4_loss.make_loss(seed=42)(SimpleNamespace(logits=self.x),self.labels)
        b=dft_loss(SimpleNamespace(logits=self.x),self.labels.clone())
        torch.testing.assert_close(a,b)
        ga=torch.autograd.grad(a,self.x,retain_graph=True)[0];gb=torch.autograd.grad(b,self.x)[0]
        torch.testing.assert_close(ga,gb)
    def test_mask_shift_and_accumulated_denominator(self):
        n=int((self.labels!=-100).sum())
        f=b4_loss.make_loss(seed=42)
        full=f(SimpleNamespace(logits=self.x),self.labels)
        micro=sum(f(SimpleNamespace(logits=self.x[i:i+1]),self.labels[i:i+1],n) for i in range(2))
        torch.testing.assert_close(full,micro)
        g=torch.autograd.grad(full,self.x,retain_graph=True)[0]
        gm=torch.autograd.grad(micro,self.x)[0];torch.testing.assert_close(g,gm)
        self.assertEqual(float(g[0,0].abs().sum()),0.);self.assertEqual(float(g[:,-1].abs().sum()),0.)
    def test_uniform_permutation_expectation_is_b3(self):
        x=self.x[:1,:4,:].detach().clone().requires_grad_();labels=torch.tensor([[-100,2,3,4]])
        lp,mask,p,mu=token_terms(SimpleNamespace(logits=x),labels,0.)
        grads=[]
        for order in itertools.permutations(range(3)):
            w=p[:,mask[0]][:,list(order)].detach()
            loss=-(w*lp[:,mask[0]]).sum()/3
            grads.append(torch.autograd.grad(loss,x,retain_graph=True)[0])
        b3=parent_loss(1.)(SimpleNamespace(logits=x),labels)
        expected=torch.autograd.grad(b3,x)[0]
        torch.testing.assert_close(torch.stack(grads).mean(0),expected)
    def test_no_supervision_or_unregistered_lambda_rejected(self):
        with self.assertRaises(ValueError):b4_loss.make_loss(.1,seed=42)
        with self.assertRaises(ValueError):b4_loss.make_loss(seed=44)
        with self.assertRaises(ValueError):b4_loss.make_loss(seed=42)(SimpleNamespace(logits=self.x),torch.full_like(self.labels,-100))

class StepCallback(TrainerCallback):
    def on_train_begin(self,args,state,control,**kw):b4_loss.set_update(state.global_step)
    def on_step_begin(self,args,state,control,**kw):b4_loss.set_update(state.global_step)

class TinyRandomTrainer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        spec=importlib.util.spec_from_file_location('parent_tiny_fixture',BASE/'tests/test_trainer_integration.py')
        cls.fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(cls.fixture)
    def trainer(self,path,save=False,accum=2,batch=1):
        tr=self.fixture.trainer(path,loss_type='nll',custom=b4_loss.make_loss(seed=42),save=save,accum=accum,batch=batch)
        tr.add_callback(StepCallback());return tr
    def execute(self,tr,**kw):
        with contextlib.redirect_stdout(io.StringIO()):tr.train(**kw)
        self.assertEqual(tr.state.global_step,2)
        return self.fixture.weights(tr)
    def assert_close(self,a,b):
        for name in a:torch.testing.assert_close(a[name],b[name],atol=3e-6,rtol=3e-5)
    def test_actual_trl_microbatch_accumulation(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.execute(self.trainer(Path(d)/'micro'))
            b=self.execute(self.trainer(Path(d)/'batch',accum=1,batch=2))
            self.assert_close(a,b)
    def test_full_state_resume_restores_permutation_schedule(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.execute(self.trainer(Path(d)/'continuous',save=True))
            b=self.execute(self.trainer(Path(d)/'resumed'),resume_from_checkpoint=str(Path(d)/'continuous/checkpoint-1'))
            self.assert_close(a,b)

class CLIContracts(unittest.TestCase):
    def test_generated_user_training_entry_help(self):
        source=b4.worker_source(BASE);compile(source,'generated_train_b4.py','exec')
        self.assertIn("if cfg['method']=='B4' else {}",source)
        self.assertIn('def on_step_begin',source)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'train_b4.py';p.write_text(source)
            result=subprocess.run([sys.executable,str(p),'--help'],env=os.environ,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn('--config',result.stdout)
    def fixture(self,root):
        core=b4.bind(BASE);parent=root/'parent';(parent/'evidence').mkdir(parents=True)
        signature={'revision':'SYNTHETIC-TEST-ONLY','model_weight_sha256':{}}
        dep={'workspace':str(parent),'student':str(root/'SYNTHETIC-NO-MODEL'),'student_signature':signature,'sft_python':sys.executable,'eval_python':sys.executable}
        b4.write(parent/'deployment.json',dep)
        freeze={'lambda':.1,'step':64,'eval_seed':42,'code_sha256':core.code_sha(),'data_sha256':core.data_signature(),'student_signature':signature}
        b4.write(parent/'evidence/freeze.json',freeze)
        for method in ['B0','B1','B2','B3']:
            for seed in [42,43]:
                key=core.run_key(core.train_config(method,seed,.1));directory=parent/'scores'/key;directory.mkdir(parents=True)
                for ds,file in [('math','math500.jsonl'),('ood','ood128.jsonl')]:
                    data=core.rows(BASE/'data'/file);path=directory/(ds+'.jsonl')
                    with path.open('w') as f:
                        for i,row in enumerate(data):
                            for draw in range(4):
                                record=dict(id=row['unique_id'],draw=draw,seed=eval_seed(i,draw),sampling=POLICY,
                                    budget=4096,benchmark='math',variant='sft',correct=False,prompt='SYNTHETIC fixture',response='SYNTHETIC',response_tokens=1,finish_reason='stop')
                                f.write(json.dumps(record)+'\n')
                    b4.write(path.with_suffix('.meta.json'),dict(method=method,train_seed=seed,dataset=ds,samples=4,
                        score_sha256=b4.sha(path),dataset_sha256=b4.sha(BASE/'data'/file)))
        return parent
    def test_prepare_through_bash_entry_no_parent_writes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);parent=self.fixture(root);work=root/'new-b4'
            before={str(p.relative_to(parent)):b4.sha(p) for p in parent.rglob('*') if p.is_file()}
            command=['bash',str(b4.ROOT/'b4.sh'),'--work',str(work),'prepare','--base-code',str(BASE),'--base-run',str(parent)]
            result=subprocess.run(command,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.assertEqual(before,{str(p.relative_to(parent)):b4.sha(p) for p in parent.rglob('*') if p.is_file()})
            core,dep,plan=b4.guard(work,True)
            self.assertEqual(plan['protocol']['seeds'],[42,43]);self.assertEqual(plan['budget_hours'],3)
            self.assertEqual(dep['sft_python'],sys.executable)
            self.assertFalse((work/'evidence/readiness.json').exists())
            # No readiness receipt means prepare cannot silently start real training.
            with self.assertRaises(FileNotFoundError):b4.train(work,42)
            again=subprocess.run(command,capture_output=True,text=True)
            self.assertEqual(again.returncode,0,again.stdout+again.stderr)
    def test_parent_source_change_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            fake=Path(d)
            for name in b4.SOURCE_SHA:(fake/name).write_text('invalid')
            with self.assertRaises(ValueError):b4.bind(fake)

if __name__=='__main__':unittest.main()
