"""Tiny RANDOM Qwen3 + synthetic tokens on CPU; never loads a real checkpoint."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
import torch
from datasets import Dataset
from peft import LoraConfig
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, set_seed
from trl import SFTConfig,SFTTrainer
from losses import make_loss


def tokenizer():
    backend=Tokenizer(WordLevel({'<pad>':0,'<eos>':1,'<unk>':2,**{str(i):i for i in range(3,32)}},unk_token='<unk>'))
    return PreTrainedTokenizerFast(tokenizer_object=backend,pad_token='<pad>',eos_token='<eos>',unk_token='<unk>')


def tiny():
    set_seed(42)
    return Qwen3ForCausalLM(Qwen3Config(vocab_size=32,hidden_size=16,intermediate_size=32,
        num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,head_dim=8,
        max_position_embeddings=64,attention_dropout=0.,pad_token_id=0,eos_token_id=1))

DATA=Dataset.from_list([
    {'input_ids':[3,4,5,6,1],'completion_mask':[0,0,1,1,1]},
    {'input_ids':[3,7,8,1],'completion_mask':[0,0,1,1]},
    {'input_ids':[9,10,11,12,13,1],'completion_mask':[0,0,0,1,1,1]},
    {'input_ids':[14,15,1],'completion_mask':[0,1,1]},
])


def trainer(directory,loss_type='dft',custom=None,accum=2,batch=1,save=False):
    args=SFTConfig(output_dir=str(directory),use_cpu=True,bf16=False,fp16=False,
        max_steps=2,per_device_train_batch_size=batch,gradient_accumulation_steps=accum,
        learning_rate=.01,lr_scheduler_type='constant',warmup_steps=0,max_grad_norm=0,
        optim='adamw_torch',gradient_checkpointing=False,report_to='none',logging_strategy='no',
        save_strategy='steps' if save else 'no',save_steps=1,save_only_model=False,
        max_length=None,completion_only_loss=True,remove_unused_columns=False,
        dataset_kwargs={'skip_prepare_dataset':True},loss_type=loss_type,
        disable_tqdm=True,seed=42,data_seed=42)
    kw={'compute_loss_func':custom} if custom else {}
    return SFTTrainer(model=tiny(),args=args,processing_class=tokenizer(),train_dataset=DATA,
        peft_config=LoraConfig(r=2,lora_alpha=4,lora_dropout=0,target_modules=['q_proj','k_proj','v_proj','o_proj'],task_type='CAUSAL_LM'),**kw)


def weights(tr):
    return {k:v.detach().clone() for k,v in tr.model.named_parameters() if v.requires_grad}

class TinyTrainerIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def execute(self,tr,**kw):
        with contextlib.redirect_stdout(io.StringIO()):tr.train(**kw)
        self.assertEqual(tr.state.global_step,2)
        self.assertTrue(all(torch.isfinite(v).all() for v in weights(tr).values()))
        return weights(tr)
    def assert_weights_close(self,a,b):
        self.assertEqual(set(a),set(b))
        for k in a:torch.testing.assert_close(a[k],b[k],atol=3e-6,rtol=3e-5)
    def test_stock_dft_and_lambda_zero_full_trainer(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.execute(trainer(Path(d)/'stock'))
            b=self.execute(trainer(Path(d)/'callback',loss_type='nll',custom=make_loss(0)))
            self.assert_weights_close(a,b)
    def test_accumulation_matches_full_batch(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.execute(trainer(Path(d)/'micro',loss_type='nll',custom=make_loss(.1),accum=2,batch=1))
            b=self.execute(trainer(Path(d)/'batch',loss_type='nll',custom=make_loss(.1),accum=1,batch=2))
            self.assert_weights_close(a,b)
    def test_full_state_resume(self):
        with tempfile.TemporaryDirectory() as d:
            first=trainer(Path(d)/'continuous',loss_type='nll',custom=make_loss(.1),save=True)
            a=self.execute(first)
            checkpoint=Path(d)/'continuous/checkpoint-1'
            for name in ['optimizer.pt','scheduler.pt','rng_state.pth','trainer_state.json']:
                self.assertTrue((checkpoint/name).exists())
            resumed=trainer(Path(d)/'resumed',loss_type='nll',custom=make_loss(.1))
            b=self.execute(resumed,resume_from_checkpoint=str(checkpoint))
            self.assert_weights_close(a,b)

if __name__=='__main__':unittest.main()
