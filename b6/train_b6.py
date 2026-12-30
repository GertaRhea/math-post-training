"""GPU entry: stock TRL NLL/DFT and two small callbacks; never edits course files."""
import argparse
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import sys
import time

from b6core import ROOT, PANEL_SHA, read_json, rows, sha, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--deployment', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    cfg, dep = read_json(args.config), read_json(args.deployment)
    if os.environ.get('WORLD_SIZE','1') != '1':
        raise ValueError('This package supports one GPU per process; do not use torchrun')
    for name, version in {'torch':'2.9.1','trl':'0.25.1','transformers':'4.57.3', 'peft':'0.18.1','accelerate':'1.12.0','datasets':'4.0.0'}.items():
        if metadata.version(name).split('+')[0] != version:
            raise ValueError(f'{name}: expected {version}, got {metadata.version(name)}')
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import TrainerCallback, set_seed
    from trl import SFTConfig, SFTTrainer
    from trl.trainer.utils import selective_log_softmax, entropy_from_logits
    from losses import make_loss
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('A CUDA GPU with BF16 support is required; no CPU fallback for real runs')
    if torch.cuda.device_count()!=1:
        raise RuntimeError('Expose exactly one assigned GPU using CUDA_VISIBLE_DEVICES')
    os.environ['P2_STUDENT'] = dep['student']
    sys.path.insert(0, str(ROOT/'protocol'))
    from common import STUDENT, MATH_HINT, tokenizer, model
    panel_path = ROOT/'data/train160.jsonl'
    if sha(panel_path) != PANEL_SHA:
        raise ValueError('Wrong training panel')
    panel = rows(panel_path)
    tok = tokenizer(STUDENT)
    examples = []
    for row in panel:
        text = row.get('student_text') or row['question'] + '\n' + MATH_HINT
        prompt = tok.apply_chat_template([{'role':'user','content':text}],tokenize=True,
                                        add_generation_prompt=True,enable_thinking=False)
        target = row['response_ids']
        if not 0 < len(target) <= 3072 or target[-1] != tok.eos_token_id:
            raise ValueError('Target length or EOS mismatch')
        examples.append(dict(input_ids=prompt+target, completion_mask=[0]*len(prompt)+[1]*len(target)))
    if args.resume:
        if args.resume.resolve().parent != args.out.resolve():
            raise ValueError('Resume checkpoint must belong to the same run directory')
        for filename in ['optimizer.pt','scheduler.pt','trainer_state.json','rng_state.pth']:
            if not (args.resume/filename).is_file():
                raise ValueError('Cannot resume model-only checkpoint; missing ' + filename)
        if read_json(args.resume/'trainer_state.json')['global_step'] >= cfg['steps']:
            raise ValueError('Checkpoint already reached the final step; inspect/recover its saved adapter, do not train extra steps')
        if read_json(args.out/'run_config.json') != cfg:
            raise ValueError('Resume configuration changed')
        if (args.out/'summary.json').exists():
            raise ValueError('Run is already complete')
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(args.out/'run_config.json',cfg,exclusive=True)
    probe_indices = sorted(range(160), key=lambda i:__import__('hashlib').sha256(('B6-probe-v1/'+panel[i]['id']).encode()).hexdigest())[:16]
    diagnostics = []
    class Monitor(TrainerCallback):
        def probe(self, net, step):
            mode = net.training
            net.eval()
            totals = {'nll':0.,'target_p_mean':0.,'fraction_p_lt_0_01':0.,'entropy':0.}
            count = 0
            try:
                with torch.no_grad():
                    for i in probe_indices:
                        ex = examples[i]
                        ids = torch.tensor([ex['input_ids']],device=net.device)
                        logits = net(input_ids=ids, attention_mask=torch.ones_like(ids),use_cache=False).logits[:,:-1]
                        targets = ids[:,1:]
                        mask = torch.tensor([ex['completion_mask'][1:]],device=net.device,dtype=torch.bool)
                        logp = selective_log_softmax(logits,targets)
                        entropy = entropy_from_logits(logits)
                        n = int(mask.sum())
                        totals['nll'] += float((-logp[mask]).sum())
                        totals['target_p_mean'] += float(logp[mask].exp().sum())
                        totals['fraction_p_lt_0_01'] += int((logp[mask].exp()<.01).sum())
                        totals['entropy'] += float(entropy[mask].sum())
                        count += n
                        del logits, ids, logp, entropy
                record = dict(step=step, supervised_tokens=count, **{k:v/count for k,v in totals.items()})
                if not all(math.isfinite(v) for v in record.values()):
                    raise ValueError('Non-finite probe')
                with (args.out/'probes.jsonl').open('a',encoding='utf-8') as f:
                    f.write(json.dumps(record)+'\n')
            finally:
                net.train(mode)
        def on_train_begin(self, a, state, control, model=None, **kw):
            self.probe(model,state.global_step)
        def on_step_end(self,a,state,control,model=None,**kw):
            if state.global_step in {32,cfg['steps']}:
                self.probe(model,state.global_step)
        def on_log(self,a,state,control,logs=None,**kw):
            if logs:
                for key in ['loss','grad_norm']:
                    if key in logs and not math.isfinite(float(logs[key])):
                        raise ValueError('Non-finite '+key)
            if diagnostics:
                record = dict(step=state.global_step, **{k:sum(r[k] for r in diagnostics)/len(diagnostics) for k in diagnostics[0]})
                with (args.out/'loss_diagnostics.jsonl').open('a') as f:
                    f.write(json.dumps(record)+'\n')
                diagnostics.clear()
    set_seed(cfg['seed'])
    train_args = SFTConfig(output_dir=str(args.out), max_steps=cfg['steps'],
        per_device_train_batch_size=1, gradient_accumulation_steps=8,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant':False},
        bf16=True, learning_rate=1e-5, lr_scheduler_type='cosine',
        warmup_steps=min(16,cfg['steps']//10), max_grad_norm=1, seed=cfg['seed'],data_seed=cfg['seed'],
        report_to='none',save_strategy='steps',save_steps=32,save_only_model=False,
        logging_steps=8,max_length=None,completion_only_loss=True,remove_unused_columns=False,
        dataset_kwargs={'skip_prepare_dataset':True},loss_type='dft' if cfg['method']=='B1' else 'nll')
    loss_kw = {'compute_loss_func':make_loss(cfg['lambda'],diagnostics)} if cfg['method'] in ['B2','B3'] else {}
    trainer = SFTTrainer(model=model(STUDENT),args=train_args,processing_class=tok,
        train_dataset=Dataset.from_list(examples),
        peft_config=LoraConfig(r=16,lora_alpha=32,lora_dropout=0,
                              target_modules=['q_proj','k_proj','v_proj','o_proj'],task_type='CAUSAL_LM'),
        callbacks=[Monitor()],**loss_kw)
    if sum(p.numel() for p in trainer.model.parameters() if p.requires_grad) <= 0:
        raise ValueError('No trainable adapter parameters')
    if any(p.requires_grad and 'lora_' not in name for name,p in trainer.model.named_parameters()):
        raise ValueError('Unexpected trainable base-model weights')
    write_json(args.out/'resolved_args.json',json.loads(train_args.to_json_string()))
    torch.cuda.reset_peak_memory_stats()
    begin=time.monotonic()
    result=trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    torch.cuda.synchronize()
    elapsed=time.monotonic()-begin
    if trainer.state.global_step != cfg['steps']:
        raise ValueError('Incomplete optimizer steps')
    trainer.save_model(str(args.out/'adapter'))
    if cfg['steps']%32:
        # Smoke gets no fake final checkpoint; full 64-step runs already saved state.
        pass
    summary=dict(**cfg,questions=160,student_signature=dep['student_signature'],global_step=trainer.state.global_step,
        peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        wall_seconds_this_invocation=elapsed,resumed_from=str(args.resume) if args.resume else None,
        metrics=result.metrics,history=trainer.state.log_history,
        trainable_parameters=sum(p.numel() for p in trainer.model.parameters() if p.requires_grad),
        adapter_sha256=sha(args.out/'adapter/adapter_model.safetensors'),
        adapter_config_sha256=sha(args.out/'adapter/adapter_config.json'))
    write_json(args.out/'summary.json',summary,exclusive=True)
    print('COMPLETE',args.out,flush=True)

if __name__=='__main__':
    main()
