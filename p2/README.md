# SFT 与 OPD 复现实验

在 p2 目录执行。先自行从获授权的课程 p2 资源中取得 `data/math-panel.jsonl` 和 `data/reference/` 内的 original-math、original-ifeval、teacher-math、teacher-ifeval 四个 JSONL 文件（扩展名均为 .jsonl）。下方 prepare.py 仅准备公开评测资源，不会生成这五份文件。三个环境分别创建，保留独立的 TRL 与 vLLM 依赖。

Requires a Linux GPU with at least 24 GiB VRAM (tested on RTX 5090 D v2 and RTX 3090) and Python 3.12. From the `p2/` folder:

1. Create three lightweight virtual environments (`env/sft`, `env/opd`, `env/eval`) with the pinned packages:
   ```bash
   python3 -m venv env/sft
   env/sft/bin/pip install torch==2.9.1 trl==0.25.1 transformers==4.57.3 datasets==4.0.0 peft==0.18.1 accelerate==1.12.0 safetensors==0.8.0 huggingface-hub==0.36.2 tokenizers==0.22.2

   python3 -m venv env/opd
   env/opd/bin/pip install torch==2.9.1 trl==1.8.0 transformers==4.57.3 datasets==4.7.0 peft==0.18.0 accelerate==1.16.0 safetensors==0.8.0 huggingface-hub==0.36.2 tokenizers==0.22.2

   python3 -m venv env/eval
   env/eval/bin/pip install vllm==0.12.0 transformers==4.57.3 peft==0.18.1 math-verify==0.9.0 nltk==3.9.1 langdetect==1.0.9 absl-py==2.1.0 immutabledict==4.2.1 accelerate==1.16.0 safetensors==0.8.0
   ```
2. Stage the public benchmark files, Google IFEval grader, and NLTK data into `assets/`:
   ```bash
   env/eval/bin/python prepare.py
   ```
3. Download the pinned student and teacher snapshots into `models/`:
   ```bash
   env/sft/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-1.7B', revision='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e', local_dir='models/student'); snapshot_download('Qwen/Qwen3-4B-Instruct-2507', revision='cdbee75f17c01a7cc42f958dc650907174af0554', local_dir='models/teacher')"
   ```
4. Export the paths before running `bash run.sh`:
   ```bash
   export P2_STUDENT="$(pwd)/models/student"
   export P2_TEACHER="$(pwd)/models/teacher"
   export P2_SFT_PYTHON="$(pwd)/env/sft/bin/python"
   export P2_OPD_PYTHON="$(pwd)/env/opd/bin/python"
   export P2_EVAL_PYTHON="$(pwd)/env/eval/bin/python"
   ```

## 2. Train and evaluate both adapters

```bash
bash run.sh
```

The script trains one SFT adapter (using the pre-generated teacher solutions in `data/math-panel.jsonl`) and one OPD adapter (using student-generated solutions), then evaluates both on all 500 MATH-500 questions and 541 IFEval prompts with four draws per prompt. Progress prints in the terminal.


## 分析与复查

```bash
python3 check_analysis.py
python3 analyze_results.py booking-run/scores > analysis.json
python3 inspect_trajectory.py training
```

对照四组模型的 MATH-500 与 IFEval 得分。按难度拆分数学题，再看指令遵循从通过到失败或从失败到通过的变化。导出脚本会把原始轨迹写入本地压缩包，请勿提交。
