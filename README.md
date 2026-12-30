# Math Post-Training Lab

用一组可分开运行的实验研究数学推理模型的训练与评测。先比较教师示范和学生在线采样，再拆解置信度加权的作用，最后用 GRPO 观察奖励信号和多次采样对解题覆盖率的影响。

| 研究问题 | 代码入口 | 主要观测量 |
| --- | --- | --- |
| 同一训练预算下优化器有何差异？ | [p1](p1/train.py) · 字符级 GPT | 验证损失、困惑度、吞吐量 |
| 教师示范与在线蒸馏如何影响学生？ | [p2](p2/README.md) · Qwen3-4B-Instruct-2507 → Qwen3-1.7B | MATH-500 分层表现、IFEval 通过状态变化 |
| DFT 的作用来自权重大小还是对应位置？ | [b6](b6/losses.py) 与 [b4](b4/b4_loss.py) | 配对差异、跨种子变化、题目级 bootstrap |
| 训练和增加推理采样分别带来什么变化？ | [p3](p3/README.md) · Qwen3-4B-Instruct-2507 + LoRA | 组内奖励差异、MATH-500 与 AIME 2024–2026 的 pass@k |

P1 是独立的训练基础实验。B6 复用 P2 的学生模型和评测环境，B4 读取 B6 的完整结果。P3 从独立的 4B 指令模型开始。不同模型和采样预算下的分数应分开解读。

## 快速检查

解压后进入含本文件的根目录。以下命令只需要 Python 3.12 或 3.13 标准库，无需数据、GPU 或密钥。Windows 可将 python3 换成 python。

```bash
python3 p2/check_analysis.py
python3 p3/check_analysis.py
cd b6
python3 -m unittest discover -s tests -p test_core.py
cd ..
```

前两项验证分析函数，最后一项检查答案解析、去重与评测约定。通过检查不代表已训练模型。逐文件职责见 [代码索引](FILES.md)。

## 运行实验

以下各段从仓库根目录开始。完整后训练使用 Linux、Bash、NVIDIA GPU 和独立 Python 环境。不要将所有依赖混装。训练前检查显存和磁盘空间，为每次运行选择新目录。

### 1. 用 CPU 跑通字符级 GPT

在独立环境中执行。将路径换成有权使用的 UTF-8 纯文本，建议至少一万字符。预处理按字符建立词表，前 90% 训练，末 10% 验证。只读取自己生成的 meta.pkl。

```bash
cd p1
python3 -m pip install -r requirements.txt
python3 check_solution.py
python3 prepare_text.py /path/to/input.txt
python3 train.py config/smoke.py --device=cpu --out_dir=runs/smoke
```

在 runs/smoke 查看指标和检查点。正式对照使用 config 下的 AdamW、SGDM 和 Muon 配置，运行 python3 run_experiments.py --help 查看按 token 或时间设定预算的方法。

### 2. 对比 SFT 与 OPD

按 [P2 环境与数据说明](p2/README.md) 准备模型、教师示范、四份参考评分和三套解释器。prepare.py 只负责公开评测资源。执行 bash run.sh 后，使用 python3 analyze_results.py booking-run/scores 查看四组模型的结果。分析时先看平均变化，再看哪些问题从通过变成失败。

### 3. 拆解 DFT 权重

B0 使用标准负对数似然，B1 使用 TRL 的 DFT。B2 将每个受监督 token 的目标概率向本条回答的均值收缩，B3 使用回答均值。B4 在同一回答内打乱权重，保留这组权重的取值，用于检查位置对应关系。先用开发集选定收缩系数，再评估留出集。

按 P2 的默认目录准备环境和原始面板，保持文件字节与换行不变。以下命令会下载并构建本地评测集。首次运行时 b6/data 应仅有许可文件。

```bash
cp p2/data/math-panel.jsonl b6/data/train160.jsonl
p2/env/eval/bin/python -m pip install pyarrow
p2/env/eval/bin/python b6/make_data.py --cache "$HOME/.cache/math-post-training"
bash b6/b6.sh setup --p2 "$PWD/p2"
bash b6/b6.sh check
bash b6/b6.sh smoke
bash b6/b6.sh pilot
bash b6/b6.sh final --seed 42
bash b6/b6.sh final --seed 43
bash b6/b6.sh analyze
```

默认工作目录为 ~/work/b6-study。若分机运行，按 CLI 的 adopt-freeze 和 merge 说明同步配置与结果。B4 依赖相同源码和已完成的两组种子结果，默认写入 ~/work/b4-shuffle。

```bash
bash b4/b4.sh prepare --base-code "$PWD/b6" --base-run "$HOME/work/b6-study"
bash b4/b4.sh check
bash b4/b4.sh smoke
bash b4/b4.sh run
bash b4/b4.sh analyze
```

### 4. 运行 GRPO

见 [P3 运行说明](p3/README.md)。可自行准备公开题目并同时评估原模型，也可使用外部课程参考包。先运行一步短测，再正式训练。分析时区分奖励全相同的组与存在相对优势的组，并在相同采样次数下对比原模型与适配器。

## 数据、来源与发布边界

仓库仅含代码、配置、测试、说明与许可文本。数据、模型、答案、参考轨迹、实验报告和运行记录需在本地准备或生成。导出和备份命令可能包含原始题目、模型输出和本机信息，生成的压缩包仅供本地使用。

项目基于 [DDA5001 课程代码](https://github.com/CUHKSZ-Course/DDA5001-26Fall) 与 nanoGPT。保留原始 [许可文本](LICENSE)、数据许可和 [B6 来源说明](b6/THIRD_PARTY.md)。各上游组件和外部数据按其原有条款使用。公开课程解答前请核对授课方的发布要求。

.gitignore 默认仅放行本版本列出的文件。新增源码时需显式更新清单。提交前检查 git status --short 和 git diff --cached，尤其注意已跟踪文件中的本地配置。
