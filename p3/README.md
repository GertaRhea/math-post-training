# GRPO 与推理采样

在 p3 目录下使用 Linux、NVIDIA GPU 和 Python 3.12。按 [部署说明](deploy/README.md) 的 Own Linux workstation 小节先设置路径，再执行 install_env.sh 安装固定版本的 verl 和依赖，设置 P3_PYTHON，下载 Qwen3-4B-Instruct-2507 并设置 MODEL。安装器需要外部 verl.zip 和指定的三个 wheel。两条运行路线任选一条。

## 从公开数据构建

跳过部署文档中的 stage_inputs、复制参考包和课堂启动步骤。下面的 prepare 会联网读取指定版本的 DeepScaleR、MATH-500 和 AIME 2024–2026，将默认 128 题分成训练和保留两半。使用新目录，保持 P3_ORIGINAL_RESULTS 未设置，以便同时评测原模型。

```bash
"$P3_PYTHON" prepare.py "$MODEL" data
P3_SMOKE=1 bash run.sh "$MODEL" data smoke-run
python3 analyze.py smoke-run --smoke
bash run.sh "$MODEL" data booking-run
python3 analyze.py booking-run > analysis.json
```

短测只训练一步，每个评测集限一题。正式运行会导出 LoRA、训练轨迹、原模型与 GRPO 结果。查看组内奖励是否有差异，并对照同一问题的 pass@1、pass@4、pass@8。短测分数不能用于比较模型。

## 复用课程输入

按 [参考文件说明](reference/README.md) 准备三个压缩包，再按部署文档调用 stage_inputs.py 和 run_classroom.sh。只有已配置 .project3 的环境可直接运行无参数的 bash run.sh。
