# 代码索引

路径相对于项目根目录。数据目录仅保留许可文本，运行产生的文件不在此表。

## 根目录

| 文件 | 职责 |
| --- | --- |
| [.gitattributes](.gitattributes) | 跨平台统一 LF 换行，保护源码校验值 |
| [.gitignore](.gitignore) | Git 提交白名单 |
| [FILES.md](FILES.md) | 逐文件职责索引 |
| [LICENSE](LICENSE) | 上游 MIT 许可原文 |
| [README.md](README.md) | 项目总览、依赖顺序与运行入口 |

## p1

| 文件 | 职责 |
| --- | --- |
| [check_solution.py](p1/check_solution.py) | 检查因果掩码、标签偏移、优化器和绘图 |
| [checkpoint_io.py](p1/checkpoint_io.py) | 监控训练、处理信号与检查点读写 |
| [configurator.py](p1/configurator.py) | 解析配置文件及命令行覆盖项 |
| [evaluate.py](p1/evaluate.py) | 计算语言模型评价指标 |
| [export_results.py](p1/export_results.py) | 本地打包代码与运行证据 |
| [model.py](p1/model.py) | GPT 结构、注意力与优化器分组 |
| [plot.py](p1/plot.py) | 按时间和 token 数绘制损失曲线 |
| [prepare_text.py](p1/prepare_text.py) | 本地文本分词、切分与编码 |
| [report_part1.py](p1/report_part1.py) | 汇总六组运行的图表和终点指标 |
| [requirements.txt](p1/requirements.txt) | 训练与绘图依赖 |
| [run_experiments.py](p1/run_experiments.py) | 按预算和设备批量调度 |
| [run_records.py](p1/run_records.py) | 读取多次运行记录 |
| [sample.py](p1/sample.py) | 从检查点采样文本 |
| [train.py](p1/train.py) | 训练循环、验证与恢复 |

## p1/config

| 文件 | 职责 |
| --- | --- |
| [adamw-other.py](p1/config/adamw-other.py) | AdamW 对照学习率 |
| [muon-default.py](p1/config/muon-default.py) | Muon 默认设置 |
| [muon-other.py](p1/config/muon-other.py) | Muon 对照设置 |
| [sgdm-default.py](p1/config/sgdm-default.py) | 动量 SGD 默认设置 |
| [sgdm-other.py](p1/config/sgdm-other.py) | 动量 SGD 对照设置 |
| [smoke.py](p1/config/smoke.py) | 小模型短测参数 |
| [train_shakespeare_char.py](p1/config/train_shakespeare_char.py) | 主实验与 AdamW 默认配置 |

## p1/setup

| 文件 | 职责 |
| --- | --- |
| [inspect_system.py](p1/setup/inspect_system.py) | 检测 GPU 驱动与环境 |
| [verify_env.py](p1/setup/verify_env.py) | 验证参数更新及检查点往返 |

## p2

| 文件 | 职责 |
| --- | --- |
| [analysis_exercises.py](p2/analysis_exercises.py) | 按难度分组并统计指令遵循变化 |
| [analyze_results.py](p2/analyze_results.py) | 汇总四组评分并调用分析函数 |
| [booking_report.py](p2/booking_report.py) | 生成评测摘要 |
| [check_analysis.py](p2/check_analysis.py) | 用小型样例验证分析逻辑 |
| [common.py](p2/common.py) | 模型版本、提示和加载工具 |
| [evaluate.py](p2/evaluate.py) | 采样生成与任务评分 |
| [export_analysis.py](p2/export_analysis.py) | 导出本地离线分析包 |
| [inspect_trajectory.py](p2/inspect_trajectory.py) | 查看训练和评测轨迹 |
| [pass_rates.py](p2/pass_rates.py) | 计算多次采样通过率 |
| [prepare.py](p2/prepare.py) | 下载评测集与评分工具 |
| [README.md](p2/README.md) | 环境版本、输入和运行说明 |
| [run.sh](p2/run.sh) | 调度两种训练与评测 |
| [schema_opd.py](p2/schema_opd.py) | 学生采样与在线蒸馏 |
| [schema_sft.py](p2/schema_sft.py) | 使用教师示范监督微调 |

## p2/data

| 文件 | 职责 |
| --- | --- |
| [LICENSE](p2/data/LICENSE) | 上游 Apache 许可 |
| [MATH-LICENSE](p2/data/MATH-LICENSE) | MATH 许可 |

## p3

| 文件 | 职责 |
| --- | --- |
| [analyze.py](p3/analyze.py) | 汇总训练信号与不同采样次数的覆盖率 |
| [check_analysis.py](p3/check_analysis.py) | 检查奖励分组和覆盖率统计 |
| [evaluate.py](p3/evaluate.py) | 评测原模型或加载 LoRA 后的模型 |
| [exercises.py](p3/exercises.py) | 组内奖励分类与逐题变化 |
| [export_adapter.py](p3/export_adapter.py) | 从分布式检查点导出适配器 |
| [export_analysis.py](p3/export_analysis.py) | 打包本地评测证据 |
| [inspect_trajectory.py](p3/inspect_trajectory.py) | 查看逐题采样 |
| [prepare.py](p3/prepare.py) | 构建训练、保留和评测集合 |
| [README.md](p3/README.md) | 独立运行与复用参考评测的两条路线 |
| [reward.py](p3/reward.py) | 解析数学答案并计算奖励 |
| [run.sh](p3/run.sh) | 串联训练、原模型和适配器评测 |
| [train.sh](p3/train.sh) | 配置并启动 verl GRPO |

## p3/deploy

| 文件 | 职责 |
| --- | --- |
| [install_env.sh](p3/deploy/install_env.sh) | 校验安装包并建立环境 |
| [README.md](p3/deploy/README.md) | 部署依赖和路径说明 |
| [run_classroom.sh](p3/deploy/run_classroom.sh) | 加载共享模型与参考评测 |
| [stage_inputs.py](p3/deploy/stage_inputs.py) | 校验并解包外部输入 |

## p3/reference

| 文件 | 职责 |
| --- | --- |
| [README.md](p3/reference/README.md) | 可选参考档案说明 |

## b6

| 文件 | 职责 |
| --- | --- |
| [analyze.py](b6/analyze.py) | 按题配对并估计 bootstrap 区间 |
| [b6.py](b6/b6.py) | 运行调度、开发集选择和协议冻结 |
| [b6.sh](b6/b6.sh) | Bash 入口 |
| [b6core.py](b6/b6core.py) | 身份校验、种子、评分及配置约定 |
| [losses.py](b6/losses.py) | 实现按回答均值收缩的权重 |
| [make_data.py](b6/make_data.py) | 构建验证集、域外集并检查重叠 |
| [THIRD_PARTY.md](b6/THIRD_PARTY.md) | 第三方代码、论文与数据出处 |
| [train_b6.py](b6/train_b6.py) | 训练 B0 至 B3 并记录诊断信息 |

## b6/data

| 文件 | 职责 |
| --- | --- |
| [GSM8K-LICENSE](b6/data/GSM8K-LICENSE) | GSM8K 许可 |
| [MATH-LICENSE](b6/data/MATH-LICENSE) | MATH 许可 |

## b6/protocol

| 文件 | 职责 |
| --- | --- |
| [common.py](b6/protocol/common.py) | 固定模型与提示约定 |
| [evaluate.py](b6/protocol/evaluate.py) | 固定生成和打分协议 |
| [pass_rates.py](b6/protocol/pass_rates.py) | 固定 pass@k 统计口径 |

## b6/tests

| 文件 | 职责 |
| --- | --- |
| [test_core.py](b6/tests/test_core.py) | 数据与评测约定 |
| [test_losses.py](b6/tests/test_losses.py) | 损失及梯度性质 |
| [test_trainer_integration.py](b6/tests/test_trainer_integration.py) | 训练器集成 |
| [test_workflow.py](b6/tests/test_workflow.py) | 含外部面板依赖的流程检查 |

## b4

| 文件 | 职责 |
| --- | --- |
| [b4.py](b4/b4.py) | 核验 B6、调度置乱实验并比较结果 |
| [b4.sh](b4/b4.sh) | Bash 入口 |
| [b4_loss.py](b4/b4_loss.py) | 在回答内部重排置信度权重 |

## b4/tests

| 文件 | 职责 |
| --- | --- |
| [test_b4.py](b4/tests/test_b4.py) | 检查置乱性质和小模型训练流程 |
