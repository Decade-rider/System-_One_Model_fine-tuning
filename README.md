# System One 决策模型与中文社交媒体立场识别

给定微博正文和一个观点目标，预测作者的支持、反对或中立立场。项目关注不同决策路线的分类表现、概率质量与计算开销。本次提交覆盖 C-STANCE Subtask A 数据准备、经典 Laya-Multilingual 的首次冻结骨干微调，以及四项本地先导实验。

在固定的 300 个独立验证配对上，原始模型、仅微调模型、微调加温度校准模型均答对 118 条。三种条件的 NLL 分别为 1.5989、1.4662、1.1706。查看研究安排、完整指标和六样本过拟合结果，请见[首次课程进展报告](BX2609501-潘崇林-08-Other-SystemOne立场识别.md)。

## 复现环境

本次[课程 PR #121](https://github.com/CAI-testbooks/LLM-Course/pull/121)对应的[实验结果汇总](results/laya_pilot/summary.json)收录了逐轮损失、显存、权重变化、三条样本的 logits 与概率、300 条独立验证结果和六样本拟合结果。训练器直接导出的[校准切片报告](results/laya_pilot/train_report.json)使用 12 条拟合温度的样本，独立验证集的指标见结果汇总中的 `validation`。

实测环境为 WSL2、Python 3.12、PyTorch 2.9.1+cu128、RTX 5060 Laptop GPU。仓库中的 `pyproject.toml` 和 `uv.lock` 使用项目内可编辑安装的经典 Laya 源码。全新检出时，在项目根目录准备以下版本；已有相同版本的源码和缓存可直接复用。

```bash
git clone https://github.com/NandhaKishorM/laya.git laya
git -C laya checkout a105ae3e720666d8b75907ce2e77576344829718
git clone https://github.com/chenyez/C-STANCE.git C-STANCE
git -C C-STANCE checkout f1e99fc5b49e517ac90fbdf1bd19a5f254958809
uv sync --locked
mkdir -p data
```

将 `HF_HUB_CACHE` 指向自己的模型缓存。本项目 WSL 环境使用下方路径。仅在缓存中缺少指定快照时，使用 Hugging Face 的下载命令获取权重。

```bash
export HF_HUB_CACHE=/mnt/e/huggingface_cache
uv run --locked python -c "import os; from huggingface_hub import snapshot_download; snapshot_download('convaiinnovations/laya-multilingual', revision='f935c1d79e8b3328927e9a25468ef2df487aa9b4', cache_dir=os.environ['HF_HUB_CACHE'])"
```

## 数据准备与首次训练

从项目根目录运行。数据转换脚本复核两组标签冲突，已有转换文件会逐行校验；抽样脚本复核重复运行的样本与顺序。首次训练需要一个尚未使用的输出目录。已有本次训练检查点时，直接从权重验证开始。

```bash
export HF_HUB_OFFLINE=1
uv run --locked python prepare_c_stance_laya_jsonl.py
uv run --locked python sample_c_stance_laya_jsonl.py
uv run --locked laya-train --base "$HF_HUB_CACHE/models--convaiinnovations--laya-multilingual/snapshots/f935c1d79e8b3328927e9a25468ef2df487aa9b4" --data data/c_stance_subtaskA_train_sample120.jsonl --loss soft-ce --freeze-encoder --dry-run
uv run --locked python experiments/laya_pilot/finetune.py
uv run --locked python experiments/laya_pilot/verify_checkpoint.py
```

## 四项先导实验

| 实验 | 从项目根目录运行 | 复核内容 |
|---|---|---|
| 温度核查 | `uv run --locked python experiments/laya_pilot/inspect_temperature.py` | 缓冲区及配置温度，三分类有效温度由 1 变为 1.9278078 |
| Logits 与概率 | `uv run --locked python experiments/laya_pilot/compare_logits.py` | 相同记录在两份权重与两种温度下的分数、概率及差值 |
| 独立验证集 | `uv run --locked python experiments/laya_pilot/evaluate_validation.py` | 从官方 val 固定抽取 300 个配对，核查重叠并复算五项指标 |
| 极小样本拟合 | `uv run --locked python experiments/laya_pilot/tiny_overfit.py` | 由原始检查点在内存中训练 6 条样本，比较前后答对数和 NLL |

首次微调的默认输出为 `results/c_stance_laya_soft_ce_120_seed0/`。逐次核查实验使用该目录和固定的初始快照。数据、模型权重和本地运行产物由上述步骤生成。
