# 实验 A、C 的结果与复现方法

[阶段报告](results.md) · [仓库说明](../../README.md) · [实验配置](../../configs/)

## 先核对公开结果

在仓库根目录运行 `python experiments/verify_experiments_ac.py`。脚本只使用标准库，读取以下汇总数据，按原精度和种子规则逐行核对报告的四张表。实验 B 另有 `python experiments/verify_experiment_b.py`。

| 数据 | 解读 |
|---|---|
| [A 的分类与测速记录](../../results/experiment_a/) | RoBERTa 的 metrics 按种子列出，summary 为均值和样本标准差。Qwen 的 generate、logits 和 sft 分别对应指令版直接输出、候选字母分数和 Base 微调。分类表取后两者的 calibrated 行。 |
| [B 的已发布记录](../../results/experiment_b/) | Laya 和 Kev 在 A 中复用这些指标。Kev 的本地补充运行单列，不与云端主结果平均。 |
| [C1 固定类别](../../results/experiment_c/stance.csv) | fixed 和 shuffled 分别表示训练时固定和打乱候选顺序。raw、calibrated 为同一检查点校准前后。 |
| [C2 观点选择](../../results/experiment_c/dynamic.csv) | all 为 1,502 条微博，strict 为三条观点均未在训练或校准中原样出现的 1,397 条，no_laya_option_clip 为 Laya 选项未被截断的子集。accuracy 按题，all_three 按微博。报告只列四组 Jeff 式模型，CSV 也保留其他模型的对照。 |
| [C2 配对比较](../../results/experiment_c/paired.csv) | 同一条微博的三问作为一组，按左、右两种条件答对的题数比较。 |
| [C2 测速](../../results/experiment_c/efficiency.csv) | RTX 3090 上固定 128 条微博。batch_posts 为每批微博数，单批完成每条微博全部三问。与 A 的单目标延迟分开解读。 |

A 的 local_efficiency 和两个 Qwen efficiency 文件采用 RTX 5060 Laptop。单条 P50/P95 使用 batch 1，吞吐量和峰值显存使用 batch 4。agreement 为测速预测与原测试预测的标签一致率，部分配置小于 1。准确率采用完整测试集的原结果。NLL、Brier 衡量概率预测质量，ECE 使用 15 个等宽箱。

## 从数据复现

以下命令在 Linux 或 WSL2 项目根目录执行。先按 [README 的实验 B 部分](../../README.md)准备固定版本的 C-STANCE、Laya、Kev、三份 JSONL 和训练结果。完整复现 C 会用到 A、B 的模型权重与逐条预测，只有公开 CSV 无法重新训练或逐样本重算。模型缓存和私有传输包需要额外磁盘空间，以下步骤含下载和正式训练。

### 1. 本地分类器与 Qwen3.5-0.8B

沿用本地 Python 3.12、PyTorch 2.9.1+cu128 环境。以下 Bash 数组为本地命令补齐 PEFT 与 Accelerate。把实验 B 的云端结果放在 results/kev_3090，保留原目录结构。

```bash
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
export KEV_RESULTS="$PWD/results/kev_3090"
py=(uv run --locked --with peft==0.21.3 --with accelerate==1.16.0 python)
"${py[@]}" -m experiments.roberta.prepare --download
"${py[@]}" -m experiments.roberta.run --check
"${py[@]}" -m experiments.roberta.run --all
"${py[@]}" experiments/inference_efficiency/benchmark.py --roberta

"${py[@]}" - <<'PY'
import json, pathlib, yaml
from huggingface_hub import snapshot_download
for name in ("qwen_08b.yaml", "qwen_4b.json"):
    text = (pathlib.Path("configs") / name).read_text(encoding="utf8")
    cfg = json.loads(text) if name.endswith(".json") else yaml.safe_load(text)
    for spec in cfg["models"].values():
        snapshot_download(spec["repo"], revision=spec["revision"])
PY
"${py[@]}" -m experiments.qwen.run --check
"${py[@]}" -m experiments.qwen.run --smoke
"${py[@]}" -m experiments.qwen.run --all
```

测速入口生成固定的 test_indices.txt，后续 4B 打包需要它。RoBERTa 运行种子 0、1、2。Qwen SFT 和 Jeff 使用共享训练配置中的种子 0，选项排列和测速抽样另设种子。

### 2. Qwen3.5-4B

本地执行以下命令，生成 qwen4-autodl 目录。云端训练入口检查 RTX 3090，本地回测入口检查 RTX 5060。打包前后使用同一份代码，避免恢复时指纹不匹配。

```bash
"${py[@]}" -m experiments.qwen4.run check
python -m experiments.qwen4.bundle models --hub "$HF_HUB_CACHE"
python -m experiments.qwen4.bundle code
```

将 qwen4-3090.zip、qwen4-chat.tar 和 qwen4-base.tar 放到同一私有工作目录。云端使用 Python 3.12 和 PyTorch 2.8.0+cu128，prepare 会创建隔离环境、安装指定版本依赖并检查数据与权重。分别在准备环境和单卡环境执行下列步骤。

```bash
unzip qwen4-3090.zip
cd qwen4-3090
bash experiments/qwen4/autodl.sh prepare
bash experiments/qwen4/autodl.sh run
```

将 qwen4-results.zip 下载到本地仓库根目录，运行 `"${py[@]}" -m experiments.qwen4.run local` 导入并测速。云端和本地计时分开保存。

### 3. Jeff 式模型与观点选择

[任务构造](../../experiments/jeff/tasks.py)以微博正文分组，仅保留三条不同观点恰好覆盖三种立场的组。三问共享候选排列。独立评分复用逐条立场概率，联合决策一次输入三个候选观点。C2 沿用 C1 权重。

```bash
"${py[@]}" -m experiments.jeff.verify check 0.8b
"${py[@]}" -m experiments.jeff.verify check 4b
python -m experiments.jeff.bundle assets --hub "$HF_HUB_CACHE"
python -m experiments.jeff.bundle code
```

从 jeff-autodl 取 jeff-3090.zip、jeff-references.tar、qwen08-base.tar，另取上一步已有的 qwen4-base.tar。把四个文件放到同一私有工作目录。代码包含数据，参考包含权重和逐样本输出，请勿公开。沿用上一步云端环境。

```bash
unzip jeff-3090.zip
cd jeff-3090
bash experiments/jeff/autodl.sh prepare
bash experiments/jeff/autodl.sh run
```

下载 jeff-results.zip 到本地仓库根目录，保留原打包目录，运行 `"${py[@]}" -m experiments.jeff.run receive` 核对文件并重算汇总。新结果位于 results/jeff，公开归档位于 results/experiment_c。公开版整理了模型缓存和 Kev 结果路径，历史私有包的源码指纹与新版本可能不同，应使用同一版本重新打包和接收。
