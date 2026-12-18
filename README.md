# System One 决策模型与中文社交媒体立场识别

给定微博正文和一个目标，预测作者持支持、反对还是中立立场。我们考察模型能否正确判断立场、预测概率是否可信，以及批量处理微博需要多少计算资源。

[第三次进展报告](docs/third-pr/results.md) · [实验 A、C 复现说明](docs/third-pr/reproduce.md) · [课程 PR #176](https://github.com/CAI-testbooks/LLM-Course/pull/176) · [第二次课程 PR #151](https://github.com/CAI-testbooks/LLM-Course/pull/151)

[第二次进展报告](docs/second-pr/BX2609501-潘崇林-08-Other-SystemOne立场识别.md) · [实验 B 汇总数据](results/experiment_b/) · [首次进展报告](BX2609501-潘崇林-08-Other-SystemOne立场识别.md) · [首次课程 PR](https://github.com/CAI-testbooks/LLM-Course/pull/121)

## 第三次进展

**同规模微调后，Kev 和 Qwen3.5 的准确率接近。** 在 C-STANCE 子任务 A 的 7,424 个测试配对中，两个 0.8B 模型各答对 6,119 对。4B 组中 Kev 和 Qwen3.5 分别答对 6,414 和 6,419 对。RoBERTa 推理最快。

| 微调模型 | 准确率 | Macro-F1 | 校准后 ECE | 单条延迟中位数（毫秒） |
|---|---:|---:|---:|---:|
| RoBERTa | 76.56% | 0.765 | 0.026 | 6.15 |
| Kev-0.8B | 82.42% | 0.824 | 0.006 | 62.49 |
| Qwen3.5-0.8B SFT | 82.42% | 0.824 | 0.013 | 66.69 |
| Kev-4B | 86.40% | 0.864 | 0.010 | 330.97 |
| Qwen3.5-4B SFT | 86.46% | 0.864 | 0.009 | 430.35 |

RoBERTa 的分类和概率指标取种子 0、1、2 的均值，表中另四行仅使用种子 0。延迟均测自种子 0 的检查点，在 RTX 5060 Laptop 8 GB 上对 256 对样本重复 3 遍。两种 4B 部署均涉及 CPU 权重传输。单次运行的差异不能单独归因于模型架构。

**更换问题形式后，模型表现也会改变。** 实验 C 参考 [Jeff 论文](https://arxiv.org/abs/2610.17205v2)和[公开实现](https://github.com/j-geuter/Jeff/tree/73b01cf1eff27533acb6dca703e8e34887b38ca1)构建简化的三选一模型。四种配置在固定立场分类中的准确率为 82.37%～86.60%。另取 1,502 条微博构造 4,506 道观点选择题，逐条判断立场再选择观点的准确率为 95.78%～97.91%，直接从三个观点中选择为 46.94%～69.17%。两种解题方式使用相同的微调权重。两项任务的样本和题意不同。

### 查看结果与复核

[实验 A 新增基线](results/experiment_a/) · [实验 B 对照](results/experiment_b/) · [实验 C 汇总](results/experiment_c/) · [全部四张表](docs/third-pr/results.md)

在仓库根目录使用 Python 3.12 即可检查公开表格，无需下载数据或权重。脚本核对汇总记录与报告的一致性，无法替代基于逐条预测的重新评测。

```bash
python experiments/verify_experiments_ac.py
```

## 实验 B 的发现

在 C-STANCE 子任务 A 上，使用 33,416 个训练配对、7,284 个校准配对和 7,424 个测试配对。Laya 微调组报告十个配对种子的均值，准确率同时列出样本标准差。Kev 使用种子 0。ECE 按最高置信度分 15 个等宽箱计算。

| 模型 | 准确率（%） | Macro-F1 | ECE 校准前 → 校准后 |
|---|---:|---:|---:|
| 原始 Laya | 42.32 | 0.4076 | 0.2875 → 0.0170 |
| Laya · Soft CE | 44.25 ± 0.55 | 0.4361 | 0.0186 → 0.0167 |
| Laya · RLCD | 43.65 ± 0.32 | 0.4288 | 0.0143 → 0.0150 |
| 原始 Kev-0.8B | 47.24 | 0.4568 | 0.2945 → 0.0426 |
| 微调 Kev-0.8B | 82.42 | 0.8242 | 0.0299 → 0.0058 |
| 原始 Kev-4B | 57.49 | 0.5732 | 0.2449 → 0.0235 |
| 微调 Kev-4B | 86.40 | 0.8639 | 0.0283 → 0.0101 |

在冻结 Laya 编码器的条件下，RLCD 相对 Soft CE 的平均准确率低 0.60 个百分点，校准前 ECE 较低，NLL 与 Brier 分数较高。25 个检查点在温度缩放前后的预测类别均保持不变。

联合微调后，Kev-4B 比 Kev-0.8B 多答对 295 个配对。在 RTX 5060 Laptop 8 GiB 上，二者单条延迟中位数分别为 330.97 和 62.49 毫秒，批量为 4 时的吞吐量分别为每秒 7.56 和 40.99 对。4B 的计时包含部分权重传输。新增的监督分类器与生成式模型对照见第三次进展。

## 直接核查已发布的结果

在仓库根目录用 Python 3.12 运行下列命令。只需标准库，无需 GPU、原始数据或模型。脚本核对结果行、配对差值、训练更新次数、可靠性分箱和测速对应的检查点，输出分类与概率指标。若需从原始候选分数重新计算指标，请按下文运行训练和评价。

```bash
python experiments/verify_experiment_b.py
```

| 报告内容 | 可核查的数据 |
|---|---|
| 表 7、表 8 | [Laya 42 行](results/experiment_b/laya_metrics.csv)、[Kev 8 行](results/experiment_b/kev_metrics.csv) |
| 图 1、图 2 | [RLCD 减 Soft CE 的配对差值](results/experiment_b/laya_paired.csv)、[各非空分箱的样本数、正确数和平均置信度](results/experiment_b/reliability_bins.csv) |
| 表 9 | [七个检查点在批量 1 和 4 下的测速](results/experiment_b/efficiency.csv)，微调模型取种子 0 |
| 训练与补充实验 | [Laya 更新与资源](results/experiment_b/laya_training.csv)、[Kev 逐轮资源](results/experiment_b/kev_training.csv)、[Kev-0.8B 本地有效批量 64](results/experiment_b/kev_local_supplement.csv) |

## 复现实验 B

以下命令以 Linux x86-64 或 WSL2、Python 3.12、Git、uv 及可用的 NVIDIA CUDA 环境为前提。所有命令均从本仓库根目录运行。数据与权重由对应项目分发。训练会产生较大的权重与中间结果，请为各次运行预留空间。

### 1. 固定上游源码和数据

```bash
git clone https://github.com/NandhaKishorM/laya.git laya
git -C laya checkout a105ae3e720666d8b75907ce2e77576344829718
git clone https://github.com/chenyez/C-STANCE.git C-STANCE
git -C C-STANCE checkout f1e99fc5b49e517ac90fbdf1bd19a5f254958809
git clone https://github.com/jaredpalmer/kev.git kev
git -C kev checkout 8a7112ba714dabcf36c3ea76c31088f55c023ac6
uv sync --locked --python 3.12
mkdir -p data
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
uv run --locked python prepare_c_stance_laya_jsonl.py
```

[协议文件](configs/laya_full.yaml)登记类别顺序、划分指纹和 Laya 超参数。官方训练集的两组冲突沿用首次审计的裁决，保留原始记录号。官方 val 全部用于拟合温度，test 仅用于评估。重新生成时已有文件会逐行核对。

### 2. Laya 冻结编码器微调与校准

实测使用 RTX 5060 Laptop、PyTorch 2.9.1+cu128。首次获取固定快照需联网，后续训练读取本地缓存。先用 `--list` 查看剩余组合。正式队列按种子 0 至 9 顺序运行两种目标，读取第三轮权重进行校准和测试。

```bash
uv run --locked python -c "from huggingface_hub import snapshot_download; snapshot_download('convaiinnovations/laya-multilingual', revision='f935c1d79e8b3328927e9a25468ef2df487aa9b4')"
uv run --locked python experiments/laya_full/run_remaining.py --list
uv run --locked python experiments/laya_full/run_remaining.py
uv run --locked python experiments/laya_full/calibrate.py --all
uv run --locked python experiments/laya_full/evaluate.py
```

结果写入 `results/laya_full/`。对照 `metrics.csv` 和 `paired_comparison.csv` 分别检查 42 行指标、20 行差值。训练中记录混合精度跳步，RLCD 共跳过 27 次，Soft CE 未跳步。

### 3. Kev 两种规模的联合微调

主实验使用 RTX 3090 24 GiB、PyTorch 2.8.0+cu128 和原生 PyTorch 算子。单独创建环境以免改变 Laya 的依赖。若在另一台机器上训练，请保留相同的源码检出、配置和三份 JSONL 的相对路径，并在该机器设置 `HF_HUB_CACHE`。

```bash
uv venv --python 3.12 .venv-3090
uv pip install --python .venv-3090/bin/python torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv-3090/bin/python torch==2.8.0 transformers==5.24.1 peft==0.21.3 accelerate==1.16.0 pydantic==2.14.4 pandas==3.1.2 pyarrow==26.0.1 numpy==2.3.2 pyyaml==6.0.2
export KEV_RESULTS="$PWD/results/kev_3090"
.venv-3090/bin/python experiments/kev_full/autodl.py prepare
.venv-3090/bin/python experiments/kev_full/autodl.py both
```

`prepare` 按固定的适配器版本和各自的 `provenance.json` 获取骨干。已有缓存时也可直接运行 `both`，或用 `0.8b`、`4b` 单独运行。训练脚本联合更新已有的 LoRA 与指针头，冻结其余权重。有效批量为 256，显存不足时重算当前窗口，实测 0.8B、4B 的最终微批量分别为 128、64。

每个规模的输出在 `$KEV_RESULTS/<规模>/formal/batch_256_torch/effective_256_stage_0GiB/seed_0/`，包含 `metrics.csv` 的四行结果。目录名中的 256 记录初始请求批量，实际微批量见 `physical_batch.txt`。

### 4. 本地推理效率和补充运行

回到第 2 步的设备和环境。确保本机的 `HF_HUB_CACHE` 已包含两种 Kev 快照及骨干，并将 `KEV_RESULTS` 指向第 3 步的输出根目录。跨设备运行时需在本地保留各自的 `checkpoint.pt`、`metrics.csv` 和两份 `*_test_batch256.npz`。测速还会读取第 2 步的 Laya 检查点与测试分数。

```bash
export KEV_RESULTS="$PWD/results/kev_3090"
uv run --locked --with peft==0.21.3 --with accelerate==1.16.0 python experiments/inference_efficiency/benchmark.py
```

默认抽样种子 42，固定 256 个配对，预热后运行三遍。结果写入 `results/inference_efficiency/sample256/`。评估包含分词、前向和类别回传，排除加载与磁盘读写。设备不同会改变耗时、权重放置和实际微批量。

附录中的 Kev-0.8B 补充运行使用有效批量 64，独立保存于 `results/kev_full/`。

```bash
KEV_RESULTS="$PWD/results/kev_full" uv run --locked --with peft==0.21.3 --with accelerate==1.16.0 python experiments/kev_full/run.py --model 0.8b --seed 0 --micro-batch 4 --effective-batch 64
```

### 版本与方法来源

模型原理、损失函数与校准推导的来源见[报告第二章及参考文献](docs/second-pr/BX2609501-潘崇林-08-Other-SystemOne立场识别.md)。公开脚本统一了缓存和输出路径，数据冲突核验改用目标文本的 SHA-256。训练汇总保留当时的脚本指纹，Laya 的四次运行与其余十六次记录了两个版本的公共模块。复现实验使用本次发布的代码，原始检查点、逐条预测和完整日志留在本地。

## 首次进展与先导实验

[第一次提交的说明及复现命令](https://github.com/Decade-rider/System-_One_Model_fine-tuning/blob/93353f3cf7f2a97748752d1b781c6fc3dbc47802/README.md)记录了 120 条练习样本、300 个验证配对和六条样本的诊断过程。参见[先导结果](results/laya_pilot/summary.json)和[校准切片报告](results/laya_pilot/train_report.json)。
