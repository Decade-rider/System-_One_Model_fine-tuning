"""从同一原始快照训练一个方法和种子。示例：train.py --method soft_ce --seed 0"""

import argparse
import csv
import math
from dataclasses import asdict
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import torch
from laya.common import uses_parallel_layout
from laya.train import TrainConfig, load_checkpoint, optimizer_updates, save_checkpoint, train_model
from torch.optim.optimizer import register_optimizer_step_post_hook

from common import (checkpoint_info, encode_rows, gold_ids, load_protocol, load_rows,
                    log_probabilities, raw_logits, run_dir, save_json, sha256)


def train(cfg, method, seed):
    destination = run_dir(cfg, method, seed)
    if destination.exists():
        raise FileExistsError(destination)
    device = torch.device(cfg["device"])
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("正式训练配置需要 CUDA")
    base, identity = checkpoint_info(cfg, "base", None)
    model, tok, model_cfg = load_checkpoint(str(base))
    # cfg 是项目 YAML；model_cfg 描述原始模型的结构；options 是传给 Laya 的训练参数。
    # 两组先读同一份 training。--method soft_ce 映射为 Laya 的 "soft-ce"；
    # --method rlcd 则选 "rlcd" 并带入噪声采样参数。真正计算损失在 train_model 内。
    options = TrainConfig(**cfg["training"], **(cfg["rlcd"] if method == "rlcd" else {}),
                          loss=cfg["losses"][method], seed=seed)
    options.validate()
    rows = load_rows(cfg, "train")
    # 一条 row 对应一条微博和一个指定目标。items 包含模型输入与 one-hot 监督；
    # gold 保存同一行真实标签的列号，轮末用它从三个 log 概率中选出正确的一列。
    items = encode_rows(cfg, tok, rows)
    gold = gold_ids(cfg, rows)
    # 最后一个参数 1 表示只算一轮。33,416 条分成 4,177 个微批次：
    # 522 个完整累积窗口各含 8 个微批次，最后 1 个窗口仅含 1 个微批次。
    planned = optimizer_updates(len(items), options.micro_batch, options.grad_accum, 1)

    destination.parent.mkdir(parents=True, exist_ok=True)
    # 仅完整运行才发布到 seed_N；失败目录保留训练日志，重试可另起一次。
    work = Path(mkdtemp(dir=destination.parent, prefix=f".{destination.name}-"))
    print(f"训练日志：{work}", flush=True)
    applied = 0

    def count_update(optimizer, args, kwargs):
        # 这是 PyTorch 在优化器 step 执行完后触发的回调。nonlocal 让它累加
        # 外层 train() 的 applied；每次 backward() 只累积梯度，不触发这个回调。
        nonlocal applied
        if isinstance(optimizer, torch.optim.AdamW):
            applied += 1

    # 首次 CUDA 运算前，WSL 下仅 is_available() 不会初始化显存统计器。
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)
    previous_updates = 0
    started = perf_counter()
    epoch_start = started
    with (work / "training.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "mean_objective", "train_nll", "planned_windows",
                         "applied_updates", "skipped_windows", "training_seconds", "diagnostic_seconds"])

        def end_epoch(epoch, objective):
            # train_model 每遍历完一次训练集才调用这里；epoch 从 0 开始。
            # objective 是本轮各微批次训练目标的均值，计算时模型参数一直在更新。
            nonlocal previous_updates, epoch_start
            torch.cuda.synchronize(device)
            training_seconds = perf_counter() - epoch_start
            # applied 是跨轮的累计次数。减去上一轮末的快照，得到这一轮的更新数；
            # planned - updates 就是窗口结束但优化器跳过 step 的次数。
            updates = applied - previous_updates
            if not math.isfinite(objective) or not 0 < updates <= planned:
                raise RuntimeError(f"第 {epoch + 1} 轮异常：loss={objective}, updates={updates}/{planned}")
            # 用轮末权重和 T=1 在全训练集计算共同的 NLL。恢复模块模式与 RNG，
            # 避免评估改变下一轮 dropout 或 RLCD 噪声。
            diagnostic_start = perf_counter()
            modes = [(module, module.training) for module in model.modules()]
            try:
                with torch.random.fork_rng(devices=[device]):
                    scores = raw_logits(cfg, model, tok, model_cfg, items)
            finally:
                for module, training in modes:
                    module.training = training
            # scores[i, j] 是轮末模型给记录 i 的类别 j 打的原始分。取 T=1 的
            # log_softmax，再用 [i, gold[i]] 逐行取人工标签的 log 概率，取负均值。
            nll = -log_probabilities(scores, 1.0)[range(len(gold)), gold].mean()
            writer.writerow([epoch + 1, objective, nll, planned, updates, planned - updates,
                             training_seconds, perf_counter() - diagnostic_start])
            stream.flush()
            previous_updates = applied
            epoch_start = perf_counter()

        # 固定版本使用非 fused AdamW。GradScaler 跳步时不会调用 optimizer.step。
        # 学习率和梯度累积完全交给上游；这里只统计调用次数。
        with register_optimizer_step_post_hook(count_update):
            # 执行从这里进入 laya/laya/train.py 的 train_model：
            # 打乱行序 → 微批次前向 → 根据 options.loss 求损失 → 累积梯度 →
            # 窗口末尝试更新 → 每轮末调用上方 end_epoch；所有轮次结束后才返回。
            train_model(model, tok, items, options, device, options.max_len, options.head_max_len,
                        on_epoch_end=end_epoch, parallel=uses_parallel_layout(model_cfg))

    # 循环已结束，model 此刻装的是最后一轮的权重。train_nll 只写日志，
    # 选取检查点时不根据 NLL 排序，校准温度由 calibrate.py 另行拟合。
    checkpoint = work / "checkpoint"
    save_checkpoint(model, tok, dict(model_cfg, max_len=options.max_len,
                                     head_max_len=options.head_max_len), str(checkpoint))
    save_json(work / "run.json", {
        "protocol_id": cfg["protocol_id"], "method": method, "seed": seed,
        "training": asdict(options), "selected_epoch": options.epochs,
        "base": cfg["model"], "base_weights_sha256": identity["weights_sha256"],
        "weights_sha256": sha256(checkpoint / "model.safetensors"),
        "train_split": cfg["splits"]["train"], "train_items": len(items),
        "labels": cfg["labels"], "planned_windows": planned * options.epochs,
        "applied_updates": applied, "device": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "seconds_including_diagnostics_and_save": perf_counter() - started,
        "script_sha256": {name: sha256(Path(__file__).with_name(name))
                          for name in ("train.py", "common.py")},
    })
    work.rename(destination)
    print(f"已保存第 {options.epochs} 轮检查点：{destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=["soft_ce", "rlcd"])
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()
    train(load_protocol(), args.method, args.seed)
