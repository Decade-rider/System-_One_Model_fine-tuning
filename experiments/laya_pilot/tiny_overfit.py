"""在固定的六条训练样本上检验冻结骨干后的拟合能力。"""

import json
import math

import torch
from laya.common import uses_parallel_layout
from laya.train import TrainConfig, calibration_records, items_from_rows, load_checkpoint, train_model

from common import LABELS, SAMPLE, base_checkpoint


def run_tiny_overfit(base):
    groups = [
        (kind, label)
        for kind in ("noun_phrases", "clauses")
        for label in LABELS
    ]

    # 固定取文件中每组的第一条，不根据模型是否容易答对来挑样本。
    selected = {}
    with SAMPLE.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            key = (row["meta"]["target_type"], row["expected"]["stance"])
            selected.setdefault(key, row)
    rows = [selected[group] for group in groups]

    device = torch.device("cuda:0")
    model, tok, cfg = load_checkpoint(str(base))
    model.to(device)
    max_len = cfg["max_len"]
    head_max_len = cfg["head_max_len"]
    parallel = uses_parallel_layout(cfg)

    for row in rows:
        assert tuple(row["questions"]["stance"]["criteria"]) == LABELS
        assert "option_order" not in row["questions"]["stance"]

    items, skipped = items_from_rows(
        tok, rows, max_len, head_max_len, label_smoothing=0.0
    )
    assert len(items) == 6 and not skipped, (len(items), skipped)

    def evaluate(stage):
        records = calibration_records(
            model, tok, items, device, max_len, head_max_len,
            batch_size=3, parallel=parallel,
        )
        correct = 0
        losses = []
        print(f"\n===== {stage}：同一批 6 条，T=1 =====")
        for row, (_, logits, target, k) in zip(rows, records, strict=True):
            assert k == len(LABELS)
            z = torch.as_tensor(logits, dtype=torch.float64)
            assert torch.isfinite(z).all(), "评估时出现非有限 logits"

            # log_softmax 直接给出 log(p)，用于稳定计算单条 NLL。
            log_p = torch.log_softmax(z, dim=0)
            gold = LABELS.index(row["expected"]["stance"])
            assert int(torch.as_tensor(target).argmax()) == gold
            pred = int(log_p.argmax())
            correct += int(pred == gold)
            losses.append(-log_p[gold].item())

            print(
                f"记录 {row['meta']['source_record']:5d}  "
                f"{row['meta']['target_type']:12s}  "
                f"人工={LABELS[gold]}  预测={LABELS[pred]}  "
                f"P(正确标签)={log_p[gold].exp().item():.4f}"
            )

        nll = sum(losses) / len(losses)
        print(f"{stage}：{correct}/6，平均 NLL={nll:.4f}", flush=True)
        return correct, nll

    before_acc, before_nll = evaluate("训练前")

    config = TrainConfig(
        freeze_encoder=True,
        loss="soft-ce",
        label_smoothing=0.0,
        head_lr=1e-4,
        epochs=40,
        micro_batch=3,
        grad_accum=1,
        seed=0,
    )

    def check_epoch(epoch, mean_loss):
        if not math.isfinite(mean_loss):
            raise FloatingPointError(f"第 {epoch + 1} 轮出现非有限 loss：{mean_loss}")

    train_model(
        model, tok, items, config, device, max_len, head_max_len,
        on_epoch_end=check_epoch, parallel=parallel,
    )

    after_acc, after_nll = evaluate("训练后")
    passed = after_acc == 6 and after_nll <= 0.20 and after_nll < before_nll
    print(f"\n答对数：{before_acc}/6 -> {after_acc}/6")
    print(f"训练集 NLL：{before_nll:.4f} -> {after_nll:.4f}")
    print("本次严格标准：", "通过" if passed else "未完全达到")


if __name__ == "__main__":
    run_tiny_overfit(base_checkpoint())
