"""一次评价原始模型和全部配对种子，生成逐模型指标与同种子差值。"""

import argparse
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from laya.common import ece_score

from common import (ROOT, checkpoint_info, gold_ids, load_protocol, load_rows, log_probabilities,
                    new_file, read_json, run_dir, score_rows)


METRICS = ["accuracy", "macro_f1", "nll", "brier", "ece"]


def metrics(scores, gold, temperature, bins):
    log_p = log_probabilities(scores, temperature)
    p = np.exp(log_p)
    pred = scores.argmax(axis=1)  # 正温度缩放保持 argmax
    classes = np.arange(scores.shape[1])
    confusion = np.zeros((len(classes), len(classes)), dtype=np.int64)
    # 行是真实类，列是预测类。某类的 F1 = 2 × 对角线计数 /（行和 + 列和），
    # 对三类 F1 等权取平均即 Macro-F1。
    np.add.at(confusion, (gold, pred), 1)
    denominator = confusion.sum(axis=0) + confusion.sum(axis=1)
    f1 = np.divide(2 * confusion.diagonal(), denominator, out=np.zeros(len(classes)),
                   where=denominator != 0)
    correct = pred == gold
    return {
        "accuracy": float(correct.mean()), "macro_f1": float(f1.mean()),
        "nll": float(-log_p[np.arange(len(gold)), gold].mean()),
        "brier": float(np.square(p - (gold[:, None] == classes)).sum(axis=1).mean()),
        "ece": float(ece_score(p.max(axis=1), correct, bins=bins)),
    }


def predictions(cfg, path, identity, checkpoint, rows, gold):
    # 元数据把缓存分数绑定到权重、测试集和类别顺序。中断重跑时可直接复用。
    provenance = dict(**identity, test_sha256=cfg["splits"]["test"]["sha256"], labels=cfg["labels"])
    ids = np.array([row["meta"]["source_record"] for row in rows])
    columns = [f"logit_{label}" for label in cfg["labels"]]
    if path.exists():
        table = pq.read_table(path)
        if json.loads(table.schema.metadata[b"laya_full"]) != provenance:
            raise ValueError(f"预测文件来自其他配置：{path}")
        if (not np.array_equal(table["source_record"].to_numpy(), ids)
                or not np.array_equal(table["gold_id"].to_numpy(), gold)):
            raise ValueError(f"预测行与测试集不匹配：{path}")
        scores = np.column_stack([table[c].to_numpy() for c in columns])
        if not np.isfinite(scores).all():
            raise ValueError(f"预测中出现非有限 logits：{path}")
        return scores
    scores = score_rows(cfg, checkpoint, rows)
    data = {"source_record": ids, "gold_id": gold}
    data.update({name: scores[:, i] for i, name in enumerate(columns)})
    table = pa.table(data).replace_schema_metadata({b"laya_full": json.dumps(provenance).encode()})
    with new_file(path) as temporary:
        pq.write_table(table, temporary)
    return scores


def write_summary(path, frame):
    body = frame.to_csv(index=False, lineterminator="\n").encode("utf-8-sig")
    if path.exists():
        if path.read_bytes() != body:
            raise FileExistsError(f"已有不同的汇总结果：{path}")
        return
    with new_file(path) as temporary:
        temporary.write_bytes(body)


def evaluate(cfg):
    models = [("base", None)]
    models.extend((method, seed) for method in cfg["losses"] for seed in cfg["seeds"])
    frozen = []
    # 先核对所有模型和温度，再读取 test；中途不可按测试结果更换模型。
    print(f"正在核对 {len(models)} 份模型权重和校准记录……", flush=True)
    for method, seed in models:
        directory = run_dir(cfg, method, seed)
        checkpoint, identity = checkpoint_info(cfg, method, seed)
        calibration = read_json(directory / "calibration.json")
        if (any(calibration.get(k) != v for k, v in identity.items())
                or calibration["calibration_split"] != cfg["splits"]["calibration"]
                or calibration["items"] != cfg["splits"]["calibration"]["count"]):
            raise ValueError(f"校准记录与当前配置不一致：{directory}")
        temperature = calibration["temperature"]
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"校准温度无效：{directory}")
        frozen.append((directory, checkpoint, identity, temperature))

    rows = load_rows(cfg, "test")
    gold = gold_ids(cfg, rows)
    results = []
    for index, (directory, checkpoint, identity, temperature) in enumerate(frozen, 1):
        label = "原始模型" if identity["seed"] is None else f"{identity['method']} seed={identity['seed']}"
        print(f"[{index}/{len(frozen)}] 测试 {label}", flush=True)
        # 每个模型只需一份测试 logits。对这些分数分别使用 1 和校准集拟合的 T，
        # 得到两行指标，使概率变化可以明确归因于温度缩放。
        scores = predictions(cfg, directory / "test_predictions.parquet", identity,
                             checkpoint, rows, gold)
        for condition, t in [("raw", 1.0), ("calibrated", temperature)]:
            results.append(dict(method=identity["method"], seed=identity["seed"],
                                condition=condition, temperature=t, test_pairs=len(rows),
                                **metrics(scores, gold, t, cfg["evaluation"]["ece_bins"])))
    frame = pd.DataFrame(results).astype({"seed": "Int64"})
    keys = ["seed", "condition"]
    # 先按种子和温度条件对齐，再逐列做 RLCD 减 Soft CE。
    # 例如 seed=0 的 raw 只与另一个方法的 seed=0、raw 相减。
    ce = frame[frame.method == "soft_ce"].set_index(keys)
    rlcd = frame[frame.method == "rlcd"].set_index(keys)
    delta = (rlcd[METRICS] - ce[METRICS]).add_prefix("rlcd_minus_soft_ce_").reset_index()
    root = ROOT / cfg["output"]
    write_summary(root / "metrics.csv", frame)
    write_summary(root / "paired_comparison.csv", delta)
    print(f"{len(frame)} 行指标、{len(delta)} 行配对差值，保存于 {root}")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    evaluate(load_protocol())
