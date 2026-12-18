"""VS Code 一键顺序运行三个种子的训练、温度校准、测试。"""
import argparse
import fcntl
import gc
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ.setdefault("HF_HUB_CACHE", str(Path(os.getenv("HF_HOME", Path.home()/".cache/huggingface")) / "hub"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
if __name__ == "__main__":
    print("正在加载离线环境与 RoBERTa 配置，WSL 首次加载可能需要约 1–2 分钟……")

import numpy as np
import pandas as pd
import torch
import yaml
from laya.calibrate import MIN_TYPE_N, fit_one_temperature
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .train import OUTPUT, CONFIG, ROOT, run_seed, batch, encode, snapshot
from experiments.laya_full.common import load_rows, gold_ids, new_file, read_json, save_json, sha256

# 沿用实验 B 的指标口径和汇总写入检查。evaluate.py 原入口使用同目录导入。
sys.path.insert(0, str(ROOT / "experiments/laya_full"))
from evaluate import METRICS, metrics, write_summary


def predict(directory, split, data, rows, encoded, weights):
    dest = directory / f"{split}.npz"
    ids = np.array([row["meta"]["source_record"] for row in rows])
    gold = gold_ids(data, rows)
    key = json.dumps([weights, data["splits"][split], data["labels"]], sort_keys=True)
    if dest.exists():
        with np.load(dest, allow_pickle=False) as cached:
            if (cached["key"].item() != key or not np.array_equal(ids, cached["ids"])
                    or not np.array_equal(gold, cached["gold"])):
                raise ValueError(f"预测缓存与当前样本或模型不一致 {dest}")
            scores = cached["scores"]
            seconds = float(cached["seconds"])
    else:
        model = AutoModelForSequenceClassification.from_pretrained(directory, local_files_only=True)
        if model.config.id2label != dict(enumerate(data["labels"])):
            raise ValueError("标签顺序不一致")
        model.cuda().eval()
        scores = np.empty((len(rows), len(data["labels"])), dtype=np.float32)
        # 按长度分批，预测后写回原始行序。推理阶段不向模型传入金标。
        order = sorted(range(len(rows)), key=lambda i: len(encoded[i][0]))
        torch.cuda.synchronize()
        start = perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for offset in range(0, len(rows), 32):
                indices = order[offset:offset+32]
                inputs = batch(encoded, indices)
                del inputs["labels"]
                scores[indices] = model(**inputs).logits.float().cpu().numpy()
        seconds = perf_counter()-start
    if scores.shape != (len(rows), len(data["labels"])) or not np.isfinite(scores).all():
        raise ValueError("预测分数异常")
    if not dest.exists():
        with new_file(dest) as tmp, tmp.open("wb") as f:
            np.savez(f, ids=ids, gold=gold, scores=scores, key=key, seconds=seconds)
    return scores, gold, seconds


def evaluate(spec, data, tokenizer, limit):
    seeds = spec["training"]["seeds"]
    dirs = {s: OUTPUT / f"seed_{s}" for s in seeds}
    temps, results = {}, []
    hashes = {}
    for seed, directory in dirs.items():
        run = read_json(directory / "run.json")
        identity = run["identity"]
        weights = sha256(directory / "model.safetensors")
        if (identity["seed"] != seed or identity["settings"] != spec["training"]
                or identity["splits"] != data["splits"] or identity["labels"] != data["labels"]
                or identity["model"] != spec["model"] or run["weights_sha256"] != weights
                or len(run["epochs"]) != spec["training"]["epochs"] or not run["reload_check"]):
            raise ValueError(f"检查点不匹配 {directory}")
        hashes[seed] = weights
    # 所有种子完成校准后才打开 test，正标量温度不改变类别顺序。
    for split in ("calibration", "test"):
        rows = load_rows(data, split)
        encoded = encode(rows, tokenizer, data["labels"], limit)
        for seed, directory in dirs.items():
            print(f"{split} | seed {seed} | {len(rows)} 对")
            scores, gold, seconds = predict(directory, split, data, rows, encoded, hashes[seed])
            if split == "calibration":
                path = directory / "calibration.json"
                provenance = dict(weights=hashes[seed], split=data["splits"][split],
                                  predictions=sha256(directory / "calibration.npz"))
                if path.exists():
                    record = read_json(path)
                    if record["provenance"] != provenance:
                        raise ValueError("温度来源不一致")
                    temp = record["temperature"]
                else:
                    targets = np.eye(len(data["labels"]), dtype=np.float32)[gold]
                    temp = float(fit_one_temperature(list(zip(scores, targets, strict=True)), min_n=MIN_TYPE_N))
                    save_json(path, dict(provenance=provenance, temperature=temp))
                if not np.isfinite(temp) or temp <= 0:
                    raise ValueError("温度异常")
                temps[seed] = temp
                print(f"校准温度 {temp:.5f}")
            else:
                for condition, t in [("raw", 1.), ("calibrated", temps[seed])]:
                    results.append(dict(method="roberta", seed=seed, condition=condition,
                                        temperature=t, test_pairs=len(rows), inference_s=seconds,
                                        **metrics(scores, gold, t, data["evaluation"]["ece_bins"])))
    frame = pd.DataFrame(results)
    summary = frame.groupby("condition", sort=False)[METRICS].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    write_summary(OUTPUT / "metrics.csv", frame)
    write_summary(OUTPUT / "summary.csv", summary.reset_index())
    print(frame.round(5).to_string(index=False))
    print(summary.round(5).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--check", action="store_true", help="只读预检")
    selection.add_argument("--all", action="store_true", help="运行整个 RoBERTa 实验")
    args = parser.parse_args()
    spec = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    data = yaml.safe_load((ROOT / spec["data_config"]).read_text(encoding="utf-8"))
    cfg = spec["training"]
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("本配置需要 CUDA 和 BF16")
    path = snapshot(spec["model"])
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tok.pad_token_id != 0:
        raise ValueError("非预期 padding ID")
    limit = json.loads((path / "config.json").read_text())["max_position_embeddings"]
    print(f"{torch.cuda.get_device_name()} | BF16 | 每次 {cfg['epochs']} 轮 | 有效 batch {cfg['batch_size']} | "
          f"单次前向最多 {cfg['max_tokens']} tokens | 种子 {cfg['seeds']}")
    if args.check:
        for split in data["splits"]:
            print(split, len(load_rows(data, split)), "对，指纹已核对")
        print("预检成功，未训练或评价")
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = perf_counter()
        examples = encode(load_rows(data, "train"), tok, data["labels"], limit)
        for i, seed in enumerate(cfg["seeds"], 1):
            print(f"[{i}/{len(cfg['seeds'])}] 训练 seed {seed}")
            run_seed(seed, prepared=(path, examples))
            gc.collect()
            torch.cuda.empty_cache()
        del examples
        evaluate(spec, data, tok, limit)
        print(f"本次运行完成，用时 {(perf_counter()-start)/60:.1f} 分钟，输出 {OUTPUT}")


if __name__ == "__main__":
    main()
