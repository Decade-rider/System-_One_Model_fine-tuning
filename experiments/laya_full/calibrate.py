"""为一个冻结模型拟合标量温度。示例：calibrate.py --method base"""

import argparse

import numpy as np
from laya.calibrate import MIN_TYPE_N, fit_one_temperature
from laya.common import TEMP_MAX, TEMP_MIN

from common import (checkpoint_info, gold_ids, load_protocol, load_rows, log_probabilities,
                    read_json, run_dir, save_json, score_rows)


def calibrate(cfg, method, seed):
    directory = run_dir(cfg, method, seed)
    checkpoint, identity = checkpoint_info(cfg, method, seed)
    output = directory / "calibration.json"
    expected = dict(**identity, calibration_split=cfg["splits"]["calibration"])
    if output.exists():
        saved = read_json(output)
        if any(saved.get(k) != v for k, v in expected.items()):
            raise ValueError(f"已有校准记录与当前模型不一致：{output}")
        print(f"已有校准结果：{output}")
        return
    rows = load_rows(cfg, "calibration")
    gold = gold_ids(cfg, rows)
    scores = score_rows(cfg, checkpoint, rows)
    # 例如 gold 中的列号 1 变成 [0, 1, 0]。固定这批 logits 和标签，
    # 下面只拟合一个共享标量 T，使校准集平均负对数似然尽量小。
    targets = np.eye(len(cfg["labels"]), dtype=np.float32)[gold]
    # 整个校准集只有 choice 一种题型，拟合一个题型温度。
    temperature = fit_one_temperature(list(zip(scores, targets, strict=True)), min_n=MIN_TYPE_N)

    def nll(t):
        # 同一批分数分别用 T=1 和拟合温度计算 NLL，可单独量出温度的影响。
        return float(-log_probabilities(scores, t)[np.arange(len(gold)), gold].mean())

    directory.mkdir(parents=True, exist_ok=True)
    if method == "base" and not (directory / "run.json").exists():
        save_json(directory / "run.json", dict(**identity, base=cfg["model"], labels=cfg["labels"]))
    save_json(output, dict(**expected, temperature=temperature, items=len(rows),
                           fit="laya.fit_one_temperature", temperature_bounds=[TEMP_MIN, TEMP_MAX],
                           nll_raw=nll(1.0), nll_calibrated=nll(temperature)))
    print(f"T={temperature:.6g}，已保存 {output}")


def calibrate_all(cfg):
    models = [("base", None)]
    models.extend((method, seed) for seed in cfg["seeds"] for method in cfg["losses"])
    for index, (method, seed) in enumerate(models, 1):
        label = "原始模型" if seed is None else f"{method} seed={seed}"
        print(f"[{index}/{len(models)}] {label}", flush=True)
        calibrate(cfg, method, seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--method", choices=["base", "soft_ce", "rlcd"])
    target.add_argument("--all", action="store_true", help="顺序校准原始模型和全部配对种子")
    parser.add_argument("--seed", type=int, help="微调组必填；原始模型省略")
    args = parser.parse_args()
    if args.all:
        if args.seed is not None:
            parser.error("--all 已包含配置中的全部种子，请省略 --seed")
        calibrate_all(load_protocol())
    else:
        calibrate(load_protocol(), args.method, args.seed)
