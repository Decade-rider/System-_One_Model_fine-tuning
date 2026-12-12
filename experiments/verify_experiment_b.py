"""Check published experiment B summaries with Python's standard library."""
import csv
from math import isclose
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1] / "results" / "experiment_b"
N = 7424
METRICS = ("accuracy", "macro_f1", "nll", "brier", "ece")


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y, label):
    check(isclose(float(x), float(y), rel_tol=0, abs_tol=1e-10), f"{label}: {x} != {y}")


def index(name, keys, expected):
    rows = read(name)
    table = {tuple(r[k] for k in keys): r for r in rows}
    check(len(table) == len(rows) == expected, f"Missing or duplicate rows in {name}")
    return table


def main():
    laya = index("laya_metrics", ["method", "seed", "condition"], 42)
    kev = index("kev_metrics", ["model", "checkpoint", "condition"], 8)
    supplement = index("kev_local_supplement", ["model", "checkpoint", "condition"], 4)
    seeds = list(map(str, range(10)))
    pairs = index("laya_paired", ["seed", "condition"], 20)
    training = index("laya_training", ["method", "seed"], 20)
    resources = index("kev_training", ["model", "epoch"], 6)
    models = {"Laya": (laya, "base", "")}
    for method in ("soft_ce", "rlcd"):
        for seed in seeds:
            models[f"{method}/{seed}"] = (laya, method, seed)
            r = training[method, seed]
            check(int(r["planned"]) == int(r["updates"]) + int(r["skipped"]) == 1569, "Update count")
    for size, batch in (("0.8b", 128), ("4b", 64)):
        for epoch in ("1", "2", "3"):
            r = resources[size, epoch]
            check(int(r["final_micro_batch"]) == batch and int(r["effective_batch"]) == 256, "Kev batch size")
        for state in ("base", "finetuned"):
            key = "Kev-" + size.upper() + (" base" if state == "base" else "")
            models[key] = (kev, size, state)
            if size == "0.8b":
                models[key + " local"] = (supplement, size, state)

    for key, (table, m, s) in models.items():
        raw = table[m, s, "raw"]
        cal = table[m, s, "calibrated"]
        close(raw["temperature"], 1, key)
        check(float(cal["temperature"]) > 0, key)
        for row in (raw, cal):
            check(int(row.get("pairs", row.get("test_pairs"))) == N, key)
        for col in ("accuracy", "macro_f1"):
            close(raw[col], cal[col], key + " " + col)

    for seed in seeds:
        for cond in ("raw", "calibrated"):
            for col in METRICS:
                delta = float(laya["rlcd", seed, cond][col]) - float(laya["soft_ce", seed, cond][col])
                close(delta, pairs[seed, cond]["rlcd_minus_soft_ce_" + col], f"{seed} {cond} {col}")

    bins = read("reliability_bins")
    for key in ("Laya", "Kev-0.8B", "Kev-4B"):
        table, m, s = models[key]
        for cond in ("raw", "calibrated"):
            group = [r for r in bins if r["model"] == key and r["condition"] == cond]
            check(len({int(r["bin"]) for r in group}) == len(group), "Duplicate bin")
            check(sum(int(r["count"]) for r in group) == N, "Bin count")
            hits = sum(int(r["correct"]) for r in group)
            ece = sum(abs(int(r["correct"]) - int(r["count"]) * float(r["mean_confidence"])) for r in group) / N
            close(hits / N, table[m, s, cond]["accuracy"], key + " binned accuracy")
            close(ece, table[m, s, cond]["ece"], key + " ECE")

    speed = index("efficiency", ["model", "batch"], 14)
    for name, key in {"base": "Laya", "soft_ce": "soft_ce/0", "rlcd": "rlcd/0",
                      "0.8b": "Kev-0.8B", "4b": "Kev-4B",
                      "0.8b_base": "Kev-0.8B base", "4b_base": "Kev-4B base"}.items():
        table, m, s = models[key]
        for batch in ("1", "4"):
            row = speed[name, batch]
            for col in ("accuracy", "macro_f1"):
                close(row[col], table[m, s, "raw"][col], name + " " + col)
            check(0 < float(row["p50_ms"]) <= float(row["p95_ms"]), "Latency")
            check(float(row["pairs_s"]) > 0 and 0 <= float(row["agreement"]) <= 1, "Throughput or agreement")

    print("Verified 50 main and 4 supplemental rows, 20 paired contrasts, 6 reliability curves and 14 timings.")
    print("Model                  Accuracy (%)   Macro-F1   NLL       Brier     ECE (before -> after)")
    for name in ("Laya", "soft_ce", "rlcd", "Kev-0.8B base", "Kev-0.8B", "Kev-4B base", "Kev-4B"):
        keys = [f"{name}/{seed}" for seed in seeds] if name in ("soft_ce", "rlcd") else [name]
        selected = [models[k] for k in keys]
        raw = [table[m, s, "raw"] for table, m, s in selected]
        acc = [100 * float(r["accuracy"]) for r in raw]
        label = f"{mean(acc):.2f}" + (f" +/- {stdev(acc):.2f}" if len(acc) > 1 else "")
        after = mean(float(table[m, s, "calibrated"]["ece"]) for table, m, s in selected)
        scores = "    ".join(f"{mean(float(r[col]) for r in raw):.4f}" for col in METRICS[1:])
        print(f"{name:21}  {label:15}{scores} -> {after:.4f}")


if __name__ == "__main__":
    main()
