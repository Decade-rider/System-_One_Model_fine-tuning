"""Verify the four tables in the third progress report without model weights."""
import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def read(group, name, **filters):
    path = ROOT / "results" / f"experiment_{group}" / f"{name}.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [r for r in csv.DictReader(stream) if all(r[k] == v for k, v in filters.items())]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def check():
    report = (ROOT / "docs/third-pr/results.md").read_text(encoding="utf8")
    tables = []
    for block in report.split("\n\n"):
        if block.startswith("|"):
            tables.append([[x.strip() for x in line.strip("|").split("|")]
                           for line in block.splitlines()[2:]])
    require(list(map(len, tables)) == [12, 7, 4, 4], "report structure")

    def metrics(rows, n=1):
        require(len(rows) == n, "missing or duplicate runs")
        if n > 1:
            require({int(r["seed"]) for r in rows} == set(range(n)), "seeds")
        for r in rows:
            require(int(r.get("test_pairs", r.get("pairs", 7424))) == 7424, "sample size")
        acc, f1, ece = [mean(float(r[k]) for r in rows) for k in ("accuracy", "macro_f1", "ece")]
        return [f"{acc:.2%}", f"{f1:.3f}", f"{ece:.3f}"]

    def calibrated(group, name, **filters):
        return read(group, name, condition="calibrated", **filters)

    a = {}
    for method, label in [("base", "Laya"), ("soft_ce", "Laya Soft CE"), ("rlcd", "Laya RLCD")]:
        a[label] = metrics(calibrated("b", "laya_metrics", method=method), 1 if method == "base" else 10)
    a["RoBERTa"] = metrics(calibrated("a", "roberta_metrics"), 3)
    speed = {"roberta": "RoBERTa", "soft_ce": "Laya Soft CE", "rlcd": "Laya RLCD",
             "0.8b": "Kev-0.8B", "4b": "Kev-4B"}
    times = {speed[r["method"]]: r for r in read("a", "local_efficiency")}
    for size in ("0.8b", "4b"):
        q = "qwen_" + size.replace(".", "")
        model = "Qwen3.5-" + size.upper()
        for method, label in [("logits", model + " 指令版"), ("sft", model + " SFT")]:
            a[label] = metrics(calibrated("a", q + "_metrics", method=method))
        times[model + " SFT"], = read("a", q + "_efficiency", method="sft")
        for state, tag in [("base", "无"), ("finetuned", "有")]:
            a[speed[size] + tag] = metrics(calibrated("b", "kev_metrics", model=size, checkpoint=state))
    for label, task, *values in tables[0]:
        require(values == a[label + task if label.startswith("Kev") else label], label + task)
    for label, *values in tables[1]:
        require(values == [format(float(times[label][k]), ".2f") for k in ("p50_ms", "pairs_s")], label)

    for i in (2, 3):
        for size, order, *values in tables[i]:
            key = size.lower() + {"固定": "-fixed", "随机": "-shuffled"}[order]
            if i == 2:
                expected = metrics(calibrated("c", "stance", model=key))
            else:
                expected = []
                for mode in ("independent", "joint"):
                    row, = read("c", "dynamic", model=key, scope="all", mode=mode)
                    require((row["posts"], row["questions"]) == ("1502", "4506"), key)
                    expected.append(format(float(row["accuracy"]), ".2%"))
            require(values == expected, key)
    print("OK: 12 stance rows, 7 timing rows, 4 C1 rows and 4 C2 rows")


if __name__ == "__main__":
    check()
