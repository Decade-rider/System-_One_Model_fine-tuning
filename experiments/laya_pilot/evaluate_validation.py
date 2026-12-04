"""在固定的 300 个官方验证配对上比较权重和温度的三种组合。"""

import json

import pandas as pd
from laya.common import QTYPES, temp_bucket
from laya.train import evaluate_records

from common import LABELS, ROOT, SAMPLE, TUNED, base_checkpoint, inspect_logits


def validation_examples():
    path = ROOT / "C-STANCE/c_stance_dataset/subtaskA/raw_val_all_onecol.csv"
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str,
                     keep_default_na=False, skip_blank_lines=False)
    df = df.apply(lambda col: col.str.strip())
    df.index = df.index + 1  # 官方 val 文件内的记录号，从 1 开始
    assert len(df) == 7284
    assert set(df["Stance 1"]) == set(LABELS)

    with SAMPLE.open(encoding="utf-8") as f:
        practice = [json.loads(line) for line in f]
    practice_texts = {row["state"] for row in practice}
    practice_questions = {
        row["questions"]["stance"]["instructions"] for row in practice
    }
    assert not set(df["Text"]) & practice_texts, "官方 val 与练习集有相同微博"

    selected = df.sample(n=300, replace=False, random_state=42).sort_index()
    examples = []
    for record_no, row in selected.iterrows():
        question = {
            "type": "choice",
            "instructions": f"根据微博正文，作者对下列目标持什么立场？\n目标：{row['Target 1']}",
            "criteria": list(LABELS),
        }
        examples.append({
            "state": row["Text"],
            "questions": {"stance": question},
            "expected": {"stance": row["Stance 1"]},
            "meta": {"source_record": record_no, "target_type": row["Type"]},
        })

    selected_questions = {r["questions"]["stance"]["instructions"] for r in examples}
    print("验证配对数：", len(examples))
    print("不同微博数：", selected["Text"].nunique())
    print("与 120 条练习样本重叠的微博数：0")
    print("与练习样本重叠的不同目标数：", len(selected_questions & practice_questions))
    print("官方 val 记录号前 5 个：", selected.index[:5].tolist())
    print(pd.crosstab(selected["Type"], selected["Stance 1"]))
    return examples


def validation_metrics(outputs, gold_ids, use_saved_temperature):
    records = []
    predictions = []
    temperatures = set()

    for (z, p_raw, p_cal, saved_t), gold in zip(outputs, gold_ids, strict=True):
        temperature = float(saved_t) if use_saved_temperature else 1.0
        temperatures.add(temperature)
        target = [float(i == gold) for i in range(len(LABELS))]
        records.append((QTYPES["choice"], z.numpy(), target, len(LABELS)))

        probabilities = p_cal if use_saved_temperature else p_raw
        predictions.append(int(probabilities.argmax()))

    # 全部为同一种三选一题，每个条件应只有一个有效温度。
    assert len(temperatures) == 1
    temperature = temperatures.pop()
    scores = evaluate_records(
        records,
        temperature_by_options={temp_bucket(QTYPES["choice"], len(LABELS)): temperature},
    )

    f1_by_label = []
    for label_id in range(len(LABELS)):
        tp = sum(p == label_id and g == label_id for p, g in zip(predictions, gold_ids))
        predicted_count = predictions.count(label_id)
        gold_count = gold_ids.count(label_id)
        denominator = predicted_count + gold_count
        f1_by_label.append(2 * tp / denominator if denominator else 0.0)

    metrics = {
        "Accuracy": scores["accuracy"],
        "Macro-F1": sum(f1_by_label) / len(LABELS),
        "ECE": scores["ece"],
        "Brier": scores["brier"],
        "NLL": scores["loss"],
    }
    return metrics, predictions


def run_validation(base):
    examples = validation_examples()
    gold_ids = [LABELS.index(row["expected"]["stance"]) for row in examples]

    print("\n正在评价原始检查点……", flush=True)
    original = inspect_logits(base, examples)
    print("正在评价微调检查点……", flush=True)
    tuned = inspect_logits(TUNED, examples)

    assert all(t == 1.0 for _, _, _, t in original)
    a, _ = validation_metrics(original, gold_ids, use_saved_temperature=False)
    b, pred_b = validation_metrics(tuned, gold_ids, use_saved_temperature=False)
    c, pred_c = validation_metrics(tuned, gold_ids, use_saved_temperature=True)

    assert pred_b == pred_c, "正温度缩放不应改变这批样本的预测类别"
    table = pd.DataFrame([a, b, c], index=["A 原始", "B 仅微调", "C 微调＋温度"])
    print("\n独立验证集评价")
    print(table.to_string(float_format=lambda x: f"{x:.4f}"))
    print("\n差值（后一条件减前一条件）")
    changes = pd.DataFrame(
        [table.iloc[1] - table.iloc[0], table.iloc[2] - table.iloc[1]],
        index=["B−A 权重", "C−B 温度"],
    )
    print(changes.to_string(float_format=lambda x: f"{x:+.4f}"))


if __name__ == "__main__":
    run_validation(base_checkpoint())
