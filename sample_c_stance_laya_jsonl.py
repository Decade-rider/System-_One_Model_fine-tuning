'''
Author: Pan Chonglin 106478206+Decade-rider@users.noreply.github.com
Date: 2026-12-03 22:39:35
LastEditors: Pan Chonglin 106478206+Decade-rider@users.noreply.github.com
LastEditTime: 2026-12-03 22:39:36
FilePath: /大模型技术与原理/sample_c_stance_laya_jsonl.py
Description: 

Copyright (c) 2026 by 潘崇林, All Rights Reserved. 
'''
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data/c_stance_subtaskA_train.jsonl"
OUTPUT = ROOT / "data/c_stance_subtaskA_train_sample120.jsonl"

SEED = 42
PER_GROUP = 20
TARGET_TYPES = ("noun_phrases", "clauses")
LABELS = ("支持", "反对", "中立")


def main():
    with SOURCE.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    # 局部随机数生成器。输入文件、记录顺序和 Python 环境相同时，
    # 同一个种子会产生相同的候选顺序。
    rng = random.Random(SEED)
    rng.shuffle(rows)

    groups = [(kind, label) for kind in TARGET_TYPES for label in LABELS]
    counts = Counter()
    seen_texts = set()
    seen_questions = set()
    sample = []

    for row in rows:
        group = (row["meta"]["target_type"], row["expected"]["stance"])
        if group not in groups:
            raise ValueError(f"遇到未定义的类型或标签：{group}")
        if counts[group] >= PER_GROUP:
            continue

        text = row["state"]
        # 上一步生成的题干前缀固定，只有末尾的目标文本随记录变化。
        # 因此直接比较完整题干，就能判断目标是否完全相同。
        question = row["questions"]["stance"]["instructions"]
        if text in seen_texts or question in seen_questions:
            continue

        sample.append(row)
        seen_texts.add(text)
        seen_questions.add(question)
        counts[group] += 1

        if len(sample) == len(groups) * PER_GROUP:
            break

    for group in groups:
        if counts[group] != PER_GROUP:
            raise ValueError(f"{group} 只抽到 {counts[group]} 条，预期 {PER_GROUP} 条")

    # 各组凑满配额的时间不同。再次打乱，避免这种先后影响文件顺序。
    rng.shuffle(sample)

    if OUTPUT.exists():
        with OUTPUT.open(encoding="utf-8") as f:
            saved = [json.loads(line) for line in f]
        if saved != sample:
            raise ValueError(f"已有文件与本次抽样结果不同，请检查：{OUTPUT}")
        print("复现核对通过：已有文件与本次抽样逐条一致，顺序一致。")
    else:
        with OUTPUT.open("x", encoding="utf-8") as f:
            for row in sample:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"已生成：{OUTPUT}")

    print(f"随机种子：{SEED}")
    print(f"样本数：{len(sample)}")
    print(f"不同微博数：{len(seen_texts)}")
    print(f"不同目标数：{len(seen_questions)}")
    for kind, label in groups:
        print(f"  {kind:12s}  {label}  {counts[kind, label]}")
    print("前 5 条原始记录号：", [r["meta"]["source_record"] for r in sample[:5]])


if __name__ == "__main__":
    main()