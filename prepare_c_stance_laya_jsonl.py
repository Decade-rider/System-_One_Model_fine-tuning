"""按官方边界准备训练、校准和测试 JSONL，并核对配对与正文。"""

import csv
import hashlib
import json
import os
from collections import Counter
from itertools import combinations, zip_longest
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "C-STANCE/c_stance_dataset/subtaskA"
LABELS = ("支持", "反对", "中立")
TYPES = ("noun_phrases", "clauses")
SPLITS = (("train", "train", 33418), ("calibration", "val", 7284), ("test", "test", 7424))


def load_rows(source_split, expected_size):
    with (SOURCE / f"raw_{source_split}_all_onecol.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = {}
        for n, row in enumerate(csv.DictReader(f), start=1):
            text, target, stance, kind = (row[k].strip() for k in ("Text", "Target 1", "Stance 1", "Type"))
            assert text and target and stance in LABELS and kind in TYPES, (source_split, n)
            rows[n] = (text, target, stance, kind)
    assert len(rows) == expected_size, (source_split, len(rows))
    if source_split == "train":
        # 两组已裁决的标签冲突。保留原始记录号以便复算历史先导。
        for keep, drop, target_sha in (
            (24776, 24777, "54cf2e8d69e56c3eb40dfb39c473d4ea65b8f809e8aed4749a62c2e738da7e02"),
            (33233, 33234, "94e37af946959338babd869e073c77c71e0f2e4138869ab6d7da3336cfc7c9a7"),
        ):
            assert rows[keep][:2] == rows[drop][:2]
            assert hashlib.sha256(rows[keep][1].encode()).hexdigest() == target_sha
            assert (rows[keep][2], rows[drop][2]) == ("支持", "反对")
            del rows[drop]
        assert len({row[:2] for row in rows.values()}) == len(rows)
    return rows


def examples(rows):
    for n, (text, target, stance, kind) in rows.items():
        question = {"type": "choice", "instructions": f"根据微博正文，作者对下列目标持什么立场？\n目标：{target}",
                    "criteria": list(LABELS)}
        yield {"state": text, "questions": {"stance": question}, "expected": {"stance": stance},
               "meta": {"source_record": n, "target_type": kind}}


def verify(path, rows):
    with path.open(encoding="utf-8") as f:
        for i, (actual, expected) in enumerate(zip_longest(map(json.loads, f), examples(rows)), start=1):
            if actual != expected:
                raise ValueError(f"{path.name} 与源数据不一致，行号 {i}")


def prepare_file(path, rows):
    if path.exists():
        verify(path, rows)
        return
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            for example in examples(rows):
                f.write(json.dumps(example, ensure_ascii=False) + "\n")
        except BaseException:
            f.close()
            temp.unlink()
            raise
    try:
        verify(temp, rows)
        try:
            if os.name == "nt":
                temp.rename(path)  # Windows rename 对已存在的目标报错。
            else:
                os.link(temp, path)
        except FileExistsError:
            verify(path, rows)
    finally:
        temp.unlink(missing_ok=True)


def main():
    from laya.train import target_from_expected, to_internal

    splits = {name: load_rows(source, size) for name, source, size in SPLITS}
    first_question = next(examples(splits["train"]))["questions"]["stance"]
    question = to_internal("stance", first_question)
    for i, label in enumerate(LABELS):
        assert target_from_expected(question, label, label_smoothing=0.0) == [
            float(j == i) for j in range(len(LABELS))
        ]
    texts = {name: {row[0] for row in rows.values()} for name, rows in splits.items()}
    for a, b in combinations(splits, 2):
        overlap = len(texts[a] & texts[b])
        print(f"{a} × {b} 完全相同的不同正文：{overlap}")
        assert overlap == 0, (a, b, overlap)
    for name, rows in splits.items():
        path = ROOT / "data" / f"c_stance_subtaskA_{name}.jsonl"
        prepare_file(path, rows)
        labels = Counter(row[2] for row in rows.values())
        by_type = {t: dict(Counter(row[2] for row in rows.values() if row[3] == t)) for t in TYPES}
        if name == "train":
            assert labels == {"支持": 11477, "反对": 11092, "中立": 10847}
        print(json.dumps({"split": name, "pairs": len(rows), "unique_texts": len(texts[name]),
                          "labels": dict(labels), "by_type": by_type}, ensure_ascii=False))


if __name__ == "__main__":
    main()
