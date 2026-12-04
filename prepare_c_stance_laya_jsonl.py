import json
from pathlib import Path

import pandas as pd
from laya.train import to_internal, target_from_expected

project_root = Path(__file__).resolve().parent
source = project_root / "C-STANCE/c_stance_dataset/subtaskA/raw_train_all_onecol.csv"
output = project_root / "data/c_stance_subtaskA_train.jsonl"
options = ["支持", "反对", "中立"]

# 1. 沿用审计时的读取方式。记录号从 1 开始，不含表头。
df = pd.read_csv(source, encoding="utf-8-sig", dtype=str,
                 keep_default_na=False, skip_blank_lines=False)
df.index = df.index + 1
df = df.apply(lambda col: col.str.strip())

# 2. 核对已裁决的两组记录，然后仅排除两条“反对”。
# 同时检查目标内容，避免 CSV 顺序变化后按旧记录号误删。
decisions = [
    (24776, 24777, "我们在上面批评了州沈的可梦"),
    (33233, 33234, "炖了乌鸡汤，结果娃开始种族歧视哭哭唧唧，无奈最终给下了水饺"),
]
for keep, drop, target in decisions:
    pair = df.loc[[keep, drop]]
    assert pair["Text"].nunique() == 1, (keep, drop, "正文不同")
    assert pair["Target 1"].tolist() == [target, target], (keep, drop, "目标不符")
    assert pair["Stance 1"].tolist() == ["支持", "反对"], (keep, drop, "标签不符")

df = df.drop(index=[drop for keep, drop, target in decisions])
counts = df["Stance 1"].value_counts().to_dict()
assert counts == {"支持": 11477, "反对": 11092, "中立": 10847}, counts
assert not df.duplicated(["Text", "Target 1"]).any(), "仍有重复的微博–目标配对"

# 3. 每一行用自己的观点目标构造问题。人工答案单独写入 expected。
def make_question(target):
    return {
        "type": "choice",
        "instructions": f"根据微博正文，作者对下列目标持什么立场？\n目标：{target}",
        "criteria": options,
    }

# 用本地 Laya 验证题目写法与标签映射。这一步不加载模型。
question = to_internal("stance", make_question(df.iloc[0]["Target 1"]))
for i, label in enumerate(options):
    vector = target_from_expected(question, label, label_smoothing=0.0)
    assert vector == [float(j == i) for j in range(len(options))], (label, vector)
    print(f"{label} -> {vector}")

# 4. 写 JSONL。每行是一个完整 JSON 对象，中文保留为可读字符。
# x 表示新建文件；如果同名文件已存在，会停止，避免覆盖。
with output.open("x", encoding="utf-8") as f:
    for record_no, row in df.iterrows():
        example = {
            "state": row["Text"],
            "questions": {"stance": make_question(row["Target 1"])},
            "expected": {"stance": row["Stance 1"]},
            "meta": {
                "source_record": record_no,
                "target_type": row["Type"],
            },
        }
        f.write(json.dumps(example, ensure_ascii=False) + "\n")

# 5. 读回文件，核对行数，并查看一条你已经人工检查过的记录。
with output.open(encoding="utf-8") as f:
    for n, line in enumerate(f, start=1):
        example = json.loads(line)
        if example["meta"]["source_record"] == 24776:
            print("\n第 24776 条转换结果：")
            print(json.dumps(example, ensure_ascii=False, indent=2))

assert n == len(df) == 33416, (n, len(df))
print(f"\n输出文件：{output}")
print(f"写入并读回：{n:,} 行")
print("标签分布：", counts)