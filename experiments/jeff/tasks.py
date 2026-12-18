"""实验 C。训练只重排三种立场。测试按相同正文组成观点题，保留到源记录的双向映射。"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import permutations
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[2]
CFG = json.loads((ROOT / "configs/jeff.json").read_text(encoding="utf8"))
FOUR = json.loads((ROOT / CFG["base_4b_config"]).read_text(encoding="utf8"))
MODELS = {"0.8b": CFG["base_08"], "4b": FOUR["models"]["base"]}
LABELS = ("支持", "反对", "中立")
PERMS = tuple(permutations(range(3)))
PREFIX = "根据微博正文，作者对下列目标持什么立场？\n目标："
EXCLUDED = (7419, 7420, 7421)
OUT = ROOT / "results/jeff"


def target(row):
    text = row["questions"]["stance"]["instructions"]
    if not text.startswith(PREFIX) or not text[len(PREFIX):].strip():
        raise ValueError("立场问题模板改变")
    return text[len(PREFIX):]


def choice(state, question, options):
    # 输入不含期望答案、记录号或目标类型。
    return {"state": state, "questions": {"stance": {
        "type": "choice", "instructions": question, "criteria": list(options)}}}


def stance_epoch(rows, arm, epoch):
    if arm not in CFG["arms"]:
        raise ValueError(arm)
    rng = random.Random(CFG["shuffle_seed"] + epoch)
    inputs, gold = [], []
    for row in rows:
        order = rng.choice(PERMS) if arm == "shuffled" else PERMS[0]
        opts = [LABELS[j] for j in order]
        gold.append(opts.index(row["expected"]["stance"]))
        inputs.append(choice(row["state"], PREFIX + target(row), opts))
    return inputs, gold


@dataclass(frozen=True)
class Group:
    # positions 为三个原始配对的行下标，按界面 A/B/C 排列；gold 为三个问题各自的正确槽位。
    positions: tuple
    records: tuple
    gold: tuple
    strict: bool

    def questions(self, rows):
        opts = [target(rows[j]) for j in self.positions]
        state = rows[self.positions[0]]["state"]
        return [choice(state, q, opts) for q in CFG["questions"]]


def groups(rows, train, calibration, formal=True):
    seen = {target(r) for r in train}
    prior = seen | {target(r) for r in calibration}
    by_text = defaultdict(list)
    for j, r in enumerate(rows):
        if r["meta"]["target_type"] == "clauses":
            by_text[r["state"]].append(j)
    # 每条微博独立于标签指定一个排列，同一微博的三问共用。六种排列频数尽量平衡。
    orders = [PERMS[i % 6] for i in range(len(by_text))]
    random.Random(CFG["order_seed"]).shuffle(orders)
    result, excluded, unseen = [], [], 0
    for indices, order in zip(by_text.values(), orders, strict=True):
        ys = [rows[i]["expected"]["stance"] for i in indices]
        claims = {target(rows[i]) for i in indices}
        if len(ys) != 3 or set(ys) != set(LABELS) or len(claims) != 3:
            excluded.append(tuple(rows[i]["meta"]["source_record"] for i in indices))
            continue
        pos = tuple(indices[i] for i in order)
        record = tuple(rows[i]["meta"]["source_record"] for i in pos)
        gold = tuple(order.index(ys.index(y)) for y in LABELS)
        result.append(Group(pos, record, gold, claims.isdisjoint(prior)))
        unseen += claims.isdisjoint(seen)
    counts = Counter(g.gold for g in result)
    if formal and ((len(result), unseen, sum(g.strict for g in result)) != (1502, 1402, 1397)
                   or excluded != [EXCLUDED] or len(counts) != 6 or max(counts.values())-min(counts.values()) > 2):
        raise ValueError(f"反转题统计异常 {len(result)}, {excluded}, {unseen}, {counts}")
    return result


def render(row):
    q = row["questions"]["stance"]
    options = "\n".join(f"{letter}. {opt}" for letter, opt in zip("ABC", q["criteria"], strict=True))
    ins = q["instructions"]
    if ins.startswith(PREFIX):
        stem = f"根据微博正文，判断作者对指定目标的立场。\n微博正文：{row['state']}\n目标：{target(row)}"
    else:
        stem = f"微博正文：{row['state']}\n问题：{ins}"
    return f"{stem}\n{options}\n仅输出一个选项字母。\n答案："
