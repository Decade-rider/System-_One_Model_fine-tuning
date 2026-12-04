"""比较保存的参数张量，并用同一批问题核查重载后的推理输出。"""

import math
from collections import Counter

import laya
import torch
from safetensors import safe_open

from common import LABELS, TUNED, base_checkpoint, select_examples


def compare_weights(base, tuned):
    total = Counter()
    changed = Counter()
    first_changed = {}

    with (
        safe_open(base / "model.safetensors", framework="pt", device="cpu") as before,
        safe_open(tuned / "model.safetensors", framework="pt", device="cpu") as after,
    ):
        assert set(before.keys()) == set(after.keys()), "两份检查点的张量名称不同"

        for name in sorted(before.keys()):
            group = name.split(".", 1)[0]
            a = before.get_tensor(name)
            b = after.get_tensor(name)
            assert a.shape == b.shape, f"{name} 的形状发生变化"

            # Laya 保存时统一转为 FP16。用相同的保存精度比较数值。
            total[group] += 1
            if not torch.equal(a.to(b.dtype), b):
                changed[group] += 1
                first_changed.setdefault(group, name)

    print("参数组          变化张量数 / 总张量数")
    for group in sorted(total):
        print(f"{group:14s} {changed[group]:3d} / {total[group]:3d}")

    assert total["encoder"] == 134 and changed["encoder"] == 0, "骨干权重核对失败"
    assert changed["head"] + changed["scorer"] > 0, "未检测到已保存的决策头或评分层更新"

    for group in ("head", "scorer"):
        if group in first_changed:
            print(f"已更新张量示例：{first_changed[group]}")


def predict_examples(checkpoint, examples):
    agent = laya.Agent(str(checkpoint), device="cuda", vegaml=False)
    answers = []
    with torch.inference_mode():
        for row in examples:
            # 每行自带观点目标，必须传这一行的 questions。
            response = agent.predict(row["state"], row["questions"])
            answer = response["answers"]["stance"]
            probs = answer["probabilities"]

            assert set(probs) == set(LABELS), probs
            assert answer["choice"] in LABELS, answer
            assert all(0 <= p <= 1 for p in probs.values()), probs
            # 本地 Agent 的输出概率保留四位小数。
            assert math.isclose(sum(probs.values()), 1.0, abs_tol=0.0002), probs
            answers.append((answer["choice"], probs))
    return answers


def main():
    base = base_checkpoint()
    print("===== 1. 权重核对 =====")
    compare_weights(base, TUNED)

    print("\n===== 2. 从磁盘加载并推理 =====")
    examples = select_examples()
    before = predict_examples(base, examples)
    after = predict_examples(TUNED, examples)

    for row, old, new in zip(examples, before, after, strict=True):
        print(f"\n原始记录号：{row['meta']['source_record']}")
        print("题目：", row["questions"]["stance"]["instructions"])
        print("人工标签：", row["expected"]["stance"])
        print("微调前：", old[0], old[1])
        print("微调后：", new[0], new[1])


if __name__ == "__main__":
    main()
