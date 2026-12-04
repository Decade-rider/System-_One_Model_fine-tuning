"""比较相同样本在权重更新与后验温度缩放前后的候选项概率。"""

import torch

from common import LABELS, TUNED, base_checkpoint, inspect_logits, select_examples


def main():
    base = base_checkpoint()
    examples = select_examples()
    before = inspect_logits(base, examples)
    after = inspect_logits(TUNED, examples)

    for row, old, new in zip(examples, before, after, strict=True):
        z0, a, old_cal, t0 = old
        z1, b, c, t1 = new
        assert t0 == 1.0 and torch.equal(a, old_cal)

        print(f"\n记录 {row['meta']['source_record']}，人工标签：{row['expected']['stance']}")
        print(f"T：{t0:.7f} -> {t1:.7f}")
        print("标签   原始logit  微调logit     A        B        C      B-A      C-B")
        for i, label in enumerate(LABELS):
            print(
                f"{label}  {z0[i]:9.4f} {z1[i]:9.4f}"
                f"  {a[i]:7.4f}  {b[i]:7.4f}  {c[i]:7.4f}"
                f"  {b[i]-a[i]:+7.4f}  {c[i]-b[i]:+7.4f}"
            )


if __name__ == "__main__":
    main()
