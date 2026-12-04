"""核查检查点中的温度缓冲区、配置值和三分类实际使用的温度。"""

import json

import torch
from laya.common import QTYPES, clamp_temperature, temp_bucket
from safetensors import safe_open

from common import LABELS, TUNED, base_checkpoint


def inspect_temperature(checkpoint):
    with (checkpoint / "rl_agent_config.json").open(encoding="utf-8") as f:
        cfg = json.load(f)

    with safe_open(checkpoint / "model.safetensors", framework="pt", device="cpu") as f:
        buffer = f.get_tensor("temperature")

    print("检查点：", checkpoint.name)
    for key in ("encoder", "head_layers", "max_len", "head_max_len", "fine_tuned"):
        print(f"  {key} = {cfg.get(key, '（未记录）')}")

    training = cfg.get("training", {})
    settings = training.get("laya_train", {})
    if settings:
        print("  本次训练配置：", {
            key: settings.get(key)
            for key in ("loss", "freeze_encoder", "epochs", "label_smoothing")
        })

    print(f"  权重 temperature：{buffer.tolist()}，dtype={buffer.dtype}")
    print("  配置 temperature：", cfg.get("temperature", "（缺省，按全 1 处理）"))
    buckets = cfg.get("temperature_by_options", {})
    print("  配置 temperature_by_options：", buckets)

    # 与 Agent 的默认解码路径一致：先查题型和选项数，再回退到题型。
    choice = QTYPES["choice"]
    bucket = temp_bucket(choice, len(LABELS))
    if bucket in buckets:
        raw_t = buckets[bucket]
        source = f"temperature_by_options[{bucket!r}]"
    else:
        raw_t = cfg.get("temperature", [1.0, 1.0, 1.0])[choice]
        source = f"temperature[{choice}]"

    effective_t = clamp_temperature(raw_t)
    print(f"  本任务采用：{source}，有效 T = {effective_t:.8g}")

    choice_report = training.get("laya_train_calibration", {}).get("choice")
    if choice_report:
        print("  choice 校准记录：", {
            key: choice_report.get(key)
            for key in ("items", "temperature", "issues")
        })

    return buffer.float(), effective_t


def main():
    base = base_checkpoint()
    print("===== 微调前 =====")
    old_buffer, old_t = inspect_temperature(base)

    print("\n===== 微调后 =====")
    new_buffer, new_t = inspect_temperature(TUNED)

    print("\n===== 对照 =====")
    print("缓冲区数值相同：", torch.equal(old_buffer, new_buffer))
    print(f"三分类有效 T：{old_t:.8g} -> {new_t:.8g}")


if __name__ == "__main__":
    main()
