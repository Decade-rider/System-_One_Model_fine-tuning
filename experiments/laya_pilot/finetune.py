"""在 C-STANCE 的 120 条练习样本上进行首次 Soft CE 微调。

Copyright (c) 2026 by 潘崇林, All Rights Reserved.
"""

import hashlib

import torch
from laya.train import TrainConfig, finetune

from common import SAMPLE, TUNED, base_checkpoint


def main():
    base = base_checkpoint()

    # 基线是刚才完成 dry-run 的原始检查点。记录其身份即可，无需复制权重。
    with (base / "model.safetensors").open("rb") as f:
        base_hash = hashlib.file_digest(f, "sha256").hexdigest()

    if not SAMPLE.is_file():
        raise FileNotFoundError(SAMPLE)
    if TUNED.exists():
        raise FileExistsError(f"训练输出目录已存在，请先核对上次运行结果：{TUNED}")

    print(f"起始检查点：{base}", flush=True)
    print(f"起始权重 SHA-256：{base_hash}", flush=True)
    print(f"训练数据：{SAMPLE}", flush=True)
    print(f"输出目录：{TUNED}", flush=True)

    config = TrainConfig(
        freeze_encoder=True,
        loss="soft-ce",
        label_smoothing=0.0,
        epochs=4,
        micro_batch=8,
        grad_accum=8,
        head_lr=1e-4,
        seed=0,
    )

    # 在实际训练进程内计量，短暂出现的显存峰值也能被记录。
    if not torch.cuda.is_available():
        raise RuntimeError("当前训练进程看不到 CUDA 设备。")

    torch.cuda.init()
    device = torch.device("cuda:0")
    print("训练设备：", torch.cuda.get_device_name(device), flush=True)
    torch.cuda.reset_peak_memory_stats(device)

    report = finetune(
        data=str(SAMPLE),
        model_dir=str(base),
        output_dir=str(TUNED),
        config=config,
        device=str(device),
    )

    torch.cuda.synchronize(device)
    gib = 1024 ** 3
    print("\n===== 本次运行结果 =====")
    print("训练条目数：", report["train_items"])
    print("校准条目数：", report["calibration_items"])
    print("各 epoch 损失：", report["epoch_loss"])
    print(f"PyTorch 峰值已分配显存：{torch.cuda.max_memory_allocated(device) / gib:.3f} GiB")
    print(f"PyTorch 峰值保留显存：{torch.cuda.max_memory_reserved(device) / gib:.3f} GiB")
    print("最终权重文件：", TUNED / "model.safetensors")
    print("最终权重文件存在：", (TUNED / "model.safetensors").is_file())


if __name__ == "__main__":
    main()
