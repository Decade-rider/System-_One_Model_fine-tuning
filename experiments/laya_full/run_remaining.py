"""在 WSL 中依次训练实验 B 尚缺的组合。--list 仅核对检查点并列出待运行项。"""

import argparse
import fcntl
import os
import subprocess
import sys
from time import monotonic

from common import ROOT, checkpoint_info, load_protocol, run_dir


def remaining(cfg):
    pending = []
    for seed in cfg["seeds"]:
        for method in cfg["losses"]:
            directory = run_dir(cfg, method, seed)
            if directory.exists():
                # 复用校准和测试的核查：方法、种子、协议及实际权重 SHA-256 必须匹配。
                checkpoint_info(cfg, method, seed)
                print(f"已完成  seed={seed}  {method}", flush=True)
            else:
                pending.append((seed, method))
    for seed, method in pending:
        print(f"待运行  seed={seed}  {method}")
    print(f"共 {len(pending)} 次待运行。", flush=True)
    return pending


def run(cfg):
    output = ROOT / cfg["output"]
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".remaining.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("已有 F5 训练队列正在运行。") from None
        for seed, method in remaining(cfg):
            # 每个方法单开一个进程，使峰值显存和训练日志的统计口径与单次运行一致。
            print(f"开始  seed={seed}  {method}", flush=True)
            started = monotonic()
            subprocess.run(
                [sys.executable, "-u", "experiments/laya_full/train.py",
                 "--method", method, "--seed", str(seed)],
                cwd=ROOT, env={**os.environ, "HF_HUB_OFFLINE": "1"}, check=True,
            )
            print(f"完成  seed={seed}  {method}，总耗时 {monotonic() - started:.1f} 秒", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="只读校验已有结果并显示剩余队列")
    args = parser.parse_args()
    config = load_protocol()
    if args.list:
        remaining(config)
    else:
        run(config)
