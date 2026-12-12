"""Single-GPU launcher for Kev. See the reproduction commands in README.md."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[2]
RUN = Path(__file__).with_name("run.py")
RESULTS = Path(os.environ.setdefault("KEV_RESULTS", str(ROOT / "results/kev_3090")))
os.environ["KEV_FULL_GPU"] = "1"
ADAPTERS = {"0.8b": "bf75a6a8848ea6960ff2ed108d9ed44c2941174f",
            "4b": "6cfce5c2fa4b4bd64026336ab649c5ca78857d52"}


def fetch(size):
    marker = Path(os.environ["HF_HUB_CACHE"]) / f".kev-ready-{ADAPTERS[size]}"
    if marker.exists():
        return
    files = ["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"]
    folder = snapshot_download(f"jaredpalmer/kev-{size}", revision=ADAPTERS[size],
                               allow_patterns=files + ["head.pt"], max_workers=1, headers={"Accept-Encoding": "identity"})
    provenance = json.loads((Path(folder) / "provenance.json").read_text())["config"]
    snapshot_download(provenance["base"], revision=provenance["base_revision"],
                      allow_patterns=files, max_workers=1, headers={"Accept-Encoding": "identity"})
    marker.touch()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "both", *ADAPTERS], default="both", nargs="?")
    args = parser.parse_args()
    sizes = [args.mode] if args.mode in ADAPTERS else list(ADAPTERS)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for size in sizes:
            fetch(size)
            if args.mode == "prepare":
                print(f"Ready: Kev-{size} in {os.environ['HF_HUB_CACHE']}", flush=True)
                continue
            metrics = RESULTS / size / "formal/batch_256_torch/effective_256_stage_0GiB/seed_0/metrics.csv"
            subprocess.run([sys.executable, "-u", str(RUN), "--model", size, "--seed", "0",
                            "--micro-batch", "256", "--effective-batch", "256"], check=True)
            with metrics.open(encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            if {(r["checkpoint"], r["condition"], int(r["pairs"])) for r in rows} != {
                (ck, cond, 7424) for ck in ("base", "finetuned") for cond in ("raw", "calibrated")
            } or len(rows) != 4:
                raise RuntimeError(f"Incomplete evaluation: {metrics}")
            print("Completed:", metrics, flush=True)


if __name__ == "__main__":
    main()
