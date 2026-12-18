#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export HF_HUB_CACHE="$PWD/.cache/hub" HF_HOME="$PWD/.cache/hf" HF_HUB_OFFLINE=1
export UV_CACHE_DIR="$PWD/.cache/uv" PIP_CACHE_DIR="$PWD/.cache/pip"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 KEV_FULL_GPU=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py=.autodl-env/bin/python
exec 9>.queue.lock
flock -n 9 || { echo "Another job owns this directory"; exit 2; }
case "${1:-}" in
prepare)
    python -c 'import sys; assert sys.version_info[:2]==(3,12), "Choose Python 3.12"'
    if [[ ! -x $py ]]; then
        if command -v uv >/dev/null; then
            uv venv --python "$(command -v python)" --system-site-packages --seed .autodl-env
        else
            python -m venv --system-site-packages .autodl-env
        fi
    fi
    "$py" -c 'from importlib.metadata import version; v=version("torch"); assert v in ("2.8.0+cu128","2.8.0"),v;print("torch=="+v)' > .autodl-env/constraints.txt
    "$py" -m pip install -c .autodl-env/constraints.txt transformers==5.24.1 peft==0.21.3 \
        accelerate==1.16.0 pydantic==2.14.4 pandas==3.1.2 pyarrow==26.0.1 pyyaml==6.0.2 \
        safetensors==0.8.0 tokenizers==0.23.3 huggingface_hub==2.6.0 numpy==2.3.2
    "$py" -m pip freeze > .autodl-env/packages.txt
    "$py" -m experiments.jeff.bundle prepare
    "$py" - <<'PY'
from pathlib import Path
import hashlib, importlib.util
for name in ("torch","numpy","pandas","pyarrow","yaml","transformers","peft","tokenizers","safetensors","accelerate","pydantic"):
    if importlib.util.find_spec(name) is None:
        raise ImportError(name)
if importlib.util.find_spec("fla") is not None:
    raise RuntimeError("Use the plain PyTorch image without FLA")
Path(".autodl-env/ready").write_text(hashlib.sha256(Path("files.json").read_bytes()).hexdigest())
print("READY: Jeff 0.8B + 4B, references and data verified (no GPU required)")
PY
    ;;
run|export)
    [[ -x $py && -f .autodl-env/ready ]] || { echo "Run prepare first"; exit 2; }
    "$py" -c 'from pathlib import Path; import hashlib; assert Path(".autodl-env/ready").read_text()==hashlib.sha256(Path("files.json").read_bytes()).hexdigest(),"Repeat prepare"'
    "$py" -m experiments.jeff.bundle check
    if [[ $1 == run ]]; then
        nvidia-smi --query-gpu=name,memory.free --format=csv
        jobs=(0.8b-fixed 0.8b-shuffled 4b-fixed 4b-shuffled roberta 0.8b-sft 4b-sft 0.8b-kev 4b-kev soft_ce rlcd)
        for job in "${jobs[@]}"; do
            echo "$(date -Is) === $job ==="
            marker="results/jeff/$job/level.txt"
            level=0
            if [[ -f $marker ]]; then read -r level < "$marker"; fi
            while true; do
                if "$py" -m experiments.jeff.run "$job" --level "$level"; then break; else status=$?; fi
                if [[ $status -ne 75 || $level -ge 4 ]]; then exit "$status"; fi
                level=$((level+1))
                echo "$level" > "$marker"
                echo "Retry $job level $level from checkpoint, smaller microbatches, effective batch 256"
            done
        done
    fi
    "$py" -m experiments.jeff.run export
    ;;
*) echo 'Usage: bash experiments/jeff/autodl.sh prepare|run|export'; exit 2 ;;
esac
