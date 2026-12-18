#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export HF_HUB_CACHE="$PWD/.cache/hub" HF_HOME="$PWD/.cache/hf" HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_CACHE_DIR="$PWD/.cache/pip"
export UV_CACHE_DIR="$PWD/.cache/uv" TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py=.autodl-env/bin/python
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
        accelerate==1.16.0 "pydantic>=2.9,<3" pandas==3.1.2 pyarrow==26.0.1 pyyaml==6.0.2 \
        safetensors==0.8.0 tokenizers==0.23.3 huggingface_hub==2.6.0
    "$py" -m pip freeze > .autodl-env/packages.txt
    "$py" experiments/qwen4/bundle.py prepare
    "$py" - <<'PY'
import importlib.util, json, hashlib
from pathlib import Path
for name in ['torch','transformers','accelerate','peft','pydantic','numpy','pandas','pyarrow','safetensors','yaml','tokenizers']:
    if importlib.util.find_spec(name) is None:
        raise ImportError(name)
if importlib.util.find_spec("fla") is not None:
    raise RuntimeError("Choose the same PyTorch image without FLA")
Path(".autodl-env/ready").write_text(hashlib.sha256(Path("files.json").read_bytes()).hexdigest())
print("READY: Qwen3.5-4B + Base, data and environment checked (no GPU required)")
PY
    ;;
run)
    [[ -x $py && -f .autodl-env/ready ]] || { echo 'Run prepare in no-GPU mode first'; exit 2; }
    "$py" - <<'PY'
import hashlib,json
from pathlib import Path
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if Path(".autodl-env/ready").read_text()!=sha("files.json"):
    raise ValueError("Bundle changed, repeat prepare")
for name,expected in json.loads(Path("files.json").read_text()).items():
    if sha(name)!=expected: raise ValueError(name)
PY
    nvidia-smi --query-gpu=name,memory.free --format=csv
    level=0
    if [[ -f runtime-level.txt ]]; then read -r level < runtime-level.txt; fi
    while true; do
        if "$py" -u -m experiments.qwen4.run cloud --level "$level"; then break; else status=$?; fi
        if [[ $status -ne 75 || $level -ge 3 ]]; then exit "$status"; fi
        level=$((level+1))
        echo "$level" > runtime-level.txt
        echo "Restarting with smaller microbatches from latest checkpoint; effective batch 256"
    done
    "$py" experiments/qwen4/bundle.py export
    echo 'COMPLETED: qwen4-results.zip'
    ;;
export) "$py" experiments/qwen4/bundle.py export ;;
*) echo 'Usage: bash experiments/qwen4/autodl.sh prepare|run|export'; exit 2 ;;
esac
