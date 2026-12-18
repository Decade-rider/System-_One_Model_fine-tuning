"""实验 C 每个模型一个进程。用 autodl.sh 串行运行，避免前一组显存驻留。"""
import argparse
import gc
from importlib.metadata import version
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from .train import (torch, DATA, TRAIN, fit, configure, final_hash, sha256, read_json, save_json)
from .tasks import ROOT, CFG, MODELS, OUT
from .evaluation import evaluate, case_id, cases
from .verify import smoke


def check_gpu(cuda):
    if not cuda.is_available() or cuda.device_count() != 1:
        raise RuntimeError("实验 C 需要一张可见的 CUDA 显卡")
    props = cuda.get_device_properties(0)
    gib = props.total_memory / 2**30
    # AutoDL 的 vGPU 商品名和驱动上报的型号可能不同，按可见总显存识别 32 GB 档。
    rtx = props.name.upper().replace("-", " ").endswith(("RTX 3090", "RTX 4090"))
    if not (rtx or 30 <= gib <= 33) or not cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError(f"需要支持原生 BF16 的 RTX 3090、RTX 4090 或 vGPU-32GB，检测到 {props.name} ({gib:.2f} GiB)")
    print(f"实验 C 单卡 {props.name} | {gib:.2f} GiB | BF16", flush=True)
    return props.name, props.total_memory


def run(key, level):
    from .bundle import verify_files
    verify_files()
    device, memory = check_gpu(torch.cuda)
    OUT.mkdir(exist_ok=True,parents=True)
    protocol=dict(code=sha256(ROOT/"files.json"),settings=CFG,splits=DATA["splits"],models=MODELS,
                  shared=TRAIN,device=device,memory_bytes=memory,torch=str(torch.__version__),
                  peft=version("peft"),transformers=version("transformers"),precision="BF16 / FP32")
    manifest=OUT/"run.json"
    if manifest.exists():
        if read_json(manifest)!=json.loads(json.dumps(protocol)):
            raise RuntimeError("运行配置、输入或软件版本变化，保留原结果并停止")
    else:
        save_json(manifest,protocol)
    name,size=next((n,s) for n,s in cases() if case_id(n,s)==key)
    folder=OUT/key
    folder.mkdir(exist_ok=True)
    if name in CFG["arms"]:
        configure(size,level)
        marker=OUT/f"{size}-checked.json"
        if not marker.exists():
            with TemporaryDirectory() as tmp:
                start=perf_counter()
                settings=TRAIN.copy()
                smoke(size,level,Path(tmp))
                TRAIN.update(settings)
                save_json(marker,dict(size=size,seconds=perf_counter()-start,level=level))
                gc.collect()
                torch.cuda.empty_cache()
        fit(size,name,folder,level)
        final_hash(folder)
        gc.collect()
        torch.cuda.empty_cache()
    evaluate(name,size,folder,level)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("case",choices=[case_id(*x) for x in cases()]+["export","receive"])
    p.add_argument("--level",type=int,choices=range(5),default=0)
    args=p.parse_args()
    if args.case in ("export","receive"):
        from .report import export,receive
        export() if args.case=="export" else receive()
    else:
        start=perf_counter()
        try:
            run(args.case,args.level)
        except RuntimeError as exc:
            if isinstance(exc,torch.cuda.OutOfMemoryError) or (
                    args.level==0 and "captur" in str(exc).lower() and "cuda" in str(exc).lower()):
                print("CUDA 回退",repr(exc))
                sys.exit(75)
            raise
        print(f"Completed {args.case} in {(perf_counter()-start)/60:.1f} min")
