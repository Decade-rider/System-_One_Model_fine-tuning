"""Qwen3.5-4B 专用启动进程。复用冻结的 0.8B 流程，只调整模型路径和物理批量。"""
import argparse
import fcntl
import gc
import json
import os
import sys
from pathlib import Path
import zipfile
from time import perf_counter

from .bundle import CFG, ROOT, check_model, digest, modeldir
from experiments.qwen.engine import DATA, SPEC, TRAIN, Prompt, load, torch, apply_adapter, tuned
from experiments.qwen.train import train
from experiments.qwen.evaluation import calibrate, evaluate, benchmark
from common import read_json, save_json, load_rows
from evaluate import write_summary
from safetensors.torch import load_file
import numpy as np
import pandas as pd
import transformers
import peft

OUT = ROOT / "results/qwen_4b"
MODES = {"chat": ("generate","logits"), "base": ("sft",)}


def configure():
    # 共享模块在导入时已持有 TRAIN 字典，故仅在 4B 进程中原位设置覆盖项。
    TRAIN.update(buckets={int(w):b for w,b in CFG["training"]["buckets"].items()},
                 cuda_graphs=CFG["training"]["cuda_graphs"])
    SPEC.update(models=CFG["models"],inference_tokens=CFG["inference_tokens"])
    if (TRAIN["seed"],TRAIN["batch"],TRAIN["epochs"])!=(0,256,3):
        raise ValueError("共享训练协议有变动")
    indices=np.sort(np.random.default_rng(42).choice(DATA["splits"]["test"]["count"],256,replace=False))
    if not np.array_equal(indices,np.loadtxt(ROOT/"results/inference_efficiency/sample256/test_indices.txt",dtype=int)):
        raise ValueError("测速索引与历史记录不符")
    paths={k:modeldir(Path(os.environ["HF_HUB_CACHE"]),v) for k,v in CFG["models"].items()}
    return indices,paths


def protocol(indices):
    source = [*Path(__file__).parent.glob("*.py"),*(ROOT/"experiments/qwen").glob("*.py"),
              ROOT/"experiments/laya_full/common.py",ROOT/"experiments/laya_full/evaluate.py",
              ROOT/"experiments/roberta/prepare.py",ROOT/"experiments/inference_efficiency/benchmark.py"]
    return json.loads(json.dumps(dict(settings=SPEC,splits=DATA["splits"],labels=DATA["labels"],
        indices=indices.tolist(),code={f.relative_to(ROOT).as_posix():digest(f) for f in source})))


def release():
    gc.collect()
    torch.cuda.empty_cache()


def import_results():
    """只接收本次回传包的结果文件，拒绝覆盖已有不同结果。"""
    archive=ROOT/"qwen4-results.zip"
    if not archive.exists():
        if not (OUT/"run.json").exists():
            raise FileNotFoundError("请先把 qwen4-results.zip 下载到项目根目录")
        return
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError("下载文件不完整")
        for entry in z.infolist():
            dest=(ROOT/entry.filename).resolve()
            if not dest.is_relative_to(OUT.resolve()) or dest.suffix not in {".npz",".csv",".json",".txt",".log",".safetensors"}:
                raise ValueError(entry.filename)
            if dest.exists() and dest.read_bytes()!=z.read(entry):
                raise ValueError(f"本地已有不同结果 {dest}")
        for entry in z.infolist():
            dest=ROOT/entry.filename
            if not dest.exists():
                dest.parent.mkdir(exist_ok=True,parents=True)
                temp=dest.with_suffix(dest.suffix+".part")
                temp.write_bytes(z.read(entry))
                os.replace(temp,dest)


def fit(path,prompt):
    folder=OUT/"sft"
    if not (folder/"training.json").exists():
        rows=load_rows(DATA,"train")
        ids=prompt.encode(rows)
        if max(map(len,ids))>max(TRAIN["buckets"]):
            raise ValueError("训练序列超出长度桶，未截断")
        torch.manual_seed(TRAIN["seed"])
        model=load(path,adapter=True)
        print("SFT",len(ids),"pairs, max tokens",max(map(len,ids)),"trainable",sum(p.numel() for p in tuned(model).values()))
        train(model,ids,rows,folder)
        del model,ids,rows
        release()
    else:
        print("复用已完成的 SFT")
    return adapter_hash()


def adapter_hash():
    report=read_json(OUT/"sft/training.json")
    if (report["step"]!=393 or report["seen"]!=100248 or len(report["epochs"])!=3
            or report["sha256"]!=digest(OUT/"sft/adapter.safetensors")):
        raise ValueError("训练步数、样本数或末轮权重不一致")
    return report["sha256"]


def restore_model(kind,path,local=False):
    weights=load_file(OUT/"sft/adapter.safetensors") if kind=="base" else None
    if local:
        from .local import local_model
        return local_model(path,weights)
    net=load(path,adapter=weights is not None)
    if weights is not None:
        apply_adapter(tuned(net),weights)
    return net.eval()


def score(paths,prompts,folders,keys):
    val=load_rows(DATA,"calibration")
    temperatures={}
    for kind,folder in folders.items():
        print("校准",kind)
        model=None if (folder/"calibration.npz").exists() else restore_model(kind,paths[kind])
        temperatures[kind]=calibrate(model,prompts[kind],val,folder,keys[kind])
        del model
        release()
    test=load_rows(DATA,"test")
    records=[]
    for kind,folder in folders.items():
        print("正式测试",kind)
        model=None if (folder/"test.npz").exists() else restore_model(kind,paths[kind])
        records.extend(evaluate(model,prompts[kind],test,folder,keys[kind],temperatures[kind]))
        del model
        release()
    frame=pd.DataFrame(records)
    write_summary(OUT/"metrics.csv",frame)
    print(frame.round(5).to_string(index=False))


def speed(paths,prompts,folders,keys,indices,local):
    folder=OUT/("speed_5060" if local else "speed_3090")
    folder.mkdir(exist_ok=True)
    frame=pd.read_csv(OUT/"metrics.csv")
    test=load_rows(DATA,"test")
    val=load_rows(DATA,"calibration")
    warm=val[:16]+sorted(val,key=lambda r:len(r["state"]),reverse=True)[:4]
    rows=[]
    for kind,methods in MODES.items():
        net=None
        for mode in methods:
            if net is None and not (folder/f"{mode}.json").exists():
                net=restore_model(kind,paths[kind],local)
            stats=benchmark(net,prompts[kind],test,warm,indices,folders[kind],folder,keys[kind],mode)
            a,b=stats["1"],stats["4"]
            item,=frame[(frame.method==mode)&(frame.condition=="raw")].to_dict("records")
            rows.append(dict(method=mode,device=torch.cuda.get_device_name(),
                             placement="CPU embedding + streamed LM head and MLP" if local else "GPU",
                             accuracy=item["accuracy"],macro_f1=item["macro_f1"],p50_ms=a["p50_ms"],
                             p95_ms=a["p95_ms"],pairs_s=b["pairs_s"],peak_gib=b["peak_gib"],
                             agreement_batch1=a["agreement"],agreement_batch4=b["agreement"]))
        del net
        release()
    table=pd.DataFrame(rows)
    write_summary(folder/"efficiency.csv",table)
    print(table.round(5).to_string(index=False))


def launch(action,level=0):
    indices,paths=configure()
    local=action=="local"
    if local:
        import_results()
    if action=="check" or local:
        for kind,path in paths.items():
            check_model(path,CFG["models"][kind])
    prompts={kind:Prompt(kind,path) for kind,path in paths.items()}
    if action=="check":
        for split in DATA["splits"]:
            rows=load_rows(DATA,split)
            print(split,len(rows),{k:max(map(len,p.encode(rows))) for k,p in prompts.items()})
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("需要 BF16 CUDA 设备")
    device=torch.cuda.get_device_name()
    expected = "5060" if local else "3090"
    if expected not in device:
        raise RuntimeError(f"本入口预期 {expected}，实际为 {device}")
    manifest=OUT/"run.json"
    ident=protocol(indices)
    if manifest.exists():
        saved=read_json(manifest)
        if saved["protocol"]!=ident:
            raise ValueError("数据、代码、权重版本或训练协议已改变，停止复用")
        if not local and (saved["device"]!=device or saved["torch"]!=str(torch.__version__) or
                          saved["transformers"]!=transformers.__version__ or saved["peft"]!=peft.__version__):
            raise ValueError("恢复环境与原运行不一致")
    elif local:
        raise FileNotFoundError("请先解压云端 qwen4-results.zip 到项目根目录")
    else:
        save_json(manifest,dict(protocol=ident,device=device,torch=str(torch.__version__),
                                peft=peft.__version__,transformers=transformers.__version__,precision="BF16"))
    folders={"chat":OUT/"chat","base":OUT/"sft"}
    if local:
        adapter=adapter_hash()
    else:
        for folder in folders.values():
            folder.mkdir(exist_ok=True)
        # 图初始化失败后以新进程回退到普通 PyTorch，物理批量逐级缩小。
        if level:
            TRAIN["cuda_graphs"]=False
            TRAIN["buckets"]={k:max(1,v//(2**level)) for k,v in TRAIN["buckets"].items()}
            SPEC["inference_tokens"]=max(384,SPEC["inference_tokens"]//(2**level))
        print("BF16, effective batch 256, graphs",TRAIN["cuda_graphs"],"micro batches",TRAIN["buckets"])
        adapter=fit(paths["base"],prompts["base"])
    keys={"base":adapter,"chat":CFG["models"]["chat"]["files"]["model.safetensors-00001-of-00002.safetensors"]
          +":"+CFG["models"]["chat"]["files"]["model.safetensors-00002-of-00002.safetensors"]}
    if not local:
        score(paths,prompts,folders,keys)
    print("开始独立测速",device)
    speed(paths,prompts,folders,keys,indices,local)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["check","local","cloud"])
    parser.add_argument("--level",type=int,choices=range(4),default=0)
    args=parser.parse_args()
    if args.action=="check":
        launch(args.action)
    else:
        OUT.mkdir(exist_ok=True,parents=True)
        with (OUT/"run.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
            start=perf_counter()
            try:
                launch(args.action,args.level)
            except RuntimeError as exc:
                if args.action=="cloud" and (isinstance(exc,torch.cuda.OutOfMemoryError) or
                        (args.level==0 and "captur" in str(exc).lower() and "cuda" in str(exc).lower())):
                    print("CUDA 回退",repr(exc),flush=True)
                    sys.exit(75)
                raise
            print(f"Finished {args.action}: {(perf_counter()-start)/60:.1f} min")
