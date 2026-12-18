"""VS Code 一键入口。--check 只预检，--smoke 只在临时目录用训练样本，--all 才正式运行。"""
import argparse
import fcntl
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__ == "__main__":
    print("正在加载 Qwen 本地环境，WSL 冷启动可能需要约两分钟……", flush=True)

from .engine import ROOT, DATA, OUTPUT, SPEC, TRAIN, Prompt, apply_adapter, load, snapshot, torch, tuned, pack, vocab
from .train import train
from .evaluation import evaluate, calibrate, benchmark, summary
from common import load_rows, read_json, save_json, sha256
from safetensors.torch import load_file
import numpy as np
import peft
import transformers


def release():
    gc.collect()
    torch.cuda.empty_cache()


def verify_one_token(model,prompt,rows):
    # 检查右填充后的末位选择及全词表贪心首 token，用标准 generate 作独立对照。
    ids = prompt.encode(rows[:6])
    with torch.inference_mode():
        x, end = pack(ids)
        scores = vocab(model,x,end)
        # 同一批输入用原始语言模型头逐位置计算，再取各自最后一个有效位置。
        full = model(x,use_cache=False).logits
        expected = full[torch.arange(len(ids),device="cuda"),end].float()
        torch.testing.assert_close(scores,expected,rtol=0,atol=0)
        del full
        differences = 0
        for i,seq in enumerate(ids):
            x = torch.tensor([seq],device="cuda")
            single = vocab(model,*pack([seq]))
            ref = model.generate(x,attention_mask=torch.ones_like(x),max_new_tokens=1,
                                 use_cache=False,do_sample=False,pad_token_id=prompt.tok.pad_token_id,
                                 return_dict_in_generate=True,output_logits=True)
            torch.testing.assert_close(single,ref.logits[0].float(),rtol=0,atol=0)
            if ref.sequences[0,-1].item()!=single[0].argmax().item():
                raise ValueError("单条生成结果不一致")
            differences += int(single[0].argmax()!=scores[i].argmax())
    print(f"同批量标准前向与单条 generate 分别核对通过。跨批量首 token 不同 {differences}/{len(ids)}")


def pipeline(paths, prompts, output, indices, smoke=False):
    begin = perf_counter()
    folder = output/"sft"
    folder.mkdir(exist_ok=True)
    if smoke:
        TRAIN.update(epochs=1,batch=12,save_every=1)
    identity = dict(settings=SPEC, splits=DATA["splits"], labels=DATA["labels"],
                    gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                    transformers=transformers.__version__, peft=peft.__version__, precision="BF16",
                    code={p.name:sha256(p) for p in Path(__file__).parent.glob("*.py")},
                    smoke=smoke, indices=indices.tolist())
    manifest = output/"run.json"
    if manifest.exists():
        if read_json(manifest)!=json.loads(json.dumps(identity)):
            raise ValueError("配置、代码、环境或数据指纹变动，保留已有结果并停止")
    else:
        save_json(manifest,identity)
    train_rows = load_rows(DATA,"train")
    if smoke:
        # 流程验证用三组互斥的训练行，不参与真实校准或测试。
        val, test = train_rows[24:48], train_rows[48:72]
        train_rows = train_rows[:24]
    if not (folder/"training.json").exists():
        print("[1/4] Base LoRA 微调，检查已有断点")
        torch.manual_seed(TRAIN["seed"])
        net = load(paths["base"],adapter=True)
        ids = prompts["base"].encode(train_rows)
        print(f"{len(ids):,} 个训练配对，最长 {max(map(len,ids))} tokens")
        train(net,ids,train_rows,folder)
        del net, ids
        release()
    else:
        print("[1/4] 已完成训练，复用末轮适配器")
    del train_rows
    training = read_json(folder/"training.json")
    if training["sha256"]!=sha256(folder/"adapter.safetensors"):
        raise ValueError("适配器哈希不符")
    keys = {"base":training["sha256"],"chat":SPEC["models"]["chat"]["weights"]}
    modes = {"chat":("generate","logits"),"base":("sft",)}
    folders = {"chat":output/"chat","base":folder}
    folders["chat"].mkdir(exist_ok=True)
    def model(kind):
        net = load(paths[kind],adapter=kind=="base")
        if kind=="base":
            apply_adapter(tuned(net),load_file(folder/"adapter.safetensors"))
        return net.eval()

    if not smoke:
        val = load_rows(DATA,"calibration")
    print("[2/4] 固定两个模型，分别拟合温度")
    temps = {}
    for kind in modes:
        p = folders[kind]
        print(f"校准 {kind}")
        net = None if (p/"calibration.npz").exists() else model(kind)
        temps[kind] = calibrate(net,prompts[kind],val,p,keys[kind])
        del net
        release()
    if not smoke:
        test = load_rows(DATA,"test")
    print("[3/4] 正式评价，生成与候选评分共用指令模型的一次前向" if not smoke else "[3/4] 临时流程校验")
    records = []
    for kind in modes:
        p = folders[kind]
        print(f"测试 {kind}")
        net = None if (p/"test.npz").exists() else model(kind)
        records.extend(evaluate(net,prompts[kind],test,p,keys[kind],temps[kind]))
        del net
        release()
    print("[4/4] 逐组独立测速，包含原文分词及返回 CPU")
    bench = output/"speed"
    bench.mkdir(exist_ok=True)
    warm = val[:16]+sorted(val,key=lambda r:len(r["state"]),reverse=True)[:4]
    timings = {}
    for kind,methods in modes.items():
        net = None
        for mode in methods:
            if net is None and not (bench/f"{mode}.json").exists():
                net = model(kind)
            timings[mode] = benchmark(net,prompts[kind],test,warm,indices,folders[kind],bench,keys[kind],mode)
        del net
        release()
    summary(records,timings,output)
    print(f"本次运行耗时 {(perf_counter()-begin)/60:.1f} 分钟，输出 {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for arg in ("check","smoke","all"):
        mode.add_argument("--"+arg,action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("需要支持 BF16 的 CUDA 设备")
    print(torch.cuda.get_device_name(),"| 正在检查两份本地模型与固定测速样本")
    paths = {k:snapshot(k) for k in ("chat","base")}
    prompts = {k:Prompt(k,path) for k,path in paths.items()}
    indices = np.sort(np.random.default_rng(42).choice(DATA["splits"]["test"]["count"],256,replace=False))
    index_path = ROOT/"results/inference_efficiency/sample256/test_indices.txt"
    if index_path.exists() and not np.array_equal(indices,np.loadtxt(index_path,dtype=int)):
        raise ValueError("测速样本与已有报告不一致")
    if args.check:
        for split in DATA["splits"]:
            print(split,len(load_rows(DATA,split)),"对，指纹通过")
        print("预检成功，未训练或评测")
        return
    if args.smoke:
        with TemporaryDirectory(dir=ROOT/"results") as work:
            model = load(paths["chat"])
            verify_one_token(model,prompts["chat"],load_rows(DATA,"train"))
            del model
            release()
            pipeline(paths,prompts,Path(work),np.arange(8),True)
            pipeline(paths,prompts,Path(work),np.arange(8),True)
            print("临时流程及重复运行验证通过")
        return
    OUTPUT.mkdir(exist_ok=True,parents=True)
    with (OUTPUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pipeline(paths,prompts,OUTPUT,indices)


if __name__=="__main__":
    main()
