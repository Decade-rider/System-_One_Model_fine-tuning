"""Kev C-STANCE training, calibration and evaluation. Run inside WSL."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HUB_CACHE", str(Path(os.getenv("HF_HOME", Path.home()/".cache/huggingface")) / "hub"))
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path[:0] = [str(ROOT / "kev"), str(ROOT / "laya"), str(ROOT / "experiments/laya_full")]

import numpy as np
import pandas as pd
import torch
import yaml
from kev.api import SystemOneRequest, to_record
from kev.checkpoint import Checkpoint, LoadOptions
from kev.model import admit
from laya.calibrate import fit_one_temperature, MIN_TYPE_N
from common import load_rows, gold_ids, sha256
from evaluate import metrics

REVISIONS = {"0.8b": "bf75a6a8848ea6960ff2ed108d9ed44c2941174f",
             "4b": "6cfce5c2fa4b4bd64026336ab649c5ca78857d52"}


class FrozenLookup(torch.nn.Module):
    """Keep the 4B frozen vocabulary table in RAM; transfer only requested vectors."""
    def __init__(self, embedding):
        super().__init__()
        self.embedding = embedding

    def forward(self, ids):
        return self.embedding(ids.cpu()).to(ids.device)


def load_model(size):
    snapshot = Path(os.environ["HF_HUB_CACHE"]) / f"models--jaredpalmer--kev-{size}" / "snapshots" / REVISIONS[size]
    checkpoint = Checkpoint(str(snapshot))
    tok, model = checkpoint.load("cpu", LoadOptions(dtype=torch.bfloat16, merge=False, attn="sdpa"))
    for name, param in model.lm.named_parameters():
        adapter = ".lora_A." in name or ".lora_B." in name
        param.requires_grad_(adapter)
        if adapter:
            param.data = param.data.float()
    model.head.float().requires_grad_(True)
    model.head.temperature = 1.0
    cpu_embedding = size == "4b" and os.environ.get("KEV_FULL_GPU") != "1"
    if cpu_embedding:
        embedding = model.lm.get_input_embeddings()
        assert all(not p.requires_grad for p in embedding.parameters())
        model.lm.set_input_embeddings(torch.nn.Identity())
    model.to("cuda")
    if cpu_embedding:
        model.lm.set_input_embeddings(FrozenLookup(embedding))
    model.device = "cuda"
    model.lm.config.use_cache = False
    model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return tok, model


def encode(tok, model, rows):
    encoded = []
    for row in rows:
        question = dict(row["questions"]["stance"])
        question["criteria"] = dict.fromkeys(question["criteria"])
        req = SystemOneRequest(state=row["state"], questions={"stance": question})
        record, _ = to_record(req)
        encoded.append(admit(model, tok, record))
    return encoded


def atomic_save(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


def run(args, directory):
    cfg = yaml.safe_load((ROOT / "configs/laya_full.yaml").read_text())
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("需要支持 BF16 的 CUDA 设备")
    torch.manual_seed(args.seed)
    tok, model = load_model(args.model)
    stage_gib = getattr(args, "stage_gib", 0)
    effective_batch = getattr(args, "effective_batch", 64)
    if stage_gib:
        from bf16_staging import stage_frozen_mlp
        print("Frozen BF16 bytes staged:", stage_frozen_mlp(model, stage_gib), flush=True)
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert any(".lora_A." in n for n in trainable) and any(n.startswith("head.") for n in trainable)
    options = cfg["training"]
    smoke = args.smoke
    epochs = 1 if smoke else options["epochs"]
    accum = 2 if smoke else effective_batch
    identity = dict(model=args.model, revision=REVISIONS[args.model], seed=args.seed, smoke=smoke,
                    splits=cfg["splits"], lr=0.00002, head_lr=options["head_lr"], accum=accum,
                    epochs=epochs, script_sha256=sha256(Path(__file__)), device=torch.cuda.get_device_name(),
                    trainable=sum(p.numel() for p in trainable.values()))
    if args.micro_batch is not None or args.benchmark:
        from importlib.metadata import PackageNotFoundError, version
        try:
            fla = version("flash-linear-attention")
        except PackageNotFoundError:
            fla = None
        identity.update(micro_batch=args.micro_batch or 1, fla=fla, benchmark=args.benchmark)
    if stage_gib:
        identity.update(stage_gib=stage_gib, staging_sha256=sha256(Path(__file__).with_name("bf16_staging.py")))
    manifest = directory / "run.json"
    if os.environ.get("KEV_FULL_GPU") == "1":
        identity.update(full_gpu=True, torch_version=str(torch.__version__))
    elif manifest.exists():
        previous = json.loads(manifest.read_text()).get("script_sha256")
        if previous in {"e6ddd283918b37659764de678f5b2f6d186c8a24460c952a7517e3d51ca497b3", "a41f4595e9da111e38d3f2034ba3c4c8ff08879befa08db74941c4624c8c9458"}:
            identity["script_sha256"] = previous
    # Only the evaluation grouping changed from this revision. Its training checkpoints remain compatible.
    prior_training_hash = "e43ce1ba797f24bdc24d500fb84d67553bb5eae14272dcab840a081d31f1830b"
    if manifest.exists() and json.loads(manifest.read_text()).get("script_sha256") == prior_training_hash:
        identity["script_sha256"] = prior_training_hash
    if manifest.exists() and not stage_gib and effective_batch == 64:
        saved_hash = json.loads(manifest.read_text()).get("script_sha256")
        if saved_hash in {"13eccd62bbcff6a5acd3ec03c42f6d212554df70d2b3e2f703745b9e01e329a2",
                          "adb1b687d474f4566c36b7c0bb2a3412b24a1e74b47f90df21600ff3b42a6e29"}:
            identity["script_sha256"] = saved_hash  # unchanged data and update path for existing runs

    if manifest.exists() and args.micro_batch is None and not args.benchmark:
        saved = json.loads(manifest.read_text())
        legacy_hash = "35f00b88cf2cee867054fc2c1d6674332f4e5a6d90cf0dd269490bf50f683981"
        if saved.get("script_sha256") == legacy_hash:
            identity["script_sha256"] = legacy_hash  # Legacy runs retain their original single-row path.
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError(f"已有不同配置：{directory}")
    manifest.write_text(json.dumps(identity, ensure_ascii=False, indent=2))
    train = load_rows(cfg, "train")
    if args.benchmark:
        if args.longest:
            lengths = []
            for offset in range(0,len(train),256):
                texts = [r["state"] for r in train[offset:offset+256]]
                lengths.extend(map(len,tok(texts,add_special_tokens=False)["input_ids"]))
            indices = sorted(range(len(train)),key=lengths.__getitem__,reverse=True)[:64]
            longest_text = max(range(len(train)),key=lambda i:len(train[i]["state"]))
            if longest_text not in indices:
                indices[-1] = longest_text
            print(f"Longest test: max state {max(lengths)} tokens; longest text included",flush=True)
            indices = indices * 3
        else:
            indices = np.random.default_rng(42).choice(len(train),192,replace=False)
        train = [train[i] for i in indices]
        epochs = 1
    if smoke:
        train = [min(train, key=lambda r: len(r["state"])), max(train, key=lambda r: len(r["state"]))]
    print(f"{args.model}: {len(train)} training pairs, {identity['trainable']:,} trainable parameters", flush=True)
    params = [(n, p) for n, p in trainable.items()]
    optimizer = torch.optim.AdamW([
        {"params": [p for n,p in params if n.startswith("head.")], "lr": identity["head_lr"]},
        {"params": [p for n,p in params if not n.startswith("head.")], "lr": identity["lr"]}],
        weight_decay=options["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, math.ceil(len(train)/accum)*epochs,
                                                           eta_min=options["min_lr"])
    checkpoint = directory / "checkpoint.pt"
    def restore():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if set(state["parameters"]) != set(trainable):
            raise ValueError("检查点参数名不匹配")
        with torch.no_grad():
            for n,p in params:
                p.copy_(state["parameters"][n])
        return state

    # The 3090 starts at the requested physical batch. Only an actual CUDA OOM
    # changes the number of examples processed per forward/backward.
    adaptive = effective_batch == 256 and args.micro_batch == 256 and not smoke
    physical = args.micro_batch or 1
    def shrink():
        nonlocal physical
        physical //= 2
        torch.cuda.empty_cache()
        print(f"CUDA OOM: retry at micro-batch {physical}, effective batch 256", flush=True)
        (directory/"physical_batch.txt").write_text(str(physical))

    if adaptive and (directory/"physical_batch.txt").exists():
        physical = int((directory/"physical_batch.txt").read_text())

    def backward_window(indices):
        total = 0.
        for pos in range(0, len(indices), physical):
            part = indices[pos:pos+physical]
            outputs = model.forward_batch([enc[index] for index in part])
            logits = torch.stack([row[0].float() for row in outputs])
            loss = torch.nn.functional.cross_entropy(logits,y[part],reduction="sum") / len(indices)
            loss.backward()
            total += loss.detach().item()
        return total

    def assess(tag, split, rows):
        batch_size = args.micro_batch or 1
        suffix = "" if batch_size == 1 else f"_batch{batch_size}"
        path = directory / f"{tag}_{split}{suffix}.npz"
        gold = gold_ids(cfg, rows)
        ids = np.array([r["meta"]["source_record"] for r in rows])
        if path.exists():
            with np.load(path) as cached:
                assert np.array_equal(ids,cached["ids"]) and np.array_equal(gold,cached["gold"])
                return cached["scores"], gold
        model.eval()
        with torch.inference_mode():
            chunks = []
            offset = 0
            while offset < len(rows):
                step = physical if adaptive else batch_size
                try:
                    encoded = encode(tok, model, rows[offset:offset + step])
                    logits = model.forward_batch(encoded)
                    chunks.append(torch.stack([q[0] for q in logits]).float().cpu().numpy())
                    offset += step
                    continue
                except torch.cuda.OutOfMemoryError:
                    if not adaptive or physical == 1:
                        raise
                shrink()
            scores = np.concatenate(chunks, axis=0)
        assert scores.shape == (len(rows),3) and np.isfinite(scores).all()
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, ids=ids, gold=gold, scores=scores)
        os.replace(tmp,path)
        return scores,gold

    def evaluate(tag):
        cal_rows = train if smoke else load_rows(cfg,"calibration")
        scores,gold = assess(tag,"calibration",cal_rows)
        t = float(fit_one_temperature(list(zip(scores,np.eye(3)[gold],strict=True)),min_n=MIN_TYPE_N))
        test_rows = train if smoke else load_rows(cfg,"test")
        scores,gold = assess(tag,"test",test_rows)
        return [dict(model=args.model, checkpoint=tag, condition=condition, temperature=temp,
                     pairs=len(gold), **metrics(scores,gold,temp,cfg["evaluation"]["ece_bins"]))
                for condition,temp in [("raw",1.),("calibrated",t)]]

    # Preserve the published adapter and head before any optimizer update.
    # Both models' test metrics are displayed together only after training.
    original = {n:p.detach().cpu().clone() for n,p in params}
    start = 0
    if checkpoint.exists():
        state = restore()
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start = state["epoch"]
        del state
    if start < epochs:
        enc = encode(tok,model,train)
        y = torch.tensor(gold_ids(cfg,train),device="cuda")
    for epoch in range(start,epochs):
        model.train()
        torch.manual_seed(args.seed+epoch)
        order = torch.randperm(len(train)).tolist()
        if args.longest:
            order = list(range(len(train)))
        began = time.monotonic()
        last_loss = 0.
        micro = args.micro_batch or 1
        for offset in range(0,len(order),micro):
            indices = order[offset:offset+micro]
            window = min(accum,len(order)-(offset//accum)*accum)
            i = offset + len(indices) - 1
            if args.benchmark and offset == 64:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                measured = time.monotonic()
            if adaptive:
                while True:
                    try:
                        last_loss = backward_window(indices)
                        break
                    except torch.cuda.OutOfMemoryError:
                        if physical == 1:
                            raise
                    # Discard every partial gradient and replay this same window.
                    optimizer.zero_grad(set_to_none=True)
                    shrink()
            else:
                if micro == 1:
                    index = indices[0]
                    logits = model(enc[index])[0].float().unsqueeze(0)
                else:
                    outputs = model.forward_batch([enc[index] for index in indices])
                    logits = torch.stack([row[0].float() for row in outputs])
                loss = torch.nn.functional.cross_entropy(logits,y[indices],reduction="sum")
                (loss/window).backward()
                last_loss += loss.detach().item()/window
            if (i+1)%accum == 0 or i+1 == len(order):
                norm = torch.nn.utils.clip_grad_norm_(trainable.values(),1.,error_if_nonfinite=True)
                if smoke and not float(norm)>0:
                    raise RuntimeError("smoke 梯度为零")
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                if i < accum or (i+1)%(accum*10)==0 or i+1==len(order):
                    print(f"epoch {epoch+1}: {i+1}/{len(order)}, CE={last_loss:.4f}",flush=True)
                last_loss = 0.
        if args.benchmark:
            torch.cuda.synchronize()
            elapsed = time.monotonic()-measured
            measurement = dict(seconds=elapsed, pairs=128, pairs_per_second=128/elapsed,
                               peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                               peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                               loss=loss.item()/len(indices))
            (directory/"benchmark.json").write_text(json.dumps(measurement,indent=2))
            print(measurement,flush=True)
            return
        atomic_save(checkpoint,dict(epoch=epoch+1,parameters={n:p.detach().cpu() for n,p in params},
                                    optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict()))
        print(f"epoch {epoch+1}: {time.monotonic()-began:.1f}s, peak allocated "
              f"{torch.cuda.max_memory_allocated()/2**30:.2f} GiB",flush=True)
    restore()
    tuned = evaluate("finetuned")
    with torch.no_grad():
        for n,p in params:
            p.copy_(original[n])
    frame = pd.DataFrame(evaluate("base")+tuned)
    frame.to_csv(directory/"metrics.csv",index=False,encoding="utf-8-sig")
    print(frame.to_string(index=False),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",choices=REVISIONS,required=True)
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--smoke",action="store_true",help="仅使用训练集中最短和最长的两条做流水线验证")
    parser.add_argument("--micro-batch",type=int,choices=[1,2,4,8,16,32,64,128,256])
    parser.add_argument("--benchmark",action="store_true")
    parser.add_argument("--longest",action="store_true",help="压力测试：按 token 长度选择训练样本")
    parser.add_argument("--effective-batch", type=int, choices=[64,128,256], default=64)
    parser.add_argument("--stage-gib", type=int, choices=[0,2], default=0)
    args = parser.parse_args()
    if args.effective_batch % (args.micro_batch or 1):
        parser.error("micro-batch must divide effective-batch")
    if args.benchmark and args.effective_batch != 64:
        parser.error("use benchmark_4b.py for the 128-pair timing protocol")

    if args.longest and not args.benchmark:
        parser.error("--longest requires --benchmark")
    if args.smoke and args.benchmark:
        parser.error("choose smoke or benchmark")

    result_root = Path(os.environ.get("KEV_RESULTS", ROOT/"results"/"kev_full"))
    directory = result_root/args.model/("smoke" if args.smoke else "formal")/f"seed_{args.seed}"
    if args.micro_batch is not None or args.benchmark:
        from importlib.util import find_spec
        kernel = "fla" if find_spec("fla") else "torch"
        directory = directory.parent / f"{'longest' if args.longest else 'benchmark_4_8_16' if args.benchmark else 'batch'}_{args.micro_batch or 1}_{kernel}" / directory.name
    if args.stage_gib or args.effective_batch != 64:
        directory = directory.parent / f"effective_{args.effective_batch}_stage_{args.stage_gib}GiB" / directory.name
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args,directory)


