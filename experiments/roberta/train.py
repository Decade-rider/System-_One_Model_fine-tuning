"""WSL 下的 RoBERTa 全参数微调。先导与正式入口相互独立，只读取 train。"""
import argparse
import json
import os
import random
import math
from pathlib import Path
from tempfile import TemporaryDirectory, NamedTemporaryFile
from time import perf_counter

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_CACHE", str(Path(os.getenv("HF_HOME", Path.home()/".cache/huggingface")) / "hub"))

import torch
import transformers
import yaml
from transformers import AutoTokenizer

from experiments.laya_full.common import load_rows, sha256, save_json
from .prepare import CONFIG, ROOT, classifier, snapshot, text_pair

OUTPUT = ROOT / "results/roberta"


def encode(rows, tokenizer, labels, limit):
    examples = []
    for start in range(0, len(rows), 256):
        group = rows[start:start + 256]
        encoded = tokenizer([text_pair(row) for row in group], truncation=False)
        for i, row in enumerate(group):
            ids = encoded["input_ids"][i]
            types = encoded["token_type_ids"][i]
            if len(ids) > limit or sum(types) < 2:
                raise ValueError(f"句对长度或分段异常 {row['meta']['source_record']}")
            examples.append((ids, types, labels.index(row["expected"]["stance"])))
    return examples


def epoch_batches(examples, size, seed, epoch):
    # 先打乱，再在局部窗口按长度分组，最后打乱批次。末尾不足一批的样本也训练。
    rng = random.Random(seed * 1000 + epoch)
    order = list(range(len(examples)))
    rng.shuffle(order)
    batches = []
    for i in range(0, len(order), size * 32):
        block = sorted(order[i:i + size * 32], key=lambda j: len(examples[j][0]))
        batches.extend(block[j:j + size] for j in range(0, len(block), size))
    rng.shuffle(batches)
    return batches


def batch(examples, indices):
    ids, types, gold = zip(*(examples[i] for i in indices))
    width = (max(map(len, ids)) + 7) // 8 * 8
    # 当前固定快照的 pad_token_id 为 0。attention_mask 仅由实际长度决定。
    def tensor(values):
        return torch.tensor([v + [0] * (width - len(v)) for v in values], dtype=torch.long)
    packed = torch.stack([tensor(ids), tensor(types), tensor([[1] * len(v) for v in ids])]).cuda(non_blocking=True)
    return dict(input_ids=packed[0], token_type_ids=packed[1], attention_mask=packed[2],
                labels=torch.tensor(gold).cuda(non_blocking=True))


def update(model, optimizer, inputs, cfg):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    count, width = inputs["input_ids"].shape
    # 只拆分长批次的前后向。按样本数加权，整批裁剪一次梯度并更新一次。
    pieces = math.ceil(count / (cfg["max_tokens"] // width))
    micro = math.ceil(count / pieces)
    loss = torch.zeros((), device="cuda")
    for start in range(0, count, micro):
        part = {k: v[start:start+micro] for k, v in inputs.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            value = model(**part).loss * (len(part["labels"]) / count)
        value.backward()
        loss += value.detach()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"], error_if_nonfinite=True)
    if not torch.isfinite(loss):
        raise FloatingPointError("交叉熵非有限值")
    optimizer.step()
    return loss.item(), norm.item()


def save_state(path, model, optimizer, identity, history):
    state = dict(identity=identity, history=history, model=model.state_dict(),
                 optimizer=optimizer.state_dict(), cpu_rng=torch.get_rng_state(),
                 gpu_rng=torch.cuda.get_rng_state())
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        torch.save(state, tmp)
    os.replace(tmp.name, path)


def restore(path, model, optimizer, identity):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["identity"] != identity:
        raise ValueError("恢复配置与保存记录不匹配")
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["gpu_rng"])
    return state["history"]


def pilot(model, optimizer, examples, cfg, identity):
    n = cfg["batch_size"]
    longest = sorted(range(len(examples)), key=lambda i: -len(examples[i][0]))[:n]
    stress = batch(examples, longest)
    params = [model.bert.encoder.layer[0].attention.self.query.weight, model.classifier.weight]
    before = [p.detach().clone() for p in params]
    first_loss, grad = update(model, optimizer, stress, cfg)
    changes = [(p.detach() - old).abs().max().item() for p, old in zip(params, before)]
    if not grad > 0 or not all(v > 0 for v in changes):
        raise RuntimeError("编码器或分类头未更新")
    print("最长批次", tuple(stress["input_ids"].shape), "梯度范数", grad, "参数变化", changes)
    tiny = batch(examples, list(range(6)))
    @torch.no_grad()
    def probe():
        model.eval()
        out = model(**tiny)
        return out.logits.clone(), out.loss.item()
    _, initial = probe()
    for _ in range(12):
        update(model, optimizer, tiny, cfg)
    target, final = probe()
    if not final < initial:
        raise RuntimeError(f"六条训练样本的交叉熵未下降 {initial} -> {final}")
    print(f"六条训练样本交叉熵 {initial:.5f} -> {final:.5f}")
    with TemporaryDirectory(dir=OUTPUT) as work:
        path = Path(work) / "check.pt"
        t = perf_counter()
        save_state(path, model, optimizer, identity, [])
        save_s = perf_counter() - t
        loss1, _ = update(model, optimizer, tiny, cfg)
        after, _ = probe()
        restore(path, model, optimizer, identity)
        torch.testing.assert_close(probe()[0], target, rtol=0, atol=0)
        loss2, _ = update(model, optimizer, tiny, cfg)
        torch.testing.assert_close(probe()[0], after, rtol=1e-5, atol=1e-6)
        print(f"恢复验证通过，重放损失 {loss1:.6f} / {loss2:.6f}，保存 {save_s:.2f}s")
    batches = epoch_batches(examples, n, 0, 0)
    torch.cuda.synchronize()
    t = perf_counter()
    count = 0
    steps = min(len(batches), math.ceil(2048/n))
    for indices in batches[:steps]:
        update(model, optimizer, batch(examples, indices), cfg)
        count += len(indices)
    torch.cuda.synchronize()
    seconds = perf_counter() - t
    report = dict(identity=identity, stress_shape=list(stress["input_ids"].shape), first_loss=first_loss,
                  grad_norm=grad, max_abs_changes=changes, tiny_ce=[initial, final], replay_ce=[loss1, loss2],
                  pilot_pairs=count, seconds=seconds, pairs_s=count/seconds, save_s=save_s,
                  peak_GiB=torch.cuda.max_memory_allocated()/2**30,
                  est_train_s=seconds/steps*len(batches)*cfg["epochs"])
    print(json.dumps(report, ensure_ascii=False, indent=2))
    with NamedTemporaryFile("w", dir=OUTPUT, prefix="pilot_", suffix=".json", delete=False) as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        print(f.name)


def formal(model, optimizer, examples, cfg, identity):
    import fcntl

    seed = identity["seed"]
    out = OUTPUT / f"seed_{seed}"
    out.mkdir(exist_ok=True)
    state = out / "resume.pt"
    done = out / "run.json"
    with (out / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if done.exists():
            run = json.loads(done.read_text(encoding="utf-8"))
            if run["identity"] != identity or sha256(out / "model.safetensors") != run["weights_sha256"]:
                raise RuntimeError("已有结果与当前配置或权重指纹不符，停止")
            print(f"seed {seed} 已完成，校验通过")
            return
        history = restore(state, model, optimizer, identity) if state.exists() else []
        for epoch in range(len(history), cfg["epochs"]):
            batches = epoch_batches(examples, cfg["batch_size"], seed, epoch)
            if sorted(i for b in batches for i in b) != list(range(len(examples))):
                raise RuntimeError("训练样本顺序有重复或缺失")
            torch.cuda.synchronize()
            start = perf_counter()
            n, total = 0, 0.
            for step, indices in enumerate(batches, 1):
                loss, _ = update(model, optimizer, batch(examples, indices), cfg)
                total += loss * len(indices)
                n += len(indices)
                if step == 1 or step % 25 == 0 or step == len(batches):
                    elapsed = perf_counter() - start
                    left = (cfg["epochs"]-epoch)*len(batches)-step
                    print(f"seed {seed} | {epoch+1}/{cfg['epochs']} 轮 | {step}/{len(batches)} 步 | "
                          f"CE {total/n:.5f} | {n/elapsed:.1f} 对/s | 本种子剩余约 {left*elapsed/step/60:.1f} min")
            torch.cuda.synchronize()
            history.append(dict(epoch=epoch+1, pairs=n, updates=len(batches), mean_ce=total/n,
                                seconds=perf_counter()-start, peak_GiB=torch.cuda.max_memory_allocated()/2**30))
            save_state(state, model, optimizer, identity, history)
            print(f"已保存第 {epoch+1} 轮恢复点")
        # 只有末轮作为正式模型。发布前在 CPU 重新加载，核对同两条训练输入的输出。
        model.cpu().eval()
        model.save_pretrained(out)
        loaded = transformers.AutoModelForSequenceClassification.from_pretrained(out, local_files_only=True).eval()
        inputs = {k: v.cpu() for k,v in batch(examples, [0, 1]).items() if k != "labels"}
        with torch.inference_mode():
            torch.testing.assert_close(model(**inputs).logits, loaded(**inputs).logits, atol=1e-6, rtol=1e-5)
        result = dict(identity=identity, epochs=history, training_seconds=sum(e["seconds"] for e in history),
                      weights_sha256=sha256(out / "model.safetensors"), reload_check=True)
        save_json(done, result)
        print(f"训练和重载检查完成 {done}")


def run_seed(seed, pilot_only=False, prepared=None):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("需要支持 BF16 的 CUDA 设备")
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    spec = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg = spec["training"]
    if seed not in cfg["seeds"]:
        raise ValueError(f"种子须为 {cfg['seeds']} 之一")
    data = yaml.safe_load((ROOT / spec["data_config"]).read_text(encoding="utf-8"))
    if prepared is None:
        path = snapshot(spec["model"])
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        if tokenizer.pad_token_id != 0:
            raise ValueError("非预期 padding ID")
    else:
        path, examples = prepared
    model, _ = classifier(path, data["labels"])
    model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], fused=True)
    if prepared is None:
        examples = encode(load_rows(data, "train"), tokenizer, data["labels"], model.config.max_position_embeddings)
    identity = dict(seed=seed, settings=cfg, model=spec["model"], labels=data["labels"], splits=data["splits"],
                    code={p.name: sha256(p) for p in [Path(__file__), Path(__file__).with_name("prepare.py")]},
                    gpu=torch.cuda.get_device_name(), precision="bf16 autocast", torch=str(torch.__version__),
                    transformers=transformers.__version__, trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    print(f"{identity['gpu']}，训练 {len(examples)} 对，载入用时 {perf_counter()-started:.1f}s")
    OUTPUT.mkdir(exist_ok=True, parents=True)
    if pilot_only:
        pilot(model, optimizer, examples, cfg, identity)
    else:
        formal(model, optimizer, examples, cfg, identity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--seed", type=int, help="按指定种子正式训练，自动恢复至最近的完整轮次")
    args = parser.parse_args()
    run_seed(0 if args.pilot else args.seed, args.pilot)
