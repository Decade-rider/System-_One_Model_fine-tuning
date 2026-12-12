"""Local inference benchmark. Run with .venv-kev/bin/python in WSL."""
import argparse
import csv
import gc
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments/kev_full"), str(ROOT / "experiments/laya_full")]
import run as kev
import common
import numpy as np
import pyarrow.parquet as pq
import torch

MODELS = {
    "base": "Laya 原始", "soft_ce": "Laya Soft CE", "rlcd": "Laya RLCD",
    "0.8b_base": "Kev-0.8B 原始", "0.8b": "Kev-0.8B 微调",
    "4b_base": "Kev-4B 原始", "4b": "Kev-4B 微调",
}


def load(name, cfg, placement):
    if name in ("base", "soft_ce", "rlcd"):
        seed = None if name == "base" else 0
        path, _ = common.checkpoint_info(cfg, name, seed)
        model, tok, mc = common.upstream.load_checkpoint(str(path))
        model.to("cuda").eval()
        parallel = common.uses_parallel_layout(mc)
        opt = cfg["training"]

        def predict(rows):
            encoded = []
            for row in rows:
                q = common.upstream.to_internal("stance", row["questions"]["stance"])
                ids = common.upstream.encode_state(tok, row["state"], opt["max_len"])
                seq, markers, *layout = common.upstream.build_sequence(
                    tok, None, q, opt["max_len"], opt["head_max_len"], state_ids=ids, return_layout=parallel)
                item = dict(ids=seq, markers=markers, qtype=common.upstream.QTYPES[q["t"]], target=[0.] * 3)
                if layout:
                    item["layout"] = layout[0]
                encoded.append(item)
            batch = common.upstream.collate_items([encoded], tok.pad_token_id)
            return common.upstream._forward(model, batch, torch.device("cuda"), amp=False,
                                            detach_encoder=False)[:, :3]
        ref = pq.read_table(common.run_dir(cfg, name, seed) / "test_predictions.parquet")
        scores = np.column_stack([ref[f"logit_{label}"].to_numpy() for label in cfg["labels"]])
        ref_ids = ref["source_record"].to_numpy()
        metrics = ROOT / "results/laya_full/metrics.csv"
    else:
        size = name.removesuffix("_base")
        tag = "base" if name.endswith("_base") else "finetuned"
        path = Path(os.environ.get("KEV_RESULTS", ROOT / "results/kev_3090")) / size / "formal/batch_256_torch/effective_256_stage_0GiB/seed_0"
        os.environ["KEV_FULL_GPU"] = "1" if placement == "GPU" else "0"
        tok, model = kev.load_model(size)
        if placement == "CPU embedding + 2 GiB MLP":
            from bf16_staging import stage_frozen_mlp
            stage_frozen_mlp(model, 2)
        if tag == "finetuned":
            saved = torch.load(path / "checkpoint.pt", map_location="cpu", weights_only=True)
            params = {n: p for n, p in model.named_parameters() if p.requires_grad}
            assert saved["epoch"] == 3 and params.keys() == saved["parameters"].keys()
            with torch.no_grad():
                for n, p in params.items():
                    p.copy_(saved["parameters"][n])
        model.eval()
        def predict(rows):
            outputs = model.forward_batch(kev.encode(tok, model, rows))
            return torch.stack([q[0] for q in outputs])
        with np.load(path / f"{tag}_test_batch256.npz") as z:
            scores, ref_ids = z["scores"], z["ids"]
        metrics = path / "metrics.csv"
    with metrics.open(encoding="utf-8-sig") as f:
        def matches(r):
            if r["condition"] != "raw":
                return False
            if "method" in r:
                return r["method"] == name and r["seed"] == ("" if seed is None else str(seed))
            return r["checkpoint"] == tag
        row, = [r for r in csv.DictReader(f) if matches(r)]
    return predict, scores, ref_ids, row


def measure(name, placement, cfg, rows, warm, indices, output):
    predict, ref, ids, formal = load(name, cfg, placement)
    assert ids.tolist() == [r["meta"]["source_record"] for r in rows]
    inputs = [rows[i] for i in indices]
    # Only inference receives these two fields. JSON loading and label/reference checks are outside timing.
    def forward(group):
        return predict(group).float().argmax(dim=1).cpu().numpy()

    with torch.inference_mode():
        for b in (1, 4):
            for j in range(0, len(warm), b):
                forward(warm[j:j+b])
        torch.cuda.synchronize()
        stats = {}
        samples = []
        for b in (1, 4):
            torch.cuda.reset_peak_memory_stats()
            durations = []
            agreement = []
            for repeat in range(3):
                labels = []
                for offset in range(0, len(inputs), b):
                    group = inputs[offset:offset+b]
                    torch.cuda.synchronize()
                    start = time.perf_counter_ns()
                    pred = forward(group)
                    torch.cuda.synchronize()
                    ms = (time.perf_counter_ns()-start)/1e6
                    durations.append(ms)
                    samples.append([b,repeat,offset,len(group),ms])
                    labels.extend(pred.tolist())
                agreement.append(float(np.mean(labels == ref[indices].argmax(axis=1))))
                print(f"{name} batch={b} pass {repeat + 1}/3 completed", flush=True)
            assert min(agreement) > .95, f"Reference label agreement {agreement}"
            stats[b] = dict(p50_ms=float(np.percentile(durations,50)),p95_ms=float(np.percentile(durations,95)),
                            pairs_s=3000*len(inputs)/sum(durations),peak_gib=torch.cuda.max_memory_allocated()/2**30,
                            agreement=min(agreement))
        with (output / f"{name}_timings.csv").open("w",newline="") as f:
            writer=csv.writer(f)
            writer.writerow(["batch","repeat","offset","pairs","ms"])
            writer.writerows(samples)
        return dict(name=name, placement=placement, accuracy=float(formal["accuracy"]), macro_f1=float(formal["macro_f1"]),
                    stats=stats,device=torch.cuda.get_device_name(),torch=str(torch.__version__),test_sha256=cfg["splits"]["test"]["sha256"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full",action="store_true")
    parser.add_argument("--resume",action="store_true",help="Reuse completed model timings from this run directory")
    args=parser.parse_args()
    cfg=common.load_protocol()
    rows=common.load_rows(cfg,"test")
    val=common.load_rows(cfg,"calibration")
    warm=val[:16]+sorted(val,key=lambda r:len(r["state"]),reverse=True)[:4]
    indices=np.arange(len(rows)) if args.full else np.sort(np.random.default_rng(42).choice(len(rows),256,replace=False))
    output=ROOT/"results/inference_efficiency"/("full" if args.full else "sample256")
    output.mkdir(parents=True,exist_ok=True)
    np.savetxt(output/"test_indices.txt",indices,fmt="%d")
    lines=["# 本地分类效率与正式测试准确率","",
           f"RTX 5060 Laptop GPU，微调模型取 seed 0。准确率与 Macro-F1 来自 7,424 对正式测试；测速使用其中固定的 {len(indices):,} 对，按原行序运行 3 遍。样本索引从 0 开始，抽样种子 42。模型使用原评测精度（Laya FP32、Kev 骨干 BF16）。延迟覆盖内存中的正文与题目编码、前向、取最大值及标签编号返回 CPU。另用校准集预热；模型加载、磁盘读写、温度拟合及参考预测核对均在计时之外。","",
           "| 模型 | 权重放置 | 正式 Accuracy | 正式 Macro-F1 | 单条 P50 (ms) | 单条 P95 (ms) | batch 4 吞吐 (对/s) | batch 4 峰值已分配显存 (GiB) |","|---|---|---:|---:|---:|---:|---:|---:|"]
    for name,label in MODELS.items():
        placement = "GPU"
        if name.removesuffix("_base") == "4b" and torch.cuda.get_device_properties(0).total_memory <= 8 * 2**30:
            placement = "CPU embedding + 2 GiB MLP"
        result_path = output / f"{name}.json"
        if args.resume and result_path.exists():
            result = json.loads(result_path.read_text())
            if (result["device"] != torch.cuda.get_device_name() or result["torch"] != str(torch.__version__)
                    or result["placement"] != placement or result["test_sha256"] != cfg["splits"]["test"]["sha256"]):
                raise ValueError(f"Existing result has different conditions: {result_path}")
            result["stats"] = {int(k):v for k,v in result["stats"].items()}
        else:
            gc.collect()
            torch.cuda.empty_cache()
            print(name,placement,flush=True)
            result=measure(name,placement,cfg,rows,warm,indices,output)
            result_path.write_text(json.dumps(result,indent=2))
        a,b=result["stats"][1],result["stats"][4]
        lines.append(f"| {label} | {placement} | {result['accuracy']:.2%} | {result['macro_f1']:.4f} | {a['p50_ms']:.2f} | {a['p95_ms']:.2f} | {b['pairs_s']:.2f} | {b['peak_gib']:.2f} |")
        print(lines[-1],flush=True)
    lines.extend(["", "GPU 表示模型参数放在 CUDA 设备上。4B 在 8 GiB 配置下将冻结词嵌入表保留在 CPU，并按需向 GPU 传输约 2 GiB 的冻结 MLP 权重；计时包含这些传输。显存列使用 PyTorch 的峰值已分配显存。Kev 采用 PyTorch 参考内核。", "",
                  "逐批计时见同目录的 *_timings.csv。各型号 JSON 中的 agreement 为本地预测与相同样本的原正式测试预测的标签一致率，取三遍中的最小值。"])
    (output/"正式准确率与推理效率.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
