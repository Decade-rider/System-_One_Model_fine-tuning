"""正式评测按原行序缓存，统一测速独立执行。"""
from time import perf_counter

from .engine import DATA, SPEC, ROOT, classify, torch, vocab, pack
from common import gold_ids, new_file, read_json, save_json, sha256
from evaluate import metrics, write_summary
from laya.calibrate import MIN_TYPE_N, fit_one_temperature
from experiments.inference_efficiency.benchmark import time_predictions
import numpy as np
import pandas as pd

NAMES = {"generate": "Qwen3.5-0.8B 直接生成", "logits": "Qwen3.5-0.8B 候选 logits",
         "sft": "Qwen3.5-0.8B-Base LoRA SFT"}


def generation_metrics(tokens, gold):
    # 任何不是 A、B、C 的首 token 都算错，加入对应真类的 FN，宏平均仅覆盖三个真类。
    pred = np.where((tokens >= 32) & (tokens <= 34), tokens - 32, -1)
    f1 = []
    for k in range(3):
        denom = (pred == k).sum() + (gold == k).sum()
        f1.append(2*((pred == k) & (gold == k)).sum()/max(denom,1))
    return dict(accuracy=float((pred == gold).mean()), macro_f1=float(np.mean(f1)),
                invalid=int((pred < 0).sum()), invalid_rate=float((pred < 0).mean()))


@torch.inference_mode()
def predict(net, prompt, rows, path, key):
    gold = gold_ids(DATA, rows)
    ids = np.array([r["meta"]["source_record"] for r in rows])
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if z["key"].item()!=key or not np.array_equal(ids,z["ids"]) or not np.array_equal(gold,z["gold"]):
                raise ValueError(f"不一致的预测缓存 {path}")
            scores, tokens = z["scores"], z["tokens"]
    else:
        sequences = prompt.encode(rows)
        order = sorted(range(len(rows)),key=lambda i:-len(sequences[i]))
        scores = np.empty((len(rows),3),dtype=np.float32)
        tokens = np.empty(len(rows),dtype=np.int64)
        start, pos = perf_counter(), 0
        while pos < len(order):
            n = max(1, SPEC["inference_tokens"]//len(sequences[order[pos]]))
            index = order[pos:pos+n]
            logits = vocab(net,*pack([sequences[i] for i in index]))
            scores[index] = logits[:,32:35].cpu().numpy()
            tokens[index] = logits.argmax(-1).cpu().numpy()
            pos += len(index)
            del logits
            if pos==len(order) or pos%1024 < len(index):
                print(f"{path.name} {pos}/{len(rows)} | {pos/(perf_counter()-start):.1f} 对/s")
        if not np.isfinite(scores).all():
            raise FloatingPointError("预测出现非有限分数")
        with new_file(path) as tmp, tmp.open("wb") as f:
            np.savez(f,ids=ids,gold=gold,scores=scores,tokens=tokens,key=key,seconds=perf_counter()-start)
    if scores.shape!=(len(rows),3) or tokens.shape!=gold.shape or not np.isfinite(scores).all():
        raise ValueError(f"缓存分数异常 {path}")
    return scores,tokens,gold


def calibrate(net, prompt, rows, folder, key):
    path = folder/"calibration.npz"
    scores, _, gold = predict(net,prompt,rows,path,key)
    record = folder/"calibration.json"
    digest = sha256(path)
    if record.exists():
        info = read_json(record)
        if info["sha256"] != digest:
            raise ValueError("校准缓存已改变")
        temp = info["temperature"]
    else:
        targets = np.eye(3,dtype=np.float32)[gold]
        temp = float(fit_one_temperature(list(zip(scores,targets,strict=True)),min_n=MIN_TYPE_N))
        if not np.isfinite(temp) or temp <= 0:
            raise ValueError("温度拟合失败")
        save_json(record,dict(temperature=temp,sha256=digest,key=key,items=len(rows)))
    return temp


def evaluate(net,prompt,rows,folder,key,temp):
    scores,tokens,gold = predict(net,prompt,rows,folder/"test.npz",key)
    free = generation_metrics(tokens,gold)
    records = []
    if prompt.kind == "chat":
        records.append(dict(method="generate",condition="raw",test_pairs=len(rows),**free))
    else:
        # 作为 SFT 格式诊断另存。主表按 A/B/C 候选读出，以提供三类概率。
        if not (folder/"generation_check.json").exists():
            save_json(folder/"generation_check.json",free)
    method = "logits" if prompt.kind == "chat" else "sft"
    for condition,t in [("raw",1.),("calibrated",temp)]:
        records.append(dict(method=method,condition=condition,temperature=t,test_pairs=len(rows),
                            **metrics(scores,gold,t,DATA["evaluation"]["ece_bins"])))
    return records


def benchmark(net,prompt,rows,warm,indices,folder,out,key,mode):
    result = out/f"{mode}.json"
    provenance = dict(key=key,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                      test_sha256=DATA["splits"]["test"]["sha256"],test_predictions=sha256(folder/"test.npz"),
                      indices=indices.tolist(),mode=mode)
    if result.exists():
        record = read_json(result)
        if record["provenance"]!=provenance or record["timings"]!=sha256(out/f"{mode}_timings.csv"):
            raise ValueError("测速记录与模型、样本或计时文件不符")
        return record["stats"]
    scores,tokens,_ = predict(net,prompt,rows,folder/"test.npz",key)
    ref = np.where((tokens>=32)&(tokens<=34),tokens-32,-1) if mode=="generate" else scores.argmax(1)
    def forward(group):
        logits = vocab(net,*pack(prompt.encode(group)))
        return classify(logits,mode).cpu().numpy()
    stats = time_predictions(mode,forward,[rows[i] for i in indices],warm,ref[indices],out)
    stats = {str(k):v for k,v in stats.items()}
    save_json(result,dict(provenance=provenance,stats=stats,timings=sha256(out/f"{mode}_timings.csv")))
    return stats


def summary(records, timings, out):
    frame = pd.DataFrame(records)
    write_summary(out/"metrics.csv",frame)
    lines = []
    for item in records:
        if item["condition"]!="raw":
            continue
        mode = item["method"]
        a,b = timings[mode]["1"],timings[mode]["4"]
        lines.append(dict(method=mode,accuracy=item["accuracy"],macro_f1=item["macro_f1"],
                          p50_ms=a["p50_ms"],p95_ms=a["p95_ms"],pairs_s=b["pairs_s"],peak_gib=b["peak_gib"],
                          agreement_batch1=a["agreement"],agreement_batch4=b["agreement"]))
    speed = pd.DataFrame(lines)
    write_summary(out/"efficiency.csv",speed)
    print(frame.round(5).to_string(index=False))
    print(speed.round(5).to_string(index=False))
    def fmt(x):
        return "—" if x is None else f"{x:.4f}"
    text = ["# Qwen3.5-0.8B 立场识别结果","",
            "下表使用同一测试集。生成组将非法首 token 计入错误，概率指标仅用于 A/B/C 候选读出。","",
            "| 方法 | 条件 | Accuracy | Macro-F1 | 非法率 | NLL | Brier | ECE |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in records:
        text.append(f"| {NAMES[r['method']]} | {r['condition']} | {r['accuracy']:.2%} | {r['macro_f1']:.4f} | "
                    + " | ".join(fmt(r.get(k)) for k in ("invalid_rate","nll","brier","ece"))+" |")
    text += ["","## 本机推理效率","", "| 方法 | 单条 P50 (ms) | 单条 P95 (ms) | batch 4 吞吐 (对/s) | 峰值显存 (GiB) |",
             "|---|---:|---:|---:|---:|"]
    for r in lines:
        text.append(f"| {NAMES[r['method']]} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['pairs_s']:.2f} | {r['peak_gib']:.2f} |")
    path = out/"summary.md"
    if not path.exists():
        with new_file(path) as tmp:
            tmp.write_text("\n".join(text)+"\n",encoding="utf8")
