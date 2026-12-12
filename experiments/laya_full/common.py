"""实验 B 三个入口共用的数据读取、检查点身份和原始分数计算。"""

import hashlib
import json
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import yaml
from huggingface_hub import snapshot_download
from laya import train as upstream
from laya.common import uses_parallel_layout


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/laya_full.yaml"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def protocol_id(cfg):
    # seeds 是运行清单。单次训练的 seed 另存在 run.json 并由 checkpoint_info 核对。
    settings = {key: value for key, value in cfg.items() if key != "seeds"}

    def digest(values):
        return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()

    # 首批结果的指纹包含旧清单。只有其余配置逐项匹配时才沿用原标识，
    # 使已有权重、校准记录和预测缓存可以继续使用；新协议直接按 settings 计算。
    original_id = "f8191f4f982c07196abff694c9ffe05109a9655c91133e36a19a3e11b939336e"
    if digest(dict(settings, seeds=[0, 1, 2])) == original_id:
        return original_id
    return digest(settings)


def load_protocol():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg["protocol_id"] = protocol_id(cfg)
    checkout = Path(upstream.__file__).resolve().parents[1]
    revision = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != cfg["model"]["laya_commit"]:
        raise ValueError(f"Laya 源码版本与配置不符：{revision}")
    return cfg


def base_checkpoint(cfg):
    spec = cfg["model"]
    cache = os.environ.get("HF_HUB_CACHE")
    return Path(snapshot_download(repo_id=spec["repo_id"], revision=spec["revision"],
                                  cache_dir=cache, local_files_only=True))


def run_dir(cfg, method, seed):
    root = ROOT / cfg["output"]
    if method == "base" and seed is None:
        return root / "base"
    if method not in cfg["losses"] or seed not in cfg["seeds"]:
        raise ValueError(f"配置中没有这一组合：method={method}, seed={seed}")
    return root / method / f"seed_{seed}"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def new_file(path):
    """同目录临时文件写完后独占发布；失败或并发调用不会替换已有产物。"""
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
    try:
        yield temporary
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path, payload):
    with new_file(path) as temporary:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
                             + "\n", encoding="utf-8")


def load_rows(cfg, split):
    spec = cfg["splits"][split]
    path = ROOT / spec["path"]
    # 重新生成 JSONL 时 Windows 与 Linux 可有不同换行符。
    content = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(content).hexdigest() != spec["sha256"]:
        raise ValueError(f"{split} 的数据指纹与配置不符：{path}")
    rows = [json.loads(line) for line in content.splitlines()]
    ids = set()
    for row in rows:
        question = row["questions"]["stance"]
        record = row["meta"]["source_record"]
        if (set(row["questions"]) != {"stance"} or question["type"] != "choice"
                or question["criteria"] != cfg["labels"] or "option_order" in question
                or "gold" in row or row["expected"]["stance"] not in cfg["labels"]
                or record in ids):
            raise ValueError(f"{split} 的类别、监督或记录号异常：{record}")
        ids.add(record)
    if len(rows) != spec["count"]:
        raise ValueError(f"{split} 条数异常：{len(rows)}")
    return rows


def encode_rows(cfg, tok, rows):
    # 保持 JSONL 行序，把题目、三个候选、正文 token 和人工标签组织成训练项。
    # 如果上游跳过了某一行，下游的记录号或 gold 列号就可能错位，所以必须核对条数。
    options = cfg["training"]
    items, skipped = upstream.items_from_rows(
        tok, rows, options["max_len"], options["head_max_len"],
        label_smoothing=options["label_smoothing"],
    )
    if skipped or len(items) != len(rows):
        raise ValueError(f"转换后有 {len(items)}/{len(rows)} 个配对，跳过原因 {skipped}")
    return items


def raw_logits(cfg, model, tok, model_cfg, items):
    # 上游 calibration_records 会切到 eval 并关闭梯度，按输入顺序返回每条记录。
    # r[1] 是该行未缩放的 logits。堆叠后形状为 [配对数, 3]，列序与 YAML 一致。
    options = cfg["training"]
    records = upstream.calibration_records(
        model, tok, items, torch.device(cfg["device"]), options["max_len"],
        options["head_max_len"], batch_size=cfg["evaluation"]["batch_size"],
        parallel=uses_parallel_layout(model_cfg),
    )
    scores = np.stack([r[1] for r in records])
    if scores.shape != (len(items), len(cfg["labels"])) or not np.isfinite(scores).all():
        raise ValueError("原始 logits 维度错误或出现非有限值")
    return scores


def score_rows(cfg, checkpoint, rows):
    model, tok, model_cfg = upstream.load_checkpoint(str(checkpoint))
    model.to(cfg["device"])
    return raw_logits(cfg, model, tok, model_cfg, encode_rows(cfg, tok, rows))


def gold_ids(cfg, rows):
    labels = cfg["labels"]
    return np.array([labels.index(row["expected"]["stance"]) for row in rows])


def log_probabilities(scores, temperature):
    # 沿类别轴计算 log_softmax(z/T)。在对数空间减去 logsumexp，
    # 即使真实类别的概率非常小，也能稳定地计算负对数似然。
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError(f"温度必须为正且有限：{temperature}")
    z = scores.astype(np.float64) / temperature
    return z - np.logaddexp.reduce(z, axis=1, keepdims=True)


def checkpoint_info(cfg, method, seed):
    directory = run_dir(cfg, method, seed)
    if method == "base":
        checkpoint = base_checkpoint(cfg)
        expected_hash = cfg["model"]["weights_sha256"]
    else:
        checkpoint = directory / "checkpoint"
        run = read_json(directory / "run.json")
        if (run["protocol_id"], run["method"], run["seed"]) != (cfg["protocol_id"], method, seed):
            raise ValueError(f"训练记录与本次配置不符：{directory}")
        expected_hash = run["weights_sha256"]
    if sha256(checkpoint / "model.safetensors") != expected_hash:
        raise ValueError(f"权重指纹不符：{checkpoint}")
    identity = dict(protocol_id=cfg["protocol_id"], method=method, seed=seed,
                    weights_sha256=expected_hash)
    return checkpoint, identity
