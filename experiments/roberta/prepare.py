"""准备实验 A 的中文 RoBERTa。默认只读离线检查，不训练或保存随机分类头。"""

import argparse
from pathlib import Path

import torch
import yaml
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from experiments.laya_full.common import load_rows, sha256

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/roberta.yaml"
PREFIX = "根据微博正文，作者对下列目标持什么立场？\n目标："


def text_pair(row):
    # 保留 JSONL 原始记录号和标签。编码器只读正文与目标，不拼入问题模板和答案。
    instruction = row["questions"]["stance"]["instructions"]
    target = instruction.removeprefix(PREFIX)
    if target == instruction or not target.strip() or not row["state"].strip():
        raise ValueError(f"无法提取正文或目标，记录号 {row['meta']['source_record']}")
    return row["state"], target


def snapshot(spec, download=False):
    path = Path(snapshot_download(
        repo_id=spec["repo_id"], revision=spec["revision"],
        allow_patterns=list(spec["sha256"]), local_files_only=not download,
    ))
    for name, digest in spec["sha256"].items():
        if not (path / name).is_file() or sha256(path / name) != digest:
            raise ValueError(f"模型文件缺失或 SHA-256 不符：{path / name}")
    return path


def classifier(path, labels):
    model, info = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True, use_safetensors=False, weights_only=True,
        id2label=dict(enumerate(labels)), label2id={v: k for k, v in enumerate(labels)},
        output_loading_info=True,
    )
    missing = set(info["missing_keys"])
    if (missing != {"classifier.weight", "classifier.bias"}
            or info["mismatched_keys"] or info["error_msgs"]):
        raise RuntimeError(f"预训练权重加载异常 {info}")
    return model, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="允许从 Hugging Face 补齐指定快照")
    args = parser.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    data = yaml.safe_load((ROOT / cfg["data_config"]).read_text(encoding="utf-8"))
    labels = data["labels"]
    path = snapshot(cfg["model"], args.download)
    print(f"快照校验通过 {path}")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    if len(tokenizer) != config.vocab_size:
        raise ValueError("分词器词表大小与模型配置不一致")
    for split in ("train", "calibration", "test"):
        rows = load_rows(data, split)
        pairs = [text_pair(row) for row in rows]
        # 使用句对编码，统计含 [CLS]、[SEP] 的实际长度，检查时不做截断。
        lengths = []
        for start in range(0, len(pairs), 256):
            batch = tokenizer(pairs[start:start + 256], truncation=False, verbose=False)
            lengths.extend(map(len, batch["input_ids"]))
        if len(lengths) != len(rows) or max(lengths) > config.max_position_embeddings:
            raise ValueError(f"{split} 编码条数或长度异常，请先检查输入")
        print(f"{split} {len(rows)} 对，最长 {max(lengths)} tokens，数据校验通过")
        if split == "train":
            samples = pairs[:2]

    inputs = tokenizer(samples, padding=True, return_tensors="pt")
    segments = inputs["token_type_ids"]
    if not ((segments == 1).sum(dim=1) > 1).all():
        raise ValueError("分词器未生成目标分段")
    torch.manual_seed(0)
    model, missing = classifier(path, labels)
    model.eval()
    with torch.inference_mode():
        logits = model(**inputs).logits
    if logits.shape != (len(samples), len(labels)) or not torch.isfinite(logits).all():
        raise ValueError("三分类前向检查失败")
    print(f"{type(model).__name__} | {labels} | 输入 {tuple(segments.shape)} | logits {tuple(logits.shape)}")
    print(f"新初始化参数 {sorted(missing)}。仅检查接口，未训练、未评测。")


if __name__ == "__main__":
    main()
