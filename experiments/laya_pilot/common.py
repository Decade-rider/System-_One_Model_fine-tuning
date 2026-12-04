"""C-STANCE 先导实验共用的路径、检查点和推理函数。"""

import json
import math
import os
from pathlib import Path

import laya
import torch
from huggingface_hub import snapshot_download
from laya.calibrate import records_from_labeled
from laya.common import QTYPES, temp_bucket


ROOT = Path(__file__).resolve().parents[2]
TUNED = ROOT / "results/c_stance_laya_soft_ce_120_seed0"
SAMPLE = ROOT / "data/c_stance_subtaskA_train_sample120.jsonl"
LABELS = ("支持", "反对", "中立")


def base_checkpoint():
    default_cache = "E:/huggingface_cache" if os.name == "nt" else "/mnt/e/huggingface_cache"
    return Path(snapshot_download(
        repo_id="convaiinnovations/laya-multilingual",
        revision="f935c1d79e8b3328927e9a25468ef2df487aa9b4",
        cache_dir=os.environ.get("HF_HUB_CACHE", default_cache),
        local_files_only=True,
    ))


def select_examples():
    # 固定取文件中每种人工标签首次出现的记录，避免按预测结果挑例子。
    selected = {}
    with SAMPLE.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            label = row["expected"]["stance"]
            selected.setdefault(label, row)
            if len(selected) == len(LABELS):
                break
    return [selected[label] for label in LABELS]


@torch.inference_mode()
def inspect_logits(checkpoint, examples):
    results = []

    with laya.Agent(str(checkpoint), device="cuda", vegaml=False) as agent:
        for row in examples:
            questions = row["questions"]
            question = questions["stance"]

            # 当前 JSONL 按这个顺序写入三个选项，且没有重排。
            # 这决定了每个 logit 对应哪个中文标签。
            assert tuple(question["criteria"]) == LABELS
            assert "option_order" not in question

            gold = row["expected"]["stance"]
            target = [float(label == gold) for label in LABELS]
            pairs = [(row["state"], questions, {"stance": target})]

            # 一条记录、一道题：应当恰好返回一个 (题型, logits, 标签向量, 选项数)。
            record, = records_from_labeled(agent, pairs)
            question_type, raw_logits, _, n_options = record
            assert question_type == QTYPES["choice"] and n_options == len(LABELS)

            z = torch.as_tensor(raw_logits, dtype=torch.float64)
            assert z.shape == (len(LABELS),) and torch.isfinite(z).all()

            bucket = temp_bucket(question_type, n_options)
            temperature = agent.temperature_by_options.get(
                bucket, agent.temperature[question_type]
            )
            p_raw = torch.softmax(z, dim=0)
            p_cal = torch.softmax(z / temperature, dim=0)

            # 用正常推理入口独立核对。Agent 对外返回的概率保留四位小数。
            public = agent.predict(row["state"], questions)["answers"]["stance"]
            for i, label in enumerate(LABELS):
                assert math.isclose(
                    p_cal[i].item(), public["probabilities"][label],
                    rel_tol=0.0, abs_tol=0.0001,
                ), (row["meta"]["source_record"], label, p_cal.tolist(), public)

            assert p_raw.argmax().item() == p_cal.argmax().item()
            results.append((z, p_raw, p_cal, temperature))

    return results
