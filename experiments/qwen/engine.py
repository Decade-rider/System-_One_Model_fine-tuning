"""Qwen3.5-0.8B 纯文本立场判断。训练和推理只使用提示末位的词表分数。"""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "laya"), str(ROOT / "experiments/laya_full")]
os.environ.setdefault("HF_HUB_CACHE", str(Path(os.getenv("HF_HOME", Path.home()/".cache/huggingface")) / "hub"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch
import yaml
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, Qwen3_5ForCausalLM
from common import sha256
from experiments.roberta.prepare import text_pair

SPEC = yaml.safe_load((ROOT / "configs/qwen_08b.yaml").read_text(encoding="utf8"))
DATA = yaml.safe_load((ROOT / SPEC["data_config"]).read_text(encoding="utf8"))
TRAIN = SPEC["training"]
OUTPUT = ROOT / "results/qwen_08b"
LETTERS = (32, 33, 34)
if DATA["labels"] != ["支持", "反对", "中立"]:
    raise ValueError("类别与提示的 ABC 顺序不一致")


def snapshot(kind):
    spec = SPEC["models"][kind]
    folder = Path(os.environ["HF_HUB_CACHE"]) / ("models--" + spec["repo"].replace("/", "--"))
    path = folder / "snapshots" / spec["revision"]
    files = {"model.safetensors-00001-of-00001.safetensors": "weights", "tokenizer.json": "tokenizer"}
    if kind == "chat":
        files["chat_template.jinja"] = "template"
    for filename, key in files.items():
        if sha256(path / filename) != spec[key]:
            raise ValueError(f"文件指纹错误 {path / filename}")
    return path


class Prompt:
    def __init__(self, kind, path):
        self.kind = kind
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        # 模板只渲染固定外壳。每个样本拼接后整体分词，避免拼接 token 产生边界误差。
        mark = "__STANCE_BODY__"
        if kind == "chat":
            template = self.tok.apply_chat_template(
                [dict(role="user", content=mark)], tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
            self.prefix, self.suffix = template.split(mark)
        else:
            self.prefix, self.suffix = "", "\n答案："
        example = self.prefix + SPEC["prompt"].format(text="示例", target="目标") + self.suffix
        ids = self.tok.encode(example, add_special_tokens=False)
        for ch, token in zip("ABC", LETTERS):
            if self.tok.encode(example + ch, add_special_tokens=False) != ids + [token]:
                raise ValueError(f"{ch} 并非独立的单个 token")

    def encode(self, rows):
        texts = []
        for row in rows:
            text, target = text_pair(row)
            texts.append(self.prefix + SPEC["prompt"].format(text=text, target=target) + self.suffix)
        return self.tok(texts, add_special_tokens=False, truncation=False, return_attention_mask=False)["input_ids"]


def load(path, adapter=False):
    net, info = Qwen3_5ForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        output_loading_info=True)
    if any(info.values()) or not net.config.tie_word_embeddings:
        raise RuntimeError(f"文本权重未正确加载 {info}")
    net.cuda()
    if adapter:
        net = get_peft_model(net, LoraConfig(**TRAIN["lora"], task_type="CAUSAL_LM")).get_base_model()
        for name, p in net.named_parameters():
            if p.requires_grad != (".lora_" in name):
                raise ValueError(f"意外的可训练范围 {name}")
            if p.requires_grad:
                p.data = p.data.float()
    return net.eval()


def pack(ids, width=None):
    lengths = [len(x) for x in ids]
    width = width or max(lengths)
    if min(lengths) < 1 or max(lengths) > width:
        raise ValueError("序列为空或被截断")
    # 右侧填充。因果注意力和单向递推都只读取前缀，末位必须按真实长度选取。
    packed = torch.tensor([x + [248044] * (width-len(x)) + [len(x)-1] for x in ids])
    packed = packed.cuda(non_blocking=True)
    return packed[:, :-1], packed[:, -1]


def vocab(net, x, end):
    # [B,L,H] -> [B,H] -> [B,V]；不分配 B × L × V 的全序列 logits。
    h = net.model(input_ids=x, use_cache=False).last_hidden_state
    return net.lm_head(h[torch.arange(len(x), device=x.device), end]).float()


def classify(logits, mode):
    if mode == "generate":
        # 单步贪心生成，不约束词表。非法 token 统一编码为 -1。
        token = logits.argmax(-1)
        return torch.where((token >= 32) & (token <= 34), token - 32, -1)
    return logits[:, 32:35].argmax(-1)


def tuned(net):
    return {name: p for name, p in net.named_parameters() if p.requires_grad}


def apply_adapter(params, weights):
    if not params or set(params) != set(weights):
        raise ValueError("LoRA 参数清单不一致")
    with torch.no_grad():
        for name, param in params.items():
            param.copy_(weights[name])
