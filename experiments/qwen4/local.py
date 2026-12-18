"""在 8 GiB 笔记本上对已训练检查点测速。保留 BF16 和未合并的 LoRA。"""
import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3_5ForCausalLM
from peft import get_peft_model, LoraConfig
from experiments.qwen.engine import TRAIN, apply_adapter, tuned

class HostEmbedding(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.host = weight.detach().cpu()

    def forward(self, ids):
        return F.embedding(ids.cpu(),self.host).to(ids.device)


class StreamLinear(nn.Module):
    def __init__(self, weight, parts=1):
        super().__init__()
        self.chunks = weight.detach().cpu().chunk(parts,dim=0)

    def forward(self, x):
        if len(self.chunks)==1:
            return F.linear(x,self.chunks[0].to(x.device))
        # 词表与输入 embedding 共享权重。按行分块投影，避免额外常驻整张词表。
        return torch.cat([F.linear(x,chunk.to(x.device)) for chunk in self.chunks],dim=-1)


def local_model(path, adapter=None):
    net,info=Qwen3_5ForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
        attn_implementation="sdpa",output_loading_info=True)
    if any(info.values()) or net.lm_head.weight.data_ptr()!=net.model.embed_tokens.weight.data_ptr():
        raise ValueError(f"Unexpected 4B weights: {info}")
    if adapter is not None:
        net=get_peft_model(net,LoraConfig(**TRAIN["lora"],task_type="CAUSAL_LM")).get_base_model()
        apply_adapter(tuned(net),adapter)
    net.requires_grad_(False)
    net.model.embed_tokens=HostEmbedding(net.model.embed_tokens.weight)
    net.lm_head=StreamLinear(net.lm_head.weight,4)
    staged=0
    for name,mod in reversed(list(net.model.named_modules())):
        if staged>=2*2**30:
            break
        if ".mlp." not in name or type(mod) is not nn.Linear or mod.bias is not None or "lora_" in name:
            continue
        net.model.set_submodule(name,StreamLinear(mod.weight))
        staged+=mod.weight.numel()*mod.weight.element_size()
    if staged<2*2**30:
        raise RuntimeError("MLP staging failed")
    print(f"CPU embedding, streamed vocabulary head and {staged/2**30:.2f} GiB MLP")
    return net.cuda().eval()
