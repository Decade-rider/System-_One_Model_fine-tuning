"""C-STANCE 的三槽 Jeff 变体。共享实验 A 的分桶、CUDA Graph、梯度累积及恢复协议。"""
import math
import os
import random
from pathlib import Path
from time import perf_counter

from experiments.qwen.engine import (TRAIN, DATA, LETTERS, Prompt, load, pack, torch,
                                    tuned, apply_adapter)
from experiments.qwen.train import Steps, windows, update, checkpoint, restore
from experiments.qwen4.bundle import modeldir
from common import save_json, read_json, sha256, load_rows
from safetensors.torch import save_file, load_file
from .tasks import CFG, FOUR, MODELS, render, stance_epoch


def base_path(size):
    return modeldir(Path(os.environ["HF_HUB_CACHE"]), MODELS[size])


def configure(size, level):
    widths = CFG["buckets_08"] if size == "0.8b" else FOUR["training"]["buckets"]
    TRAIN["buckets"] = {int(k):max(1,v//(2**level)) for k,v in widths.items()}
    TRAIN["cuda_graphs"] = level == 0
    if (TRAIN["seed"], TRAIN["epochs"], TRAIN["batch"], TRAIN["lora"]["r"]) != (0,3,256,16):
        raise ValueError("实验 A 共享配置已改变")


def encode(tok, rows):
    return tok([render(r) for r in rows], add_special_tokens=False, truncation=False,
               return_attention_mask=False)["input_ids"]


class Head(torch.nn.Module):
    """h [B,d]、原字母行 [3,d]。仅 delta 参与训练，固定训练集逐维统计。"""
    def __init__(self, rows, mu, sigma):
        super().__init__()
        self.register_buffer("rows",rows.detach().clone().float())
        self.register_buffer("mu",mu)
        self.register_buffer("sigma",sigma)
        self.delta = torch.nn.Linear(rows.shape[1],3,device=rows.device,dtype=torch.float32)
        torch.nn.init.zeros_(self.delta.weight)
        torch.nn.init.zeros_(self.delta.bias)

    def forward(self, h):
        h = h.float()
        return h @ self.rows.T + self.delta((h-self.mu)/self.sigma)


def hidden(net, x, end):
    h = net.model(input_ids=x,use_cache=False).last_hidden_state
    return h[torch.arange(x.shape[0],device=x.device),end].float()


def decision(net, x, end):
    return net.decision(hidden(net,x,end))


def write_tensor(path, tensors):
    tmp=path.with_suffix(".partial")
    save_file({n:p.detach().cpu().contiguous() for n,p in tensors.items()},tmp)
    os.replace(tmp,path)


@torch.no_grad()
def statistics(net, ids, path, token_budget):
    # 两个组都用同一份原始固定顺序训练提示，不使用 val、test 或任何反转题。
    if not path.exists():
        indices = random.Random(TRAIN["seed"]).sample(range(len(ids)),min(CFG["stats_n"],len(ids)))
        sequence = sorted((ids[i] for i in indices),key=len,reverse=True)
        parts, i = [],0
        while i < len(sequence):
            n = max(1,token_budget//len(sequence[i]))
            parts.append(hidden(net,*pack(sequence[i:i+n])))
            i += n
        h = torch.cat(parts)
        write_tensor(path,dict(mu=h.mean(0),sigma=h.std(0).clamp_min(1e-6),
                               indices=torch.tensor(indices)))
    stats = load_file(path,device="cuda:0")
    mu,sigma = stats["mu"],stats["sigma"]
    if not torch.isfinite(mu).all() or not torch.isfinite(sigma).all() or not (sigma>0).all():
        raise ValueError("标准化统计异常")
    return mu,sigma


def attach(net, mu, sigma):
    net.decision = Head(net.lm_head.weight[list(LETTERS)],mu,sigma)


class ChoiceSteps(Steps):
    def backward(self,w):
        block = self.static[w]
        logits = decision(self.net,block[:,:w],block[:,w])
        # 复用 Qwen 的打包格式：合法标签是 token ID 32..34，尾行保留 -100。
        token = block[:,-1]
        gold = torch.where(token == -100,token,token-LETTERS[0])
        loss = torch.nn.functional.cross_entropy(logits,gold,reduction="sum",ignore_index=-100)
        (loss/TRAIN["batch"]).backward()
        self.total.add_(loss.detach())


def optimizer(net,total):
    params = tuned(net)
    lora = [v for k,v in params.items() if ".lora_" in k]
    delta = list(net.decision.delta.parameters())
    if not lora or len(params)!=len(lora)+len(delta):
        raise ValueError("参数范围应仅含 LoRA 和决策头")
    opt = torch.optim.AdamW([dict(params=lora,lr=TRAIN["lr"]),dict(params=delta,lr=CFG["head_lr"])],
                            weight_decay=TRAIN["weight_decay"],fused=True)
    return opt,torch.optim.lr_scheduler.CosineAnnealingLR(opt,total,eta_min=TRAIN["min_lr"])


def final_hash(folder, n=33416):
    report = read_json(folder/"training.json")
    path = folder/"adapter.safetensors"
    if (report["step"]!=math.ceil(n/TRAIN["batch"])*TRAIN["epochs"] or
        report["seen"]!=n*TRAIN["epochs"] or report["sha256"]!=sha256(path)):
        raise ValueError(f"训练记录或权重异常 {path}")
    return report["sha256"]


def reload_adapter(net, folder):
    params=load_file(folder/"adapter.safetensors",device="cuda:0")
    attach(net,params.pop("decision.mu"),params.pop("decision.sigma"))
    apply_adapter(tuned(net),params)
    return net.eval()


def fit(size, arm, folder, level, smoke_rows=None):
    rows = load_rows(DATA,"train") if smoke_rows is None else smoke_rows
    if (folder/"training.json").exists():
        return final_hash(folder,len(rows))
    prompt = Prompt("base",base_path(size))
    ids = prompt.encode(rows)
    torch.manual_seed(TRAIN["seed"])
    net = load(base_path(size),adapter=True)
    stats_path=folder.parent/f"{size}-stats.safetensors"
    mu,sigma=statistics(net,ids,stats_path,max(384,3072//(2**level)))
    attach(net,mu,sigma)
    with torch.no_grad():
        sample = hidden(net,*pack(ids[:2]))
        torch.testing.assert_close(net.decision(sample),sample@net.decision.rows.T,atol=0,rtol=0)
    n=len(rows)
    per_epoch=math.ceil(n/TRAIN["batch"])
    total=TRAIN["epochs"]*per_epoch
    opt,schedule=optimizer(net,total)
    print(f"{size} {arm}: {n} 对, {sum(p.numel() for p in tuned(net).values()):,} 个可训练参数",
          "buckets",TRAIN["buckets"],"graphs",TRAIN["cuda_graphs"],flush=True)
    torch.cuda.reset_peak_memory_stats()
    steps=ChoiceSteps(net,ids,None,TRAIN["cuda_graphs"])
    cursor=dict(step=0,seen=0,elapsed=0.,epochs=[],ce=0.,peak_gib=0.,
                stats=sha256(stats_path),levels=[],size=size,arm=arm)
    dest=folder/"resume.pt"
    if dest.exists():
        cursor=restore(dest,net,opt,schedule)
        if (schedule.last_epoch,cursor["arm"],cursor["size"],cursor["stats"])!=(
                cursor["step"],arm,size,sha256(stats_path)):
            raise ValueError("恢复状态与训练记录不一致")
        print("继续完成更新",cursor["step"],"/",total)
    cursor["levels"].append([cursor["step"],level])
    start,previous=perf_counter(),cursor["elapsed"]
    for epoch in range(TRAIN["epochs"]):
        if (epoch+1)*per_epoch<=cursor["step"]:
            continue
        prompts,gold=stance_epoch(rows,arm,epoch)
        encoded=encode(prompt.tok,prompts)
        if arm=="fixed" and encoded!=ids:
            raise ValueError("固定模板与实验 A 不一致")
        if any(len(x)!=len(y) for x,y in zip(encoded,ids,strict=True)):
            raise ValueError("排列改变分桶长度，需核查配对控制")
        steps.ids,steps.gold=encoded,gold
        for j,indices in enumerate(windows(ids,epoch)):
            if epoch*per_epoch+j<cursor["step"]:
                continue
            loss=update(steps,opt,schedule,indices)
            cursor["step"]+=1
            cursor["seen"]+=len(indices)
            cursor["ce"]+=loss*len(indices)
            step=cursor["step"]
            if j+1==per_epoch:
                cursor["epochs"].append(dict(mean_ce=cursor["ce"]/n,updates=per_epoch))
                cursor["ce"]=0.
            if step==1 or step%5==0 or j+1==per_epoch or step%TRAIN["save_every"]==0:
                torch.cuda.synchronize()
                cursor["elapsed"]=previous+perf_counter()-start
                cursor["peak_gib"]=max(cursor["peak_gib"],torch.cuda.max_memory_allocated()/2**30)
                rate=cursor["seen"]/cursor["elapsed"]
                left=(n*TRAIN["epochs"]-cursor["seen"])/rate
                print(f"{size} {arm} 更新 {step}/{total} CE={loss:.4f} {rate:.1f} 对/s "
                      f"本组训练剩余 {left/60:.1f} 分钟 峰值 {cursor['peak_gib']:.2f} GiB",flush=True)
            if step%TRAIN["save_every"]==0 or j+1==per_epoch:
                checkpoint(dest,net,opt,schedule,cursor)
    params=tuned(net)
    target=folder/"adapter.safetensors"
    write_tensor(target,{**params,"decision.mu":mu,"decision.sigma":sigma})
    check=load_file(target)
    for name,p in params.items():
        if not torch.equal(check[name],p.detach().cpu()):
            raise ValueError(name)
    save_json(folder/"training.json",dict(**cursor,sha256=sha256(target),
              trainable=sum(p.numel() for p in params.values()),head=sum(p.numel() for p in net.decision.parameters())))
    return final_hash(folder,n)
