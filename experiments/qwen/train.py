"""单字母全词表监督微调。按优化器更新窗口恢复，只保存 LoRA 和训练状态。"""
import math
import os
import random
from pathlib import Path
from time import perf_counter

from .engine import DATA, TRAIN, apply_adapter, torch, tuned, vocab
from common import gold_ids, save_json, sha256


def bucket(n):
    for w in TRAIN["buckets"]:
        if n <= w:
            return w
    raise ValueError(f"实际长度 {n} 超出配置，不截断")


def windows(ids, epoch):
    # 先随机组成有效批次，仅在每个更新窗口内部按长度重新排序。
    order = list(range(len(ids)))
    random.Random(TRAIN["seed"] + epoch).shuffle(order)
    size = TRAIN["batch"]
    return [sorted(order[i:i+size], key=lambda j: len(ids[j])) for i in range(0,len(ids),size)]


class Steps:
    """图中只包含一次前后向，优化器、裁剪和学习率仍按整个窗口执行一次。"""
    def __init__(self, net, ids, gold, graphs):
        self.net, self.ids, self.gold = net.train(), ids, gold
        self.params = list(tuned(net).values())
        self.total = torch.zeros((), device="cuda")
        self.graphs = {}
        self.static = {}
        widths = sorted({bucket(len(x)) for x in ids}, reverse=True)
        for w in widths:
            self.static[w] = torch.zeros((TRAIN["buckets"][w], w+2), dtype=torch.long, device="cuda")
        if not graphs:
            return
        # 共享池只存单次前后向的临时量。图之间串行，输入、累计损失和梯度均在池外预分配。
        rng = torch.cuda.get_rng_state()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for w in widths:
                self.static[w][:, -1] = 32
                self.backward(w)
        torch.cuda.current_stream().wait_stream(stream)
        self.clear()
        torch.cuda.empty_cache()
        pool = torch.cuda.graph_pool_handle()
        for w in widths:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, stream=stream):
                self.backward(w)
            self.graphs[w] = graph
        torch.cuda.set_rng_state(rng)
        self.clear()

    def clear(self):
        self.total.zero_()
        self.net.zero_grad(set_to_none=False)

    def backward(self, w):
        z = self.static[w]
        logits = vocab(self.net, z[:, :w], z[:, w])
        # 第 L-1 个位置预测第 L 个 token。目标是 A/B/C 的词表编号，不对提示或填充求损失。
        loss = torch.nn.functional.cross_entropy(logits, z[:, -1], reduction="sum", ignore_index=-100)
        (loss / TRAIN["batch"]).backward()
        self.total.add_(loss.detach())

    def gradients(self, indices):
        self.clear()
        pos = 0
        while pos < len(indices):
            w = bucket(len(self.ids[indices[pos]]))
            b = len(self.static[w])
            block = []
            while pos < len(indices) and len(block)<b:
                i = indices[pos]
                x = self.ids[i]
                if len(x)>w:
                    break
                block.append(x + [248044]*(w-len(x)) + [len(x)-1, 32+int(self.gold[i])])
                pos += 1
            # 尾批补齐行无监督，避免丢弃真实配对。
            block.extend([[248044]*w + [0,-100]]*(b-len(block)))
            self.static[w].copy_(torch.tensor(block), non_blocking=True)
            if w in self.graphs:
                self.graphs[w].replay()
            else:
                self.backward(w)
        if len(indices) != TRAIN["batch"]:
            torch._foreach_mul_([p.grad for p in self.params], TRAIN["batch"]/len(indices))
        return self.total/len(indices)


def optimizer_for(net, count):
    opt = torch.optim.AdamW(tuned(net).values(), lr=TRAIN["lr"], weight_decay=TRAIN["weight_decay"], fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, count, eta_min=TRAIN["min_lr"])
    return opt, schedule


def update(steps, opt, schedule, indices):
    loss = steps.gradients(indices)
    norm = torch.nn.utils.clip_grad_norm_(steps.params, TRAIN["grad_clip"], error_if_nonfinite=True)
    if not torch.isfinite(loss) or norm.item() == 0:
        raise FloatingPointError("损失非有限或梯度为零")
    opt.step()
    schedule.step()
    return loss.item()


def checkpoint(path, net, opt, schedule, cursor):
    state = dict(cursor=cursor, adapter={k:p.detach().cpu() for k,p in tuned(net).items()},
                 optimizer=opt.state_dict(), scheduler=schedule.state_dict(),
                 cpu_rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state())
    tmp = path.with_suffix(".part")
    torch.save(state, tmp)
    os.replace(tmp, path)


def restore(path, net, opt, schedule):
    state = torch.load(path, map_location="cpu", weights_only=True)
    apply_adapter(tuned(net), state["adapter"])
    opt.load_state_dict(state["optimizer"])
    schedule.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["gpu_rng"])
    return state["cursor"]


def train(net, ids, rows, out):
    per_epoch = math.ceil(len(ids)/TRAIN["batch"])
    total = per_epoch * TRAIN["epochs"]
    opt, schedule = optimizer_for(net, total)
    dest = out/"resume.pt"
    torch.cuda.reset_peak_memory_stats()
    steps = Steps(net, ids, gold_ids(DATA, rows), TRAIN["cuda_graphs"])
    cursor = dict(step=0, elapsed=0., seen=0, ce=0., epochs=[], peak_gib=0.)
    if dest.exists():
        cursor = restore(dest,net,opt,schedule)
        if schedule.last_epoch != cursor["step"]:
            raise ValueError("恢复步数与学习率不匹配")
        print("恢复至更新步",cursor["step"])
    torch.cuda.synchronize()
    start, previous = perf_counter(),cursor["elapsed"]
    for epoch in range(TRAIN["epochs"]):
        for j,indices in enumerate(windows(ids,epoch)):
            if epoch*per_epoch+j < cursor["step"]:
                continue
            loss = update(steps,opt,schedule,indices)
            cursor["step"] += 1
            cursor["ce"] += loss * len(indices)
            cursor["seen"] += len(indices)
            step = cursor["step"]
            if j+1 == per_epoch:
                cursor["epochs"].append(dict(epoch=epoch+1, mean_ce=cursor["ce"]/len(ids), updates=per_epoch))
                cursor["ce"] = 0.
            if step==1 or step%5==0 or j+1==per_epoch:
                torch.cuda.synchronize()
                cursor["elapsed"] = previous + perf_counter()-start
                cursor["peak_gib"] = max(cursor["peak_gib"], torch.cuda.max_memory_allocated()/2**30)
                rate = cursor["seen"]/cursor["elapsed"]
                left = (len(ids)*TRAIN["epochs"]-cursor["seen"])/rate
                print(f"SFT {epoch+1}/{TRAIN['epochs']} 轮 | 更新 {step}/{total} | CE {loss:.4f} | "
                      f"{rate:.2f} 对/s | 训练剩余约 {left/60:.1f} 分钟 | 峰值 {cursor['peak_gib']:.2f} GiB")
            if step%TRAIN["save_every"]==0 or j+1==per_epoch:
                checkpoint(dest,net,opt,schedule,cursor)
    if cursor["seen"] != len(ids)*TRAIN["epochs"] or cursor["step"] != total:
        raise RuntimeError("训练覆盖不完整")
    from safetensors.torch import save_file
    tmp = out/"adapter.part"
    save_file({n:p.detach().cpu().contiguous() for n,p in tuned(net).items()},tmp)
    os.replace(tmp,out/"adapter.safetensors")
    save_json(out/"training.json",dict(**cursor,trainable=sum(p.numel() for p in steps.params),
                                      sha256=sha256(out/"adapter.safetensors")))
