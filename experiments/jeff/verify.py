"""只读数据预检与临时更新测试，不产生正式结果。"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from .tasks import CFG, MODELS, LABELS, groups, stance_epoch, render
from .train import (TRAIN, DATA, Prompt, base_path, configure, encode, fit, decision, load, pack,
                    attach, torch, reload_adapter, hidden, optimizer, ChoiceSteps, update, load_rows)
from experiments.qwen.train import checkpoint, restore
from experiments.qwen4.bundle import check_model


def check_data(size):
    path=base_path(size)
    spec=MODELS[size]
    check_model(path,dict(spec,files={k:v for k,v in spec["files"].items() if k!="LICENSE"}))
    prompt=Prompt("base",path)
    rows=load_rows(DATA,"train")
    val=load_rows(DATA,"calibration")
    test=load_rows(DATA,"test")
    gs=groups(test,rows,val)
    assert len({r["state"] for r in rows}&{r["state"] for r in test})==0
    ids=prompt.encode(rows)
    assert max(map(len,ids))<=max(TRAIN["buckets"])
    for arm in CFG["arms"]:
        for epoch in range(3 if arm=="shuffled" else 1):
            items,gold=stance_epoch(rows,arm,epoch)
            enc=encode(prompt.tok,items)
            assert all(it["questions"]["stance"]["criteria"][k]==r["expected"]["stance"]
                       for it,k,r in zip(items,gold,rows,strict=True))
            assert [len(x) for x in ids]==[len(x) for x in enc]
            if arm=="fixed":
                assert ids==enc
            else:
                assert len({tuple(it["questions"]["stance"]["criteria"]) for it in items})==6
            print(arm,epoch+1,"labels, lengths and coverage OK",flush=True)
    joint=[q for g in gs for q in g.questions(test)]
    for g in gs:
        assert sorted(g.gold)==[0,1,2]
        for y,k in enumerate(g.gold):
            assert test[g.positions[k]]["expected"]["stance"]==LABELS[y]
    print("max lengths",max(map(len,ids)),max(map(len,encode(prompt.tok,joint))))
    print("PASS",size,len(rows),len(val),len(test),len(joint),sum(g.strict for g in gs))


def smoke(size,level,folder,compact=False):
    # 只抽 train，短序列便于笔记本检查。训练、断点与末轮重载均在临时目录内。
    rows=load_rows(DATA,"train")
    prompt=Prompt("base",base_path(size))
    short=sorted(rows[:512],key=lambda r:len(r["state"]))[:24]
    ids=prompt.encode(short)
    if compact:
        TRAIN["buckets"]={96:2,128:2,160:1,192:1,256:1,384:1}
    TRAIN.update(batch=8,epochs=1,save_every=1)
    torch.manual_seed(0)
    net=load(base_path(size),adapter=True)
    x=pack(ids[:2])
    with torch.no_grad():
        h=hidden(net,*x)
        attach(net,torch.zeros_like(h[0]),torch.ones_like(h[0]))
        torch.testing.assert_close(net.decision(h),h@net.lm_head.weight[32:35].float().T,rtol=0,atol=0)
    frozen=net.model.embed_tokens.weight[:32].detach().clone()
    lora=next(p for n,p in net.named_parameters() if ".lora_B." in n)
    original=lora.detach().clone()
    steps=ChoiceSteps(net,ids,[LABELS.index(r["expected"]["stance"]) for r in short],TRAIN["cuda_graphs"])
    opt,sched=optimizer(net,3)
    update(steps,opt,sched,list(range(8)))
    assert not torch.equal(original,lora) and net.decision.delta.weight.abs().sum()>0
    assert torch.equal(frozen,net.model.embed_tokens.weight[:32])
    assert all(not p.requires_grad or ".lora_" in n or "decision.delta" in n for n,p in net.named_parameters())
    with torch.no_grad():
        before=decision(net.eval(),*x)
    checkpoint(folder/"state.pt",net,opt,sched,{"step":1})
    with torch.no_grad():
        net.decision.delta.bias.add_(2)
    assert restore(folder/"state.pt",net,opt,sched)=={"step":1} and sched.last_epoch==1
    with torch.no_grad():
        torch.testing.assert_close(decision(net,*x),before,rtol=0,atol=0)
    del net,steps,opt,sched,lora
    torch.cuda.empty_cache()
    for arm in CFG["arms"]:
        dest=folder/arm
        dest.mkdir()
        fit(size,arm,dest,level,short)
        torch.cuda.empty_cache()
        reloaded=reload_adapter(load(base_path(size),adapter=True),dest)
        with torch.no_grad():
            out=decision(reloaded,*x)
            assert out.shape==(2,3) and torch.isfinite(out).all()
            assert torch.equal(reloaded.decision.delta.weight.cpu(),torch.load(
                dest/"resume.pt",map_location="cpu",weights_only=True)["adapter"]["decision.delta.weight"])
        del reloaded
        torch.cuda.empty_cache()
    print("PASS updates, frozen weights, optimizer restore, both arms and reload",size)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["check","smoke"])
    p.add_argument("size",choices=MODELS)
    p.add_argument("--compact",action="store_true")
    args=p.parse_args()
    configure(args.size,0)
    if args.action=="check":
        check_data(args.size)
    else:
        with TemporaryDirectory() as d:
            smoke(args.size,0,Path(d),args.compact)
