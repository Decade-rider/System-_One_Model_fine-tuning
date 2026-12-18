"""原任务整份校准与测试。迁移只用未校准分数，独立评分沿立场维归一化后跨观点比较。"""
from time import perf_counter
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .tasks import CFG, LABELS, OUT, ROOT, groups, stance_epoch
from .train import (DATA, Prompt, load, load_rows, torch, pack, base_path, encode, decision,
                    reload_adapter, final_hash, apply_adapter, tuned, load_file, sha256)
from .bundle import kev_path
from experiments.inference_efficiency import benchmark
from common import (gold_ids, log_probabilities, save_json, read_json, new_file, protocol_id)
from evaluate import metrics, write_summary
from laya.calibrate import fit_one_temperature, MIN_TYPE_N


def cases():
    yield "roberta",None
    for size in ("0.8b","4b"):
        for name in (*CFG["arms"],"sft","kev"):
            yield name,size
    yield "soft_ce",None
    yield "rlcd",None


def case_id(name,size):
    return f"{size}-{name}" if size else name


def sft_dir(size):
    return ROOT/("results/qwen_08b/sft" if size=="0.8b" else "results/qwen_4b/sft")


def reference(name,size,test):
    if name in ("soft_ce","rlcd"):
        path=ROOT/f"results/laya_full/{name}/seed_0"
        table=pq.read_table(path/"test_predictions.parquet")
        ids=table["source_record"].to_numpy()
        gold=table["gold_id"].to_numpy()
        scores=np.column_stack([table[f"logit_{k}"].to_numpy() for k in LABELS])
    else:
        if name=="sft":
            path=sft_dir(size)/"test.npz"
        elif name=="kev":
            path=kev_path(size)/"finetuned_test_batch256.npz"
        elif name=="roberta":
            path=ROOT/"results/roberta/seed_0/test.npz"
        else:
            raise ValueError(name)
        with np.load(path,allow_pickle=False) as z:
            ids,gold,scores=z["ids"],z["gold"],z["scores"]
            if name=="sft" and z["key"].item()!=sha256(path.parent/"adapter.safetensors"):
                raise ValueError("SFT 适配器与预测不一致")
    if (ids.tolist()!=[r["meta"]["source_record"] for r in test] or
            not np.array_equal(gold,gold_ids(DATA,test)) or scores.shape!=(len(test),3)
            or not np.isfinite(scores).all()):
        raise ValueError(f"正式预测未对齐 {name} {size}")
    return scores


def predictor(name,size,folder):
    if name in ("kev","soft_ce","rlcd"):
        cfg=dict(DATA,protocol_id=protocol_id(DATA))
        fn,_,_,_=benchmark.load(size if name=="kev" else name,cfg,"GPU")
        return fn
    net=load(base_path(size),adapter=True)
    tok=Prompt("base",base_path(size)).tok
    if name=="sft":
        apply_adapter(tuned(net),load_file(sft_dir(size)/"adapter.safetensors"))
        net.eval()
    else:
        final_hash(folder)
        reload_adapter(net,folder)

    def forward(items):
        x,end=pack(encode(tok,items))
        if name=="sft":
            # 与实验 A 一致：保留原 BF16 输出层，只对末位打分。
            h=net.model(input_ids=x,use_cache=False).last_hidden_state
            return net.lm_head(h[torch.arange(len(items),device=x.device),end]).float()[:,32:35]
        return decision(net,x,end)
    return forward


@torch.inference_mode()
def score(fn,items,path,ids,gold,batch):
    if not path.exists():
        order=sorted(range(len(items)),key=lambda j:len(items[j]["state"])+sum(
            map(len,items[j]["questions"]["stance"]["criteria"])),reverse=True)
        scores=np.empty((len(items),3),np.float32)
        start=perf_counter()
        for i in range(0,len(order),batch):
            group=order[i:i+batch]
            scores[group]=fn([items[j] for j in group]).float().cpu().numpy()
            if i%1024<batch or i+batch>=len(order):
                print(path.name,min(i+batch,len(order)),"/",len(order),flush=True)
        if not np.isfinite(scores).all():
            raise FloatingPointError(path)
        with new_file(path) as tmp,tmp.open("wb") as f:
            np.savez(f,ids=ids,gold=gold,scores=scores,seconds=perf_counter()-start,batch=batch)
    with np.load(path,allow_pickle=False) as z:
        scores=z["scores"]
        if (not np.array_equal(z["ids"],ids) or not np.array_equal(z["gold"],gold)
                or scores.shape!=(len(items),3) or not np.isfinite(scores).all()):
            raise ValueError(f"预测文件异常 {path}")
    return scores


def original(fn,folder,split,rows,batch):
    inputs,gold=stance_epoch(rows,"fixed",0)
    ids=np.array([r["meta"]["source_record"] for r in rows])
    return score(fn,inputs,folder/f"{split}.npz",ids,np.array(gold),batch)


def calibrate(fn,folder,val,batch):
    path=folder/"temperature.json"
    logits=original(fn,folder,"calibration",val,batch)
    if not path.exists():
        y=np.eye(3,dtype=np.float32)[gold_ids(DATA,val)]
        temp=float(fit_one_temperature(list(zip(logits,y,strict=True)),min_n=MIN_TYPE_N))
        if not np.isfinite(temp) or temp<=0:
            raise ValueError("温度异常")
        save_json(path,dict(temperature=temp,items=len(val),sha256=sha256(folder/"calibration.npz")))
    info=read_json(path)
    if info["items"]!=len(val) or info["sha256"]!=sha256(folder/"calibration.npz"):
        raise ValueError(path)
    return info["temperature"]


def independent(ordered_logits):
    # [微博, 候选观点, 立场]。不同观点的 logits 存在任意平移，不能跨行直接比较。
    z=np.asarray(ordered_logits,dtype=np.float64)
    return (z-np.logaddexp.reduce(z,axis=-1,keepdims=True)).transpose(0,2,1)


def collect():
    train,val,test=(load_rows(DATA,s) for s in ("train","calibration","test"))
    gs=groups(test,train,val)
    return val,test,gs


def compare(scores,gs,joint=None):
    positions=np.array([g.positions for g in gs])
    result={"independent":independent(scores[positions]).argmax(-1)}
    if joint is not None:
        result["joint"]=joint.reshape(len(gs),3,3).argmax(-1)
    return result


def summaries(name,size,gs,preds):
    gold=np.array([g.gold for g in gs])
    for scope,mask in (("all",np.ones(len(gs),bool)),("strict",np.array([g.strict for g in gs]))):
        for mode,p in preds.items():
            x=p[mask]
            correct=x==gold[mask]
            yield dict(model=case_id(name,size),scope=scope,mode=mode,posts=len(x),
                       questions=correct.size,accuracy=correct.mean(),all_three=correct.all(axis=1).mean(),
                       support=correct[:,0].mean(),against=correct[:,1].mean(),neutral=correct[:,2].mean(),
                       distinct=(np.sort(x,axis=1)==np.arange(3)).all(axis=1).mean())


def timing(fn,folder,gs,rows,warm,preds):
    # 三问共享三条独立预测。每个计时单位都是完整一条微博的三问。
    index=np.sort(np.random.default_rng(CFG["timing_seed"]).choice(len(gs),CFG["timing_groups"],replace=False))
    for mode in ("independent","joint"):
        dest=folder/f"{mode}.json"
        if dest.exists():
            continue
        def make(sample,data):
            return [g.questions(data) if mode=="joint" else
                    stance_epoch([data[j] for j in g.positions],"fixed",0)[0] for g in sample]
        def forward(batch):
            z=fn([r for triple in batch for r in triple]).float().cpu().numpy().reshape(-1,3,3)
            return (z if mode=="joint" else independent(z)).argmax(-1).ravel()
        cfg=make([gs[i] for i in index],rows)
        prep=make(warm[0],warm[1])
        stats=benchmark.time_predictions(mode,forward,cfg,prep,preds[mode][index].ravel(),folder)
        save_json(dest,dict(indices=index.tolist(),stats=stats))


def evaluate(name,size,folder,level):
    stamp=folder/"evaluation.json"
    if stamp.exists():
        print("已有完整评价",folder.name)
        return
    batch=max(1,(8 if size=="4b" or size is None else 16)//(2**level))
    fn=None if name=="roberta" else predictor(name,size,folder)
    val=load_rows(DATA,"calibration")
    if name in CFG["arms"]:
        temp=calibrate(fn,folder,val,batch)
    test=load_rows(DATA,"test")
    gs=groups(test,load_rows(DATA,"train"),val)
    if name in CFG["arms"]:
        scores=original(fn,folder,"test",test,batch)
        sid=case_id(name,size)
        records=[dict(model=sid,condition=k,temperature=t,
                 **metrics(scores,gold_ids(DATA,test),t,DATA["evaluation"]["ece_bins"]))
                 for k,t in (("raw",1.),("calibrated",temp))]
        write_summary(folder/"stance.csv",pd.DataFrame(records))
    else:
        scores=reference(name,size,test)
    joint=None
    if fn is not None:
        items=[item for g in gs for item in g.questions(test)]
        ids=np.repeat(np.array([g.records for g in gs]),3,axis=0)
        gold=np.array([g.gold for g in gs]).ravel()
        joint=score(fn,items,folder/"joint.npz",ids,gold,batch)
    preds=compare(scores,gs,joint)
    if fn is not None:
        # 预热使用 train 中未参加反转评价的正文，既不更新参数也不拟合温度。
        train=load_rows(DATA,"train")
        warm=groups(train,[],[],formal=False)[:12]
        timing(fn,folder,gs,test,(warm,train),preds)
    save_json(stamp,dict(posts=len(gs),strict=sum(g.strict for g in gs),batch=batch,
              files={p.name:sha256(p) for p in folder.iterdir() if p.is_file() and p.suffix in
                     (".json",".npz",".csv",".safetensors")}))
