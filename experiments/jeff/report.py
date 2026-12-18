"""从原始分数重算反转任务。比较单位始终为同一组微博，三问不拆成三个独立观测。"""
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

from .evaluation import (cases, case_id, collect, compare, summaries, reference, sha256, OUT, ROOT,
                         read_json, gold_ids, DATA, metrics, write_summary, CFG, final_hash)
from .bundle import BUNDLE


def load_scores(base, name, size, gs, val, test):
    folder=base/case_id(name,size)
    stamp=read_json(folder/"evaluation.json")
    if (stamp["posts"],stamp["strict"])!=(len(gs),sum(g.strict for g in gs)):
        raise ValueError("组数不符")
    for leaf,digest in stamp["files"].items():
        if Path(leaf).name!=leaf or sha256(folder/leaf)!=digest:
            raise ValueError(f"{folder}/{leaf} 校验失败")
    stance=[]
    if name in CFG["arms"]:
        final_hash(folder)
        info=read_json(folder/"temperature.json")
        if info["items"]!=len(val) or info["sha256"]!=sha256(folder/"calibration.npz"):
            raise ValueError("校准记录异常")
        for split,rows in (("calibration",val),("test",test)):
            with np.load(folder/f"{split}.npz",allow_pickle=False) as z:
                scores=z["scores"]
                if (scores.shape!=(len(rows),3) or not np.isfinite(scores).all() or
                    z["ids"].tolist()!=[r["meta"]["source_record"] for r in rows] or
                    not np.array_equal(z["gold"],gold_ids(DATA,rows))):
                    raise ValueError(f"{folder}/{split} 未对齐")
        for k,t in (("raw",1.),("calibrated",info["temperature"])):
            stance.append(dict(model=folder.name,condition=k,temperature=t,
                **metrics(scores,gold_ids(DATA,test),t,DATA["evaluation"]["ece_bins"])))
    else:
        scores=reference(name,size,test)
    joint=None
    if name!="roberta":
        with np.load(folder/"joint.npz",allow_pickle=False) as z:
            joint=z["scores"]
            if (joint.shape!=(len(gs)*3,3) or not np.isfinite(joint).all() or
                not np.array_equal(z["gold"],np.array([g.gold for g in gs]).ravel()) or
                not np.array_equal(z["ids"],np.repeat([g.records for g in gs],3,axis=0))):
                raise ValueError(f"{folder} 反转题映射错误")
    return stance,compare(scores,gs,joint)


def paired(preds,gs):
    truth=np.array([g.gold for g in gs])
    pairs=[((key,"joint"),(key,"independent")) for key,mode in preds if mode=="joint"]
    for size in ("0.8b","4b"):
        for mode in ("joint","independent"):
            pairs.append(((case_id("shuffled",size),mode),(case_id("fixed",size),mode)))
    for a,b in pairs:
        x,y=preds[a]==truth,preds[b]==truth
        for scope,mask in (("all",np.ones(len(gs),bool)),("strict",np.array([g.strict for g in gs]))):
            diff=x[mask].mean(1)-y[mask].mean(1)
            yield dict(scope=scope,left="/".join(a),right="/".join(b),posts=len(diff),
                       delta_accuracy=diff.mean(),posts_left_better=(diff>0).sum(),
                       posts_tied=(diff==0).sum(),posts_right_better=(diff<0).sum())


def laya_unclipped(gs, test):
    """Laya build_head 将每条描述截为 48 tokens。以相同无截断集合补充比较所有模型。"""
    from transformers import AutoTokenizer
    from laya.common import encode_text
    from .tasks import target
    tok=AutoTokenizer.from_pretrained(ROOT/"results/laya_full/soft_ce/seed_0/checkpoint/tokenizer",
                                      local_files_only=True)
    def length(row):
        text=" "+target(row).replace(tok.mask_token," ")
        return len(encode_text(tok,text,add_special_tokens=False)["input_ids"])
    return np.array([max(length(test[j]) for j in g.positions)<=48 for g in gs])


def report(base,verify=False):
    val,test,gs=collect()
    no_clip=laya_unclipped(gs,test)
    raw,dynamic,speed,preds=[],[],[],{}
    for name,size in cases():
        key=case_id(name,size)
        stance,result=load_scores(base,name,size,gs,val,test)
        raw.extend(stance)
        dynamic.extend(summaries(name,size,gs,result))
        for row in summaries(name,size,[g for g,use in zip(gs,no_clip) if use],
                             {k:v[no_clip] for k,v in result.items()}):
            if row["scope"]=="all":
                dynamic.append(dict(row,scope="no_laya_option_clip"))
        for mode,p in result.items():
            preds[key,mode]=p
            if name!="roberta":
                timing=read_json(base/key/f"{mode}.json")
                for batch,stats in timing["stats"].items():
                    speed.append(dict(model=key,mode=mode,batch_posts=int(batch),posts_s=stats["pairs_s"],
                        questions_s=3*stats["pairs_s"],p50_batch_ms=stats["p50_ms"],p95_batch_ms=stats["p95_ms"],
                        peak_gib=stats["peak_gib"],agreement=stats["agreement"]))
    for size in ("0.8b","4b"):
        arms=[read_json(base/case_id(a,size)/"training.json") for a in CFG["arms"]]
        if (arms[0]["stats"]!=arms[1]["stats"] or arms[0]["stats"]!=sha256(base/f"{size}-stats.safetensors")
                or arms[0]["trainable"]!=arms[1]["trainable"]):
            raise ValueError(f"{size} 两组训练条件不匹配")
    mapping=[dict(post_index=i,A=g.records[0],B=g.records[1],C=g.records[2],strict=g.strict,
                  laya_option_clip=not no_clip[i],
                  **{y:"ABC"[g.gold[j]] for j,y in enumerate(("支持","反对","中立"))}) for i,g in enumerate(gs)]
    for key,rows in [("stance",raw),("dynamic",dynamic),("paired",list(paired(preds,gs))),
                     ("efficiency",speed),("group_map",mapping)]:
        frame=pd.DataFrame(rows)
        path=base/f"{key}.csv"
        if verify:
            pd.testing.assert_frame_equal(pd.read_csv(path),frame,check_dtype=False,atol=1e-9,rtol=1e-8)
        else:
            write_summary(path,frame)
    print(pd.DataFrame(dynamic).round(4).to_string(index=False))
    print("Verified",base)


def export():
    report(OUT)
    path=ROOT/"jeff-results.zip"
    temp=path.with_suffix(".partial")
    with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(OUT.rglob("*")):
            if p.is_file() and p.suffix in (".npz",".csv",".safetensors",".json",".txt"):
                z.write(p,p.relative_to(ROOT).as_posix())
        for p in (ROOT/"queue.log",ROOT/".autodl-env/packages.txt",ROOT/"files.json",ROOT/"references.json"):
            if p.is_file():
                z.write(p,"results/jeff/"+p.name)
    with zipfile.ZipFile(temp) as z:
        if z.testzip() is not None:
            raise ValueError("结果包 CRC 异常")
    temp.replace(path)
    print("COMPLETED:",path,path.stat().st_size)


def receive():
    from tempfile import TemporaryDirectory
    import shutil
    archive=ROOT/"jeff-results.zip"
    if not archive.exists() and OUT.exists():
        return report(OUT,verify=True)
    OUT.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUT.parent) as temp,zipfile.ZipFile(archive) as z:
        folder=Path(temp)/"results/jeff"
        for member in z.infolist():
            p=(Path(temp)/member.filename).resolve()
            if (not p.is_relative_to(folder) or p.suffix not in
                    {".npz",".csv",".safetensors",".json",".txt",".log"} or p.exists()):
                raise ValueError(member.filename)
            p.parent.mkdir(parents=True,exist_ok=True)
            with z.open(member) as src,p.open("xb") as dest:
                shutil.copyfileobj(src,dest)
        with zipfile.ZipFile(BUNDLE/"jeff-3090.zip") as code:
            if code.read("jeff-3090/files.json")!=(folder/"files.json").read_bytes():
                raise ValueError("与本机上传包版本不符")
        report(folder,verify=True)
        if OUT.exists():
            for p in folder.rglob("*"):
                if p.is_file() and (not (OUT/p.relative_to(folder)).is_file() or
                                    sha256(p)!=sha256(OUT/p.relative_to(folder))):
                    raise FileExistsError(f"本地已有不同结果 {OUT}")
        else:
            folder.rename(OUT)
    print("已校验并导入",OUT)
