"""Build and check the private AutoDL bundle. Model I/O is streaming, without torch."""
import argparse
import hashlib
import json
import os
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CFG = json.loads((ROOT/"configs/qwen_4b.json").read_text(encoding="utf8"))
BUNDLE = ROOT/"qwen4-autodl"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def modeldir(hub, spec):
    return hub/("models--"+spec["repo"].replace("/", "--"))/"snapshots"/spec["revision"]


def check_model(path, spec):
    for name, expected in spec["files"].items():
        if digest(path/name) != expected:
            raise ValueError(f"SHA-256 mismatch: {path/name}")
    index = json.loads((path/"model.safetensors.index.json").read_text(encoding="utf8"))
    if set(index["weight_map"].values()) != {n for n in spec["files"] if n.endswith(".safetensors")}:
        raise ValueError("Shard list mismatch")


def models(hub):
    BUNDLE.mkdir(exist_ok=True)
    for kind, spec in CFG["models"].items():
        source = modeldir(hub,spec)
        dest = BUNDLE/f"qwen4-{kind}.tar"
        if not dest.exists():
            temp = dest.with_suffix(".partial")
            with tarfile.open(temp,"w") as tar:
                for name in spec["files"]:
                    tar.add((source/name).resolve(),arcname=name,recursive=False)
            verify_tar(temp,spec)
            temp.rename(dest)
        else:
            verify_tar(dest,spec)
        print("Verified", dest.name, dest.stat().st_size,flush=True)


def verify_tar(path,spec):
    with tarfile.open(path,"r|") as tar:
        seen=set()
        for item in tar:
            if not item.isfile() or item.name not in spec["files"] or item.name in seen:
                raise ValueError(item.name)
            h=hashlib.sha256()
            with tar.extractfile(item) as f:
                for block in iter(lambda:f.read(4*1024*1024),b""):
                    h.update(block)
            if h.hexdigest()!=spec["files"][item.name]:
                raise ValueError(f"Corrupt file {item.name}")
            seen.add(item.name)
        if seen!=set(spec["files"]):
            raise ValueError(f"Incomplete bundle {path}")


def code():
    paths = ["configs/laya_full.yaml",CFG["shared"],"configs/qwen_4b.json","laya/LICENSE",
             "experiments/roberta/prepare.py","experiments/inference_efficiency/benchmark.py",
             "experiments/laya_full/common.py","experiments/laya_full/evaluate.py",
             "results/inference_efficiency/sample256/test_indices.txt"]
    paths += [f"data/c_stance_subtaskA_{s}.jsonl" for s in ("train","calibration","test")]
    for folder in ["laya/laya","experiments/qwen","experiments/qwen4"]:
        paths += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT/folder).rglob("*"))
                  if p.suffix in (".py",".sh",".md") and p.is_file()]
    BUNDLE.mkdir(exist_ok=True)
    dest=BUNDLE/"qwen4-3090.zip"
    with zipfile.ZipFile(dest.with_suffix(".partial"),"w",compression=zipfile.ZIP_DEFLATED) as z:
        checks={}
        for name in paths:
            raw=(ROOT/name).read_bytes()
            if name.endswith(".sh"):
                raw=raw.replace(b"\r\n",b"\n")
            z.writestr("qwen4-3090/"+name,raw)
            checks[name]=hashlib.sha256(raw).hexdigest()
        z.writestr("qwen4-3090/files.json",json.dumps(checks,sort_keys=True))
    with zipfile.ZipFile(dest.with_suffix(".partial")) as z:
        if z.testzip() is not None:
            raise ValueError("Failed ZIP verification")
    os.replace(dest.with_suffix(".partial"),dest)
    print("Verified",dest,len(paths),dest.stat().st_size)


def prepare(hub):
    import yaml
    for name,expected in json.loads((ROOT/"files.json").read_text()).items():
        if digest(ROOT/name)!=expected:
            raise ValueError(f"Unexpected bundle file {name}")
    data=yaml.safe_load((ROOT/"configs/laya_full.yaml").read_text(encoding="utf8"))
    for split,s in data["splits"].items():
        h=hashlib.sha256()
        n=0
        with (ROOT/s["path"]).open("rb") as f:
            for line in f:
                n+=1
                h.update(line.replace(b"\r\n",b"\n"))
        if n!=s["count"] or h.hexdigest()!=s["sha256"]:
            raise ValueError(split)
        print("Verified",split,n)
    for kind,spec in CFG["models"].items():
        dest=modeldir(hub,spec)
        if not dest.exists():
            # The previous Kev run may already have the exact Base revision.
            roots = [ROOT.parent/"kev-3090-cache/hub", ROOT.parent/"kev-3090/.cache/hub"]
            for root in roots:
                prior=modeldir(root,spec)
                if prior.is_dir() and all((prior/f).is_file() for f in spec["files"] if f!="LICENSE"):
                    dest.mkdir(parents=True,exist_ok=True)
                    for f in spec["files"]:
                        if f!="LICENSE":
                            (dest/f).symlink_to((prior/f).resolve())
                    break
        required={f for f in spec["files"] if f!="LICENSE"}
        if not all((dest/f).is_file() for f in required):
            archive=ROOT.parent/f"qwen4-{kind}.tar"
            if not archive.is_file():
                raise FileNotFoundError(f"Upload {archive} and rerun prepare")
            dest.mkdir(parents=True,exist_ok=True)
            with tarfile.open(archive,"r|") as tar:
                for item in tar:
                    if item.name not in spec["files"] or not item.isfile():
                        raise ValueError(item.name)
                    path=dest/item.name
                    if path.is_file() and digest(path)==spec["files"][item.name]:
                        continue
                    tmp=path.with_suffix(path.suffix+".partial")
                    with tar.extractfile(item) as src,tmp.open("wb") as out:
                        for block in iter(lambda:src.read(4*1024*1024),b""):
                            out.write(block)
                    if digest(tmp)!=spec["files"][item.name]:
                        raise ValueError(item.name)
                    os.replace(tmp,path)
        check_model(dest,dict(spec,files={k:v for k,v in spec["files"].items() if k!="LICENSE"}))
        print("Ready",spec["repo"],spec["revision"],flush=True)


def export():
    out=ROOT/"results/qwen_4b"
    needed=["run.json","metrics.csv","sft/adapter.safetensors","sft/training.json",
            "sft/generation_check.json","speed_3090/efficiency.csv"]
    needed += [f"{k}/{f}" for k in ("sft","chat") for f in ("test.npz","calibration.npz","calibration.json")]
    needed += [f"speed_3090/{m}{ext}" for m in ("generate","logits","sft") for ext in (".json","_timings.csv")]
    if digest(out/"sft/adapter.safetensors")!=json.loads((out/"sft/training.json").read_text())["sha256"]:
        raise ValueError("Final adapter hash mismatch")
    dest=ROOT/"qwen4-results.zip"
    tmp=dest.with_suffix(".partial")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for f in needed:
            z.write(out/f,"results/qwen_4b/"+f)
        for f in ("queue.log","runtime-level.txt",".autodl-env/packages.txt"):
            if (ROOT/f).is_file():
                z.write(ROOT/f,"results/qwen_4b/"+Path(f).name)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise ValueError("Result package verification failed")
    os.replace(tmp,dest)
    print(dest,dest.stat().st_size)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["models","code","prepare","export"])
    parser.add_argument("--hub",type=Path,default=os.environ.get("HF_HUB_CACHE",str(Path(os.getenv("HF_HOME", Path.home()/".cache/huggingface")) / "hub")))
    args=parser.parse_args()
    if args.action=="code":
        code()
    elif args.action=="models":
        models(args.hub)
    elif args.action=="export":
        export()
    else:
        prepare(args.hub)
