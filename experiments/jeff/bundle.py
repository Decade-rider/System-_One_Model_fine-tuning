"""Private AutoDL transport. Local builds use stdlib only. No GPU imports in prepare."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import zipfile

from experiments.qwen4.bundle import digest, modeldir, verify_tar
from .tasks import CFG, MODELS, OUT, ROOT

BUNDLE = ROOT / "jeff-autodl"
ARCHIVES = {"0.8b": "qwen08-base.tar", "4b": "qwen4-base.tar"}
KEV = {"0.8b": "bf75a6a8848ea6960ff2ed108d9ed44c2941174f", "4b": "6cfce5c2fa4b4bd64026336ab649c5ca78857d52"}
REFS = "jeff-references.tar"


def kev_path(size):
    return ROOT / f"results/kev_3090/{size}/formal/batch_256_torch/effective_256_stage_0GiB/seed_0"


def references(hub):
    paths = [ROOT/"results/roberta/seed_0/test.npz", ROOT/"results/roberta/seed_0/run.json",
             ROOT/"results/laya_full/metrics.csv"]
    for method in ("soft_ce", "rlcd"):
        folder = ROOT/f"results/laya_full/{method}/seed_0"
        paths += [folder/"run.json", folder/"test_predictions.parquet"]
        paths += [p for p in (folder/"checkpoint").rglob("*") if p.is_file()]
    for size, repo in KEV.items():
        folder = ROOT/("results/qwen_08b/sft" if size == "0.8b" else "results/qwen_4b/sft")
        paths += [folder/f for f in ("training.json", "test.npz", "adapter.safetensors")]
        paths += [kev_path(size)/f for f in ("checkpoint.pt", "run.json", "finetuned_test_batch256.npz", "metrics.csv")]
        for leaf in ("adapter_model.safetensors", "adapter_config.json", "head.pt"):
            rel = f"models--jaredpalmer--kev-{size}/snapshots/{repo}/{leaf}"
            yield ".cache/hub/"+rel, hub/rel
    for path in sorted(paths):
        yield path.relative_to(ROOT).as_posix(), path


def assets(hub):
    BUNDLE.mkdir(exist_ok=True)
    for size, spec in MODELS.items():
        path = BUNDLE/ARCHIVES[size]
        if size == "4b" and (ROOT/"qwen4-autodl"/path.name).is_file():
            path = ROOT/"qwen4-autodl"/path.name
        if not path.exists():
            tmp = path.with_suffix(".partial")
            with tarfile.open(tmp, "w") as t:
                for f in spec["files"]:
                    t.add((modeldir(hub,spec)/f).resolve(), arcname=f, recursive=False)
            verify_tar(tmp,spec)
            os.replace(tmp,path)
        else:
            verify_tar(path,spec)
        print("Verified",path,path.stat().st_size,flush=True)
    dest = BUNDLE/REFS
    sources = dict(references(hub))
    checks = {name:digest(p) for name,p in sources.items()}
    if not dest.exists():
        with tarfile.open(dest.with_suffix(".partial"), "w") as t:
            for name, path in sources.items():
                t.add(path.resolve(), arcname=name, recursive=False)
        verify_tar(dest.with_suffix(".partial"), {"files":checks})
        os.replace(dest.with_suffix(".partial"),dest)
    else:
        verify_tar(dest, {"files":checks})
    (BUNDLE/"references.json").write_text(json.dumps(checks,sort_keys=True),encoding="utf8")
    print("Verified",dest,dest.stat().st_size)


def code():
    paths = ["configs/jeff.json", CFG["shared_training"], CFG["base_4b_config"], "configs/laya_full.yaml",
             "laya/LICENSE","kev/LICENSE","experiments/roberta/prepare.py",
             "experiments/laya_full/common.py", "experiments/laya_full/evaluate.py",
             "experiments/kev_full/run.py","experiments/inference_efficiency/benchmark.py",
             "experiments/qwen/engine.py","experiments/qwen/train.py","experiments/qwen4/bundle.py"]
    for folder in ["experiments/jeff", "laya/laya", "kev/kev"]:
        paths += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT/folder).rglob("*"))
                  if p.suffix in (".py",".sh",".md") and p.is_file()]
    paths += [f"data/c_stance_subtaskA_{s}.jsonl" for s in ("train","calibration","test")]
    dest = BUNDLE/"jeff-3090.zip"
    tmp = dest.with_suffix(".partial")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED) as z:
        checks = {}
        for name in paths+["references.json"]:
            raw = ((BUNDLE if name=="references.json" else ROOT)/name).read_bytes()
            if name.endswith(".sh"):
                raw=raw.replace(b"\r\n",b"\n")
            z.writestr("jeff-3090/"+name,raw)
            checks[name]=hashlib.sha256(raw).hexdigest()
        z.writestr("jeff-3090/files.json",json.dumps(checks,sort_keys=True))
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise ValueError("ZIP verification failed")
    os.replace(tmp,dest)
    print(dest,dest.stat().st_size)


def verify_files():
    for name,expected in json.loads((ROOT/"files.json").read_text()).items():
        if digest(ROOT/name)!=expected:
            raise ValueError(f"Bundle file changed: {name}")


def install(archive, folder, checks):
    missing = set()
    for f,h in checks.items():
        if not (folder/f).is_file():
            missing.add(f)
        elif digest(folder/f)!=h:
            raise ValueError(f"Existing file differs, refusing to replace: {folder/f}")
    if missing:
        if not archive.is_file():
            raise FileNotFoundError(f"Upload {archive} and rerun prepare")
        with tarfile.open(archive,"r|") as tar:
            for item in tar:
                if item.name not in checks or not item.isfile():
                    raise ValueError(item.name)
                if item.name not in missing:
                    continue
                path = folder/item.name
                path.parent.mkdir(parents=True,exist_ok=True)
                tmp = path.with_name(path.name+".partial")
                with tar.extractfile(item) as src, tmp.open("wb") as out:
                    shutil.copyfileobj(src,out,4*1024*1024)
                if digest(tmp)!=checks[item.name]:
                    raise ValueError(item.name)
                os.replace(tmp,path)
                missing.remove(item.name)
    if missing:
        raise ValueError(f"Incomplete archive: {missing}")


def prepare(hub):
    import yaml
    from .tasks import groups
    verify_files()
    split = yaml.safe_load((ROOT/"configs/laya_full.yaml").read_text(encoding="utf8"))["splits"]
    rows = {}
    for key,info in split.items():
        raw = (ROOT/info["path"]).read_bytes().replace(b"\r\n",b"\n")
        if hashlib.sha256(raw).hexdigest()!=info["sha256"]:
            raise ValueError(key)
        rows[key]=[json.loads(x) for x in raw.splitlines()]
        if len(rows[key])!=info["count"]:
            raise ValueError(key)
    gs = groups(rows["test"],rows["train"],rows["calibration"])
    print("Stance", [len(r) for r in rows.values()], "groups",len(gs),"strict",sum(g.strict for g in gs))
    del rows
    for size,spec in MODELS.items():
        files = {n:h for n,h in spec["files"].items() if n!="LICENSE"}
        dest = modeldir(hub,spec)
        for prior in ("qwen4-3090/.cache/hub","kev-3090-cache/hub","kev-3090/.cache/hub"):
            src = modeldir(ROOT.parent/prior,spec)
            if not dest.exists() and all((src/f).is_file() for f in files):
                dest.mkdir(parents=True)
                for f in files:
                    try:
                        os.link((src/f).resolve(),dest/f)
                    except OSError:
                        (dest/f).symlink_to((src/f).resolve())
        install(ROOT.parent/ARCHIVES[size],dest,spec["files"] if (ROOT.parent/ARCHIVES[size]).exists() else files)
        print("Ready",spec["repo"],spec["revision"],flush=True)
    install(ROOT.parent/REFS,ROOT,json.loads((ROOT/"references.json").read_text()))
    print("Reference weights and predictions verified")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["assets","code","prepare","check"])
    p.add_argument("--hub",type=Path,default=os.environ.get("HF_HUB_CACHE",str(Path(os.getenv("HF_HOME", Path.home()/".cache/huggingface")) / "hub")))
    args=p.parse_args()
    if args.action=="assets":
        assets(args.hub)
    elif args.action=="code":
        code()
    elif args.action=="prepare":
        prepare(args.hub)
    else:
        verify_files()
