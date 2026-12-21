"""Evaluate the validation-selected model and capture a compact, local audit."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from src.data import read
from src.evaluate import RESULTS as r
from src.compare import compare, paired_results
from src.figure import chart

def get(method, split="validation", size=24):
    return json.loads((r/f"{method}-{split}-{size}.json").read_text())

def run(*args):
    subprocess.run([sys.executable, "-u", "-m", *map(str,args)], check=True)

def choose():
    values = {k:get(f"t5-lora-{k}")["means"]["rougeL"] for k in (32,128)}
    steps = max(values, key=values.get)
    print("Selected updates",steps, values,flush=True)
    return steps

if __name__=="__main__":
    steps = choose()
    name = f"t5-lora-{steps}"
    test_args = ["--split","test","--limit",32]
    if "--collect" not in sys.argv:
        run("src.evaluate",*test_args)
        run("src.model",*test_args)
        run("src.model","--adapter",name,*test_args)
    compare("test",32,steps)
    chart("test",32,steps)
    methods = ["lead3","t5-base-weights",name]
    runs = [get(m,"test",32) for m in methods]
    summary = dict(chosen=steps, validation={m:get(m)["means"] for m in ["lead3","t5-base-weights","t5-lora-32","t5-lora-128"]},
                   test={m:t["means"] for m,t in zip(methods,runs)},
                   paired={a["method"]:list(paired_results(a["records"],runs[-1]["records"])) for a in runs[:2]},
                   training={k:json.loads(Path(f"models/t5-lora-{k}/run.json").read_text()) for k in (32,128)})
    (r/"summary.json").write_text(json.dumps(summary,indent=2))
    with tarfile.open(r/"audit.tar.gz","w:gz") as f:
        for path in [Path("data/test.jsonl"),Path("data/manifest.json"), r/"summary.json",Path("kernel-lock.txt"),Path("requirements.txt"),*r.glob("*-test-32.json"),*r.glob("scores-test*"),*r.glob("scores-validation-24*"),*r.glob("*-validation-24.json")]:
            f.add(path,arcname=path.name)
    print("Audit ready",flush=True)

