"""Reproducible CPU pilot. All model files stay inside the project."""
import argparse
import hashlib
import json
import os
import random
import resource
import time
from urllib.request import urlretrieve

from .data import ROOT, DATA, digest, read
from .evaluate import RESULTS, evaluate

BASE = ROOT / "models/t5-small"
REV = "df1b051c49625cf57a3d0d8d3863ed4d13564fe4"
WEIGHTS = "bd944e5f1b3ad9b70dd9d00010a517059e19265671076b8b0a4a58d9491842bc"


def download():
    BASE.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "generation_config.json", "tokenizer.json",
                 "tokenizer_config.json", "model.safetensors"):
        path = BASE / name
        if not path.exists():
            temp = path.with_suffix(".tmp")
            urlretrieve(f"https://huggingface.co/google-t5/t5-small/resolve/{REV}/{name}", temp)
            temp.replace(path)
    with (BASE / "model.safetensors").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHTS:
            raise ValueError("Unexpected T5-small weights")


def run(args):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    from peft import get_peft_model, LoraConfig, PeftModel

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE, local_files_only=True,
                                                  attn_implementation="eager")
    print("Loaded T5-small", torch.__version__, flush=True)
    settings = dict(revision=REV, max_input=args.source, max_output=args.target,
                    beams=1, repeat_ngram=3, threads=args.threads, seed=args.seed)
    def encode(text):
        return tokenizer("summarize: " + text, truncation=True, max_length=args.source,
                         return_tensors="pt")

    @torch.inference_mode()
    def predict(text):
        ids = model.generate(**encode(text), max_new_tokens=args.target,
                             num_beams=1, do_sample=False, no_repeat_ngram_size=3)
        return tokenizer.decode(ids[0], skip_special_tokens=True)

    def score(name):
        model.eval()
        start = time.monotonic()
        evaluate(name, read(args.split)[:args.limit], predict, args.split, settings.copy())
        print("Evaluation seconds", round(time.monotonic()-start, 2), flush=True)

    if args.adapter:
        path = ROOT / "models" / args.adapter
        settings["training"] = json.loads((path/"run.json").read_text())
        model = PeftModel.from_pretrained(model, path, is_trainable=False)
        score(args.adapter)
        return
    if not args.skip_base:
        score("t5-base-weights")
    if not args.steps:
        return
    train = read("train")
    if not 0 < args.steps <= len(train):
        raise ValueError("Choose 1 to train_size steps for this one-pass pilot")
    random.Random(args.seed).shuffle(train)
    model = get_peft_model(model, LoraConfig(task_type="SEQ_2_SEQ_LM", r=8,
                           lora_alpha=16, lora_dropout=0.05, target_modules=["q", "v"]))
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.lr, weight_decay=0.01)
    model.train()
    losses = []
    start = time.monotonic()
    for i, row in enumerate(train[:args.steps], 1):
        optimizer.zero_grad(set_to_none=True)
        labels = tokenizer(text_target=row["highlights"], truncation=True,
                           max_length=args.target, return_tensors="pt").input_ids
        loss = model(**encode(row["article"]), labels=labels, use_cache=False).loss
        if not torch.isfinite(loss):
            raise ArithmeticError("Non-finite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
        print(i, "loss", round(loss.item(), 4), "seconds", round(time.monotonic()-start, 2),
              flush=True)
    run = dict(**settings, steps=args.steps, batch=1, optimizer="AdamW", lr=args.lr,
               rank=8, alpha=16, dropout=0.05, train_sha256=digest(DATA/"train.jsonl"),
               trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
               losses=losses, seconds=time.monotonic()-start,
               peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    name = f"t5-lora-{args.steps}"
    path = ROOT / "models" / name
    model.save_pretrained(path, safe_serialization=True)
    (path/"run.json").write_text(json.dumps(run, indent=2))
    settings["training"] = run
    score(name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--limit", type=int, default=4)
    p.add_argument("--source", type=int, default=256)
    p.add_argument("--target", type=int, default=48)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.0005)
    p.add_argument("--skip-base", action="store_true")
    p.add_argument("--adapter", choices=[d.name for d in BASE.parent.glob("t5-lora-*")])
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    if args.download:
        download()
    else:
        run(args)
