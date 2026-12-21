"""Lead-3 and article-level ROUGE F1 without stemming."""
import argparse
from collections import Counter
import json
import re
from statistics import mean

from .data import ROOT, read, digest, DATA

RESULTS = ROOT / "results"
METRICS = ("rouge1", "rouge2", "rougeL")


def lead3(text):
    text = " ".join(text.split())
    parts = re.split(r'(?<=[.!?])\s+', text)
    sentences = []
    for part in parts:
        if sentences and re.search(r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|U\.S|U\.K)\.$", sentences[-1]):
            sentences[-1] += " " + part
        else:
            sentences.append(part)
        if len(sentences) == 4:
            break
    return " ".join(sentences[:3])


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def rouge(prediction, reference):
    a, b = tokens(prediction), tokens(reference)
    scores = {}
    for n in (1, 2):
        def counts(words):
            return Counter(tuple(words[i:i+n]) for i in range(len(words)-n+1))
        x, y = counts(a), counts(b)
        overlap = sum((x & y).values())
        scores[f"rouge{n}"] = 2*overlap / max(1, x.total()+y.total())
    # Longest common subsequence with a single previous row.
    prev = [0]*(len(b)+1)
    for word in a:
        curr = [0]
        for j, other in enumerate(b):
            curr.append(prev[j]+1 if word == other else max(prev[j+1], curr[-1]))
        prev = curr
    scores["rougeL"] = 2*prev[-1] / max(1, len(a)+len(b))
    return scores


def flags(source, generated):
    """Numbers and capitalized phrases for human review, never a factuality verdict."""
    def numbers(s):
        return set(re.findall(r"\b\d+(?:[.,]\d+)*\b", s))
    candidates = set(re.findall(r"\b[A-Z][a-z]+(?: [A-Z][a-z]+)+\b", generated))
    return {"numbers": sorted(numbers(generated)-numbers(source)),
            "names": sorted(c for c in candidates if c.casefold() not in source.casefold())}


def evaluate(name, rows, predict, split, config):
    records = []
    for row in rows:
        summary = predict(row["article"])
        records.append(dict(id=row["id"], prediction=summary,
                            words=len(summary.split()), review=flags(row["article"], summary),
                            **rouge(summary, row["highlights"])))
    stats = {k: mean(r[k] for r in records) for k in (*METRICS, "words")}
    output = dict(method=name, split=split, count=len(rows), means=stats, config=config,
                  data_sha256=digest(DATA / f"{split}.jsonl"), records=records)
    RESULTS.mkdir(exist_ok=True)
    file = RESULTS / f"{name}-{split}-{len(rows)}.json"
    file.write_text(json.dumps(output, indent=2))
    print(file.name, stats, flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    evaluate("lead3", read(args.split)[:args.limit], lead3, args.split, {})
