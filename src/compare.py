"""Build matched comparisons and an editable local factuality review."""
import argparse
import csv
import json

from .data import read, digest, DATA
from .evaluate import METRICS, RESULTS


def paired_results(original, adapted):
    """Count wins, ties and losses for LoRA on the same articles."""
    for metric in METRICS:
        delta = [b[metric] - a[metric] for a, b in zip(original, adapted, strict=True)]
        yield metric, sum(x > 0 for x in delta), delta.count(0), sum(x < 0 for x in delta)


def compare(split, size, steps):
    rows = read(split)[:size]
    identifiers = [r["id"] for r in rows]
    if len(identifiers) != size:
        raise ValueError("Not enough articles")
    methods = ["lead3", "t5-base-weights", f"t5-lora-{steps}"]
    runs = []
    for name in methods:
        record = json.loads((RESULTS/f"{name}-{split}-{size}.json").read_text())
        if (record["data_sha256"] != digest(DATA/f"{split}.jsonl") or
                identifiers != [r["id"] for r in record["records"]]):
            raise ValueError("Different articles in evaluation")
        runs.append(record)
    for k in ("revision", "max_input", "max_output", "beams", "repeat_ngram"):
        if runs[1]["config"][k] != runs[2]["config"][k]:
            raise ValueError(f"T5 configurations differ on {k}")
    label = f"{split}-{size}-{steps}steps"
    with (RESULTS/f"scores-{label}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "articles", "ROUGE-1", "ROUGE-2", "ROUGE-L", "mean_words"])
        for run in runs:
            scores = [round(100*run["means"][k], 2) for k in METRICS]
            writer.writerow([run["method"], size, *scores, round(run["means"]["words"], 1)])
            print(run["method"], *scores)
    for baseline in runs[:2]:
        print("LoRA vs", baseline["method"], "(wins, ties, losses)")
        for item in paired_results(baseline["records"], runs[2]["records"]):
            print(*item)
    review = RESULTS/f"review-{label}.csv"
    if review.exists():
        print("Existing review preserved. Check predictions before reusing labels.")
        return
    with review.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["article_id", "method", "article", "reference", "prediction",
                         "potential_mismatches", "verdict", "evidence"])
        for i, row in enumerate(rows):
            for run in runs[1:]:
                rec = run["records"][i]
                writer.writerow([row["id"], run["method"], row["article"], row["highlights"],
                                 rec["prediction"], json.dumps(rec["review"]), "", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    compare(args.split, args.limit, args.steps)
