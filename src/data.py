"""Download small, disjoint slices via the Hugging Face dataset viewer."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SOURCE = "abisee/cnn_dailymail"
CONFIG = "3.0.0"
SPLITS = ("train", "validation", "test")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(split):
    path = DATA / f"{split}.jsonl"
    meta = json.loads((DATA / "manifest.json").read_text())
    if digest(path) != meta["splits"][split]["sha256"]:
        raise ValueError(f"{split} has changed since preparation")
    return [json.loads(line) for line in path.read_text().splitlines()]


def fetch(split, offset, length):
    query = urlencode(dict(dataset=SOURCE, config=CONFIG, split=split,
                            offset=offset, length=length))
    for attempt in range(4):
        try:
            with urlopen("https://datasets-server.huggingface.co/rows?" + query,
                         timeout=45) as response:
                rows = json.load(response)["rows"]
            if len(rows) != length or any(x["truncated_cells"] for x in rows):
                raise ValueError("Incomplete source rows")
            return [x["row"] for x in rows]
        except (OSError, ValueError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def prepare(sizes):
    DATA.mkdir(exist_ok=True)
    seen = set()
    meta = dict(dataset=SOURCE, config=CONFIG, sampling="first N unique rows of each official split",
                splits={})
    for split, size in zip(SPLITS, sizes, strict=True):
        if size < 1:
            raise ValueError("Every split needs at least one row")
        rows = []
        offset = 0
        while len(rows) < size:
            for row in fetch(split, offset, min(50, size-len(rows))):
                offset += 1
                if not all(row[k].strip() for k in ("article", "highlights", "id")):
                    raise ValueError("Missing article, summary or identifier")
                key = " ".join(row["article"].lower().split())
                if key in seen or row["id"] in seen:
                    continue
                seen.update((row["id"], key))
                rows.append(row)
        path = DATA / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        stats = dict(count=size, duplicates_skipped=offset-size, sha256=digest(path))
        for field in ("article", "highlights"):
            stats[field+"_mean_words"] = round(sum(len(r[field].split()) for r in rows)/size, 1)
        meta["splits"][split] = stats
        print(split, stats, flush=True)
    (DATA / "manifest.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", nargs=3, type=int, default=[128, 24, 32])
    prepare(p.parse_args().sizes)

