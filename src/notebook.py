"""Build a self-contained source notebook from the tested repository files."""
import json
from pathlib import Path
from .data import ROOT


def build():
    cells = []

    def add(source, code=False):
        cell = dict(cell_type="code" if code else "markdown", source=source.strip().splitlines(True),
                    metadata={}, id=f"section-{len(cells):02d}")
        if code:
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add("""# Text Summarization · Topic 20
Deep Learning · 2026–2027

How does adapting T5-small with LoRA change its summaries compared with the original weights and Lead-3?

This CPU notebook reproduces a small training, validation and held-out test experiment. It embeds the project source and uses a fresh directory, so an earlier run stays intact. The data and model downloads require internet access. Use a Python 3.14 Linux x86-64 kernel with the project's pinned CPU environment. See the installation cell if packages are missing.
""")
    add("""from pathlib import Path
import tempfile, subprocess, sys, json, os
project = Path(tempfile.mkdtemp(prefix="DL-run-", dir=Path.cwd()))
(project / "src").mkdir()
print("Created a fresh experiment directory.")

def run(*args):
    command = [sys.executable, "-m", *map(str, args)]
    report = subprocess.run(command, cwd=project, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if report.returncode:
        print(report.stdout[-2000:])
        report.check_returncode()
    print(*report.stdout.splitlines()[-4:], sep=chr(10))
""", True)
    add("## 1. Environment\nUse Python 3.14 on Linux x86-64 with an IPython kernel. The setup commands are commented out for an existing project environment. On a fresh kernel, uncomment both pip calls before executing the remaining cells.")
    add("pins = " + repr((ROOT / "requirements.txt").read_text()) + """
(project / "requirements.txt").write_text(pins)
# run("pip", "install", "--no-deps", "--index-url", "https://download.pytorch.org/whl/cpu", "torch==2.9.1+cpu")
# run("pip", "install", "-r", project / "requirements.txt")
print("Python", sys.version.split()[0])""", True)
    add("""## 2. Source code
Each cell saves one module. The experiment uses the [CNN/DailyMail dataset](https://huggingface.co/datasets/abisee/cnn_dailymail), [T5-small](https://huggingface.co/google-t5/t5-small) and [LoRA](https://arxiv.org/abs/2106.09685). The [Hugging Face tutorial](https://huggingface.co/docs/transformers/tasks/summarization) describes the sequence-to-sequence setup. The training loop, data checks, evaluation and comparison below are specific to this experiment.""")
    for name in ("__init__", "data", "evaluate", "model", "compare", "figure"):
        source = (ROOT / f"src/{name}.py").read_text()
        assert "'''" not in source
        add(f"(project / 'src/{name}.py').write_text(r'''" + source + "''', encoding='utf-8')", True)
    add("""## 3. Prepare the articles
Take the first unique articles from each official split. Keep the 32 test examples separate. This convenience sample is too small to represent the entire dataset.""")
    add("""run("src.data", "--sizes", 128, 24, 32)
manifest = json.loads((project / "data/manifest.json").read_text())
hashes = dict(train="f88896094b1c1bd3cb5c575f9858f067d89cdde9e0955ca90b12d6a8a4fbf4e5",
              validation="18bc1c0d8cf1013a3063c61588c3ec9328345a74c0e5b9775c81c1ecea219ab4",
              test="36e2153ed9969f38edf49226fcb88ce12de52de0086afcbab4f6daafa4c7a388")
for key, value in hashes.items():
    assert manifest["splits"][key]["sha256"] == value, f"Source changed for {key}"
results = project / "results"
run("src.model", "--download")""", True)
    add("""## 4. Train and compare on validation
Lead-3 copies the opening sentences. T5-small reads up to 256 tokens including the task prefix and generates up to 48 new tokens. LoRA adapts query and value projections using one article per update. Each run starts from the same pretrained weights. Use the same seed and order, and compare the 32 and 128 update runs on the same validation rows. Select the higher mean ROUGE-L, preferring 32 on an exact tie. Do not select settings on the test set.""")
    add("""run("src.evaluate", "--limit", 24)
run("src.model", "--steps", 32, "--limit", 24)
run("src.compare", "--steps", 32, "--limit", 24)""", True)
    add("""run("src.model", "--steps", 128, "--limit", 24, "--skip-base")
run("src.compare", "--steps", 128, "--limit", 24)
def scores(method, split, size):
    return json.loads((results / f"{method}-{split}-{size}.json").read_text())["means"]
validation = {n:scores(f"t5-lora-{n}", "validation", 24)["rougeL"] for n in (32, 128)}
steps = max(validation, key=validation.get)
print("Validation ROUGE-L", validation)
print("Chosen updates", steps)""", True)
    add("""## 5. Evaluate the held-out articles
Reload the selected adapter without changing any weights. Evaluate each method on all 32 test examples with the original decoding settings. The score is mean article-level F1 on a 0–100 scale. ROUGE-1 compares words, ROUGE-2 compares adjacent word pairs and ROUGE-L measures shared word order. None establishes factual accuracy. See [Lin (2004)](https://aclanthology.org/W04-1013/).""")
    add("""test_args = ["--split", "test", "--limit", 32]
run("src.evaluate", *test_args)
run("src.model", *test_args)
run("src.model", "--adapter", f"t5-lora-{steps}", *test_args)
run("src.compare", "--steps", steps, *test_args)
run("src.figure", "--steps", steps, *test_args)""", True)
    add("""from IPython.display import SVG, display
label = f"test-32-{steps}steps"
print((results / f"scores-{label}.csv").read_text())
display(SVG(filename=str(results / f"scores-{label}.svg")))
for n in [32,128]:
    training = json.loads((project / f"models/t5-lora-{n}/run.json").read_text())
    print(n, "updates", training["trainable"], "trainable parameters", round(training["seconds"],1), "seconds")""", True)
    add("""## 6. Check factual support
Open the local review CSV and compare claims with the source article. Record supported, contradicted, unsupported or unclear. Record an omission or incomplete sentence separately. The automated name and number hints miss relational errors. No article text is printed in the shared notebook. The report presents the evidence review separately from these automatic checks.""")
    add("""import csv
with (results / f"review-{label}.csv").open() as f:
    review = list(csv.DictReader(f))
assert len(review) == 64
for method in sorted({row["method"] for row in review}):
    subset = [row for row in review if row["method"] == method]
    flagged = sum(any(json.loads(row["potential_mismatches"]).values()) for row in subset)
    print(method, flagged, "of", len(subset), "outputs with at least one review hint")""", True)
    add("""## Reuse and scope
The linked dataset, T5 checkpoint, Transformers, PEFT and PyTorch supply data, pretrained weights and training primitives. The project code handles split checks, the CPU training loop, matched comparisons and local review. Codex assisted with implementation, execution, review and documentation. These results concern a small convenience sample. They do not measure performance on the entire benchmark.""")
    book = dict(cells=cells, nbformat=4, nbformat_minor=5,
                metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")))
    out = ROOT / "notebooks/Text-Summarization.ipynb"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(book, indent=1, ensure_ascii=False))
    return out


if __name__ == "__main__":
    print(build())
