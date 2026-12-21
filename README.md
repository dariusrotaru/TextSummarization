# TextSummarization

[Open the executed Jupyter notebook](notebooks/Text-Summarization.ipynb) · [Download the notebook](https://raw.githubusercontent.com/dariusrotaru/TextSummarization/main/notebooks/Text-Summarization.ipynb)

This Deep Learning project compares Lead-3, T5-small and T5-small adapted with LoRA on a small English CNN/DailyMail sample. The notebook includes the source modules, dependency pins, model revision, data hashes, training settings, output scores and comparison chart.

## Reproduce the results

1. Download the notebook. Use a fresh Python 3.14 environment on Linux x86-64 with an IPython kernel. The original runs used Python 3.14.4 on a CPU.
2. Open it in Jupyter. Run the first code cell, then uncomment the two pip calls in the environment cell on the first run. Run that cell to install the CPU version of PyTorch and the pinned dependencies. If you already have the listed packages, leave the two lines commented.
3. Run the remaining cells in order. The notebook creates a fresh working directory, fetches [CNN/DailyMail 3.0.0](https://huggingface.co/datasets/abisee/cnn_dailymail) and [T5-small](https://huggingface.co/google-t5/t5-small) over the internet and verifies their inputs. It uses two CPU threads. Runtime depends on hardware and other workloads.
4. Compare the 32-update and 128-update adapters on the same 24 validation articles. The higher mean ROUGE-L selects the adapter for evaluation on the 32 held-out articles. The 32-update adapter won this comparison.
5. Inspect the final scores and chart. The run directory contains the predictions, per-article scores and a local CSV for checking the generated text against each article. Name and number flags are review prompts only.

## Held-out results

| Method | ROUGE-1 | ROUGE-2 | ROUGE-L | Mean words |
| --- | ---: | ---: | ---: | ---: |
| Lead-3 | 27.95 | 10.61 | 19.74 | 67.5 |
| Original T5-small | 28.81 | 10.92 | 22.84 | 29.0 |
| T5-small with LoRA | 31.77 | 11.41 | 22.50 | 30.4 |

Scores are mean article-level F1 multiplied by 100, with lowercase alphanumeric tokens and no stemming. LoRA improved word and adjacent-pair overlap. The original model had a small advantage on ROUGE-L. The first distinct articles in each split form a convenience sample, so the results do not describe the whole benchmark.

The standalone notebook reproduced both adapters and all validation and test predictions on the original CPU environment. Codex assisted with implementation, execution, evidence review and documentation. See the notebook for references and the limits of automatic factuality checks.

## Python source and demo

The [source modules](src/) cover [data preparation](src/data.py), [T5 and LoRA training](src/model.py), [Lead-3 and ROUGE](src/evaluate.py), [paired comparisons](src/compare.py) and [charts](src/figure.py). The [demo](demo.py) runs the same article through Lead-3, original T5-small and the 32-update LoRA adapter.

From a fresh clone on Linux x86-64 with Python 3.14, run these commands from the repository root. The first run downloads CNN/DailyMail examples and T5-small, then trains the adapter on CPU. The model weights and raw articles stay on your machine.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu
python -m pip install -r kernel-lock.txt
python -m pip check
python -m src.data --sizes 128 24 32
python -m src.model --download
python -m src.evaluate --limit 24
python -m src.model --steps 32 --limit 24
python demo.py
```

Once the model and adapter exist, run `python demo.py` again or pass an article with `python demo.py --text "Your article here."`. The demo works offline.

### Full experiment from the command line

Continue from the same directory and environment to compare both training budgets and evaluate the validation winner on the held-out articles.

```bash
python -m src.compare --steps 32 --limit 24
python -m src.figure --steps 32 --limit 24
python -m src.model --steps 128 --skip-base --limit 24
python -m src.compare --steps 128 --limit 24
python -m src.figure --steps 128 --limit 24
python evaluate_final.py
```

Scores, plots and local review files appear in `results/`. Keep the review files and audit archive private because they contain article text. The [data manifest](data/manifest.json) records the sample counts and hashes from the original run.

### Tests and reproducibility

Run `python -m unittest discover -s tests -v` for the [eight unit tests](tests/). The notebook test and [verify.py](verify.py) both rebuild the local notebook, clearing its saved cell outputs. Use a disposable clone if you want to keep those outputs.

After the command-line experiment, run `python verify.py` to execute a fresh notebook run. Use `python check_replay.py notebooks/DL-run-XXXXX` with the directory created by that run to compare weights, losses, predictions and scores.
