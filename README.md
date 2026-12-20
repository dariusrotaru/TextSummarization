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
