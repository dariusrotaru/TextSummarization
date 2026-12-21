"""Compare summaries on the Ubuntu project. Use --text for a custom article."""
import argparse
import os
import sys

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

from src.evaluate import lead3
from src.model import BASE

EXAMPLE = (
    "The city of Craiova opened a new public library on Monday. "
    "The building was once a train station and stood empty for 15 years. "
    "Workers spent two years restoring the original brick walls and wooden floors. "
    "The library offers free internet access and has room for 200 readers. "
    "Students can borrow laptops and attend free programming classes on Saturdays."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", help="English article to summarize. Use - to read stdin.")
    args = parser.parse_args()
    article = sys.stdin.read() if args.text == "-" else args.text or EXAMPLE
    article = " ".join(article.split())
    if not article:
        parser.error("Provide a nonempty article.")
    print("Input" if args.text else "Fictional example", f"({len(article.split())} words)")
    print(article, flush=True)

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from peft import PeftModel

    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        BASE, local_files_only=True, attn_implementation="eager"
    )
    prompt = "summarize: " + article
    if len(tokenizer(prompt, verbose=False).input_ids) > 256:
        print("The neural models will only see the first 256 tokens including the prefix.")
    inputs = tokenizer(prompt, truncation=True, max_length=256, return_tensors="pt")

    @torch.inference_mode()
    def generate(net):
        ids = net.eval().generate(**inputs, max_new_tokens=48, num_beams=1,
                                  do_sample=False, no_repeat_ngram_size=3)
        return tokenizer.decode(ids[0], skip_special_tokens=True)

    def show(label, text):
        print(f"\n{label} ({len(text.split())} words)\n{text}", flush=True)

    show("Lead-3", lead3(article))
    show("Original T5-small", generate(model))
    adapted = PeftModel.from_pretrained(model, BASE.parent / "t5-lora-32", is_trainable=False)
    show("T5-small + LoRA (32 updates)", generate(adapted))


if __name__ == "__main__":
    main()
