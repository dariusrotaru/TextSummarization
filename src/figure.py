"""Write a standalone SVG of the matched validation or test scores."""
import argparse
import csv
from .evaluate import RESULTS


def chart(split, size, steps):
    label = f"{split}-{size}-{steps}steps"
    with (RESULTS/f"scores-{label}.csv").open() as f:
        rows = list(csv.DictReader(f))
    names = {"lead3": "Lead-3", "t5-base-weights": "T5-small",
             f"t5-lora-{steps}": "T5-small + LoRA"}
    colors = ["#66778d", "#2358ad", "#007667"]
    keys = ["ROUGE-1", "ROUGE-2", "ROUGE-L"]
    maximum = max(float(r[m]) for r in rows for m in keys)
    top = max(40, 10*(int(maximum/10)+1))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="505" viewBox="0 0 900 505">',
           '<rect width="900" height="505" fill="#ffffff"/>',
           '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#142b44">']

    def text(x, y, value, font=15, anchor="start", bold=400):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{font}" '
                   f'font-weight="{bold}">{value}</text>')

    text(32, 42, "News summarization on CNN/DailyMail", 26, bold=700)
    text(32, 71, f"{split.title()} sample  /  {size} articles  /  {steps} LoRA updates  /  Mean ROUGE F1 × 100", 16)
    for i, row in enumerate(rows):
        x = 33+i*206
        svg.append(f'<rect x="{x}" y="98" width="14" height="14" fill="{colors[i]}"/>')
        text(x+23, 111, names[row["method"]])
    for tick in range(0, top+1, 10):
        y = 405-245*tick/top
        svg.append(f'<path d="M66 {y} H870" stroke="#dbe4ed"/>')
        text(55, y+5, tick, 13, "end")
    for j, metric in enumerate(keys):
        center = 200+268*j
        text(center, 436, metric, 17, "middle", 700)
        for i, row in enumerate(rows):
            x = center+60*(i-1)
            value = float(row[metric])
            h = 245*value/top
            svg.append(f'<rect x="{x-25}" y="{405-h}" width="50" height="{h}" fill="{colors[i]}"/>')
            text(x, 397-h, f"{value:.2f}", 14, "middle", 700)
    text(32, 479, "Higher scores indicate more overlap with reference summaries. Check factual claims separately.", 14)
    svg.append("</g></svg>")
    output = RESULTS/f"scores-{label}.svg"
    output.write_text("\n".join(svg))
    print(output.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--limit", type=int, default=4)
    p.add_argument("--steps", type=int, default=8)
    args = p.parse_args()
    chart(args.split, args.limit, args.steps)
