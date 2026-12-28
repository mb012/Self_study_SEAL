import json

import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from figures.plot_continual_forgetting import GRID, TXT, TXT2, colorbar, heatmap, std_err

FOLDER = "knowledge_results/run50_7b/extra_experiments"
RUNS = {
    "7B base, self-edit": ("passage_continual_Qwen2.5-7B_lr0.0005_rep64_pool2067_generallight_kl_overlap", "#257de0"),
    "7B SEAL round 2, self-edit": ("passage_continual_seal_model_round2_lr0.0005_rep64_pool2067_generallight_kl_overlap", "#f47230"),
    "7B base, 5 paraphrased reorderings": ("passage_continual_Qwen2.5-7B_lr0.0005_rep64_pool2067_generallight_augparaphrase_shuffle", "#00b894"),
}


def load(name):
    acc = np.full((64, 9, 8), np.nan)
    for line in open(f"{FOLDER}/{name}.jsonl"):
        r = json.loads(line)
        acc[r["seq"], r["step"], r["passage_idx"]] = r["acc"]
    assert not np.isnan(acc).any(), name
    scores = [json.loads(line) for line in open(f"{FOLDER}/{name}_scores.jsonl")]
    triviaqa = np.array([r["after"]["triviaqa_5shot"] - r["before"]["triviaqa_5shot"] for r in scores if r["seq"] is not None])
    return acc, triviaqa


def main():
    fig = plt.figure(figsize=(19, 5.2))
    gs = fig.add_gridspec(1, 14, wspace=1.2)
    ax_tqa = fig.add_subplot(gs[0, 11:14])
    for i, (label, (name, color)) in enumerate(RUNS.items()):
        acc, triviaqa = load(name)
        im = heatmap(fig.add_subplot(gs[0, 3 * i:3 * i + 3]), acc.mean(0), label, show_rows=i == 0, show_xlabel=True)
        ax_tqa.bar(i, triviaqa.mean(), 0.7, color=color)
        ax_tqa.errorbar(i, triviaqa.mean(), std_err(triviaqa), color=TXT2, capsize=3, lw=1)
    colorbar(fig.add_subplot(gs[0, 9:11]), im)

    ax_tqa.axhline(0, color="#999999", lw=1)
    ax_tqa.set_xticks(range(len(RUNS)), ["base,\nself-edit", "SEAL,\nself-edit", "base,\nreorderings"])
    ax_tqa.set_ylabel("after 8 passages − before")
    ax_tqa.set_title("TriviaQA change\n", loc="left", fontsize=11, fontweight="bold")
    ax_tqa.grid(axis="y", color=GRID, lw=0.8)
    ax_tqa.set_axisbelow(True)
    ax_tqa.tick_params(axis="x", length=0)
    for s in ("top", "right"):
        ax_tqa.spines[s].set_visible(False)

    fig.suptitle("Self-edits or augmentation, lr 5e-4", x=0.125, ha="left", fontsize=14, fontweight="bold", color=TXT, y=1.02)
    fig.savefig("figures/continual_augmentation.png", dpi=130, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
