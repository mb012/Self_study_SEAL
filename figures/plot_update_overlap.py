import json

import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = ("knowledge_results/run50_7b/extra_experiments/passage_continual_seal_model_round2_lr0.0005_rep64_pool2067"
       "_generallight_kl_overlap_overlap.jsonl")

TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
BARS = {"Random directions": ("_random", "#b3b3b3"), "Unrelated sequence": ("_other", "#257de0"),
        "Same sequence": ("", "#f47230")}
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2, "axes.titlecolor": TXT})


def std_err(x):
    return np.std(x, ddof=1) / np.sqrt(len(x))


def style(ax, decimals=0):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=decimals))


def plot_by_passage(ax, records, side, title, tick_step):
    positions = np.arange(1, 8)
    for label, (tag, color) in BARS.items():
        values = [[r[f"{side}_fraction{tag}"] for r in records if r["passage_idx"] == p - 1] for p in positions]
        means = np.array([np.mean(v) for v in values])
        errors = np.array([std_err(v) for v in values])
        dashed = tag == "_random"
        ax.plot(positions, means, color=color, linewidth=2, linestyle="--" if dashed else "-",
                marker=None if dashed else "o", markersize=5)
        if not dashed:
            ax.fill_between(positions, means - errors, means + errors, color=color, alpha=0.15, linewidth=0)
        ax.annotate(label, (7.15, means[-1]), color=TXT, fontsize=8, va="center")
    ax.set_xticks(positions)
    ax.set_xlim(0.8, 9.2)
    ax.set_ylim(0, None)
    ax.set_title(title, fontsize=10)
    style(ax, decimals=1)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(tick_step))


def main():
    # the previous sequence serves as the unrelated one, so the first sequence has no baseline and is left out
    records = [json.loads(line) for line in open(RUN)]
    records = [r for r in records if "in_fraction_other" in r]
    fig = plt.figure(figsize=(9, 5))
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.3])
    ax_bar = fig.add_subplot(grid[:, 0])
    ax_in = fig.add_subplot(grid[0, 1])
    ax_out = fig.add_subplot(grid[1, 1], sharex=ax_in)

    width = 0.26
    for i, (label, (tag, color)) in enumerate(BARS.items()):
        for j, side in enumerate(("in", "out")):
            values = [r[f"{side}_fraction{tag}"] for r in records]
            x = j + (i - 1) * (width + 0.02)
            ax_bar.bar(x, np.mean(values), width, color=color, label=label if j == 0 else None)
            if tag != "_random":
                ax_bar.errorbar(x, np.mean(values), std_err(values), color=TXT2, capsize=2, linewidth=1)
    ax_bar.set_xticks([0, 1], ["Input directions", "Output directions"])
    ax_bar.set_ylabel("Share of later updates")
    ax_bar.set_title("Overlap with a passage's own update", fontsize=10)
    ax_bar.legend(frameon=False, loc="upper left")
    style(ax_bar)

    plot_by_passage(ax_in, records, "in", "Input directions by passage", 0.005)
    plot_by_passage(ax_out, records, "out", "Output directions by passage", 0.02)
    ax_in.tick_params(labelbottom=False)
    ax_out.set_xlabel("Passage (later updates are the passages after it)")

    fig.tight_layout()
    fig.savefig("figures/update_overlap.png", dpi=200)


if __name__ == "__main__":
    main()
