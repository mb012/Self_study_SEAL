import json
import os

import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

AUTHORS = "figures/authors_continual_7b.json"
EPSILON = 0.5

TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"base": "#257de0", "SEAL": "#f47230"}
LINESTYLES = {"1e-3": ("-", "o"), "5e-4": ("--", "s"), "1e-4": (":", "^")}
CMAP = LinearSegmentedColormap.from_list("blue", ["#f4f9ff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
CMAP.set_bad("#f2f2f2")
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2, "axes.titlecolor": TXT})


def load(folder, model, lr=None):
    lr_suffix = f"_lr{lr}" if lr else ""
    path = f"knowledge_results/{folder}/extra_experiments/passage_continual_{model}{lr_suffix}_intruders_rep64_pool2067.jsonl"
    acc = np.full((64, 9, 8), np.nan)
    n_items = np.zeros((64, 8))
    intruders = np.zeros((64, 9))
    for line in open(path):
        r = json.loads(line)
        acc[r["seq"], r["step"], r["passage_idx"]] = r["acc"]
        intruders[r["seq"], r["step"]] = sum(sum(sim < EPSILON for sim in m["max_similarity"])
                                             for m in r["intruders"].values())
        if r["step"] > 0:
            n_items[r["seq"], r["step"] - 1] = r["n_items"]
    assert not np.isnan(acc).any(), path
    return {"acc": acc, "n_items": n_items, "intruders": intruders}


def std_err(x):
    return x.std(0, ddof=1) / np.sqrt(len(x))


def just_trained(acc):
    return np.mean([acc[:, k + 1, k] for k in range(8)], axis=0)


def heatmap(ax, M, title, show_rows, show_xlabel):
    im = ax.imshow(np.ma.masked_invalid(M), cmap=CMAP, vmin=0, vmax=0.55, aspect="auto")
    for i in range(9):
        for j in range(8):
            if np.isnan(M[i, j]):
                continue
            untrained = i > 0 and j >= i
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] > 0.33 else (TXT2 if untrained else TXT),
                    style="italic" if untrained else "normal")
    for k in range(8):
        ax.add_patch(Rectangle((k - .5, k + .5), 1, 1, fill=False, ec=TXT, lw=1.6))
    ax.axhline(0.5, color="white", lw=3)
    ax.set_xticks(range(8), [f"P{j + 1}" for j in range(8)])
    ax.set_yticks(range(9), ["before"] + [f"after P{k}" for k in range(1, 9)] if show_rows else [""] * 9)
    if show_xlabel:
        ax.set_xlabel("passage evaluated")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    gain = np.mean([M[k + 1, k] - M[0, k] for k in range(8)])
    ax.set_title(f"{title}\n", loc="left", fontsize=11, fontweight="bold")
    ax.text(0, 1.02, f"just trained − before {gain:+.2f}    end − before {M[8].mean() - M[0].mean():+.2f}",
            transform=ax.transAxes, fontsize=8.5, color=TXT2)
    return im


def colorbar(ax, im):
    ax.axis("off")
    cb = plt.colorbar(im, cax=ax.inset_axes([0.05, 0.45, 0.75, 0.06]), orientation="horizontal")
    cb.set_label("accuracy")
    cb.outline.set_visible(False)


def plot_all_models(out):
    authors = np.array(json.load(open(AUTHORS))["mean_over_sequences"])
    rows, cols = np.indices(authors.shape)
    authors[(rows > 0) & (cols >= rows)] = np.nan
    panels = [("3B base", load("run50", "Qwen2.5-3B")["acc"].mean(0)),
              ("3B SEAL round 1", load("run50", "seal_model_round1")["acc"].mean(0)),
              ("3B SEAL round 2", load("run50", "seal_model_round2")["acc"].mean(0)),
              None,
              ("7B base", load("run50_7b", "Qwen2.5-7B")["acc"].mean(0)),
              ("7B SEAL round 1", load("run50_7b", "seal_model_round1")["acc"].mean(0)),
              ("7B SEAL round 2", load("run50_7b", "seal_model_round2")["acc"].mean(0)),
              ("Authors, 7B SEAL", authors)]

    fig, axes = plt.subplots(2, 4, figsize=(20, 9.4), gridspec_kw={"hspace": 0.32, "wspace": 0.18})
    for idx, (ax, panel) in enumerate(zip(axes.flat, panels)):
        if panel is None:
            colorbar_ax = ax
            continue
        im = heatmap(ax, panel[1], panel[0], show_rows=idx % 4 == 0, show_xlabel=idx >= 4)
    colorbar(colorbar_ax, im)
    fig.suptitle("Learning passages one after the other", x=0.125, ha="left", fontsize=14, color=TXT, y=0.98)
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")


def line_panel(ax, title, ylabel, xlabel):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)


def plot_learning_rates(out):
    runs = {("base", "1e-3"): load("run50_7b", "Qwen2.5-7B"),
            ("SEAL", "1e-3"): load("run50_7b", "seal_model_round2"),
            ("base", "5e-4"): load("run50_7b", "Qwen2.5-7B", "0.0005"),
            ("SEAL", "5e-4"): load("run50_7b", "seal_model_round2", "0.0005"),
            ("SEAL", "1e-4"): load("run50_7b", "seal_model_round2", "0.0001")}

    fig = plt.figure(figsize=(24, 10.5))
    gs = fig.add_gridspec(2, 18, height_ratios=[1.2, 1], hspace=0.5, wspace=1.2)
    for idx, ((model, lr), run) in enumerate(runs.items()):
        ax = fig.add_subplot(gs[0, 3 * idx:3 * idx + 3])
        im = heatmap(ax, run["acc"].mean(0), f"7B {model if model == 'base' else 'SEAL round 2'}, lr {lr}",
                     show_rows=idx == 0, show_xlabel=True)
    colorbar(fig.add_subplot(gs[0, 15:18]), im)

    ax = fig.add_subplot(gs[1, 0:6])
    line_panel(ax, "SEAL minus base", "accuracy difference", "")
    for offset, lr in [(-0.12, "1e-3"), (0.12, "5e-4")]:
        seal, base = runs[("SEAL", lr)]["acc"], runs[("base", lr)]["acc"]
        diffs = [just_trained(seal) - just_trained(base), seal[:, 8].mean(1) - base[:, 8].mean(1)]
        ls, marker = LINESTYLES[lr]
        ax.errorbar(np.arange(2) + offset, [d.mean() for d in diffs], yerr=[d.std(ddof=1) / 8 for d in diffs],
                    fmt=marker, ms=8, color=TXT, mfc="white" if lr == "1e-3" else TXT, capsize=4, lw=1.5,
                    label=f"lr {lr}")
    ax.axhline(0, color="#999999", lw=1)
    ax.set_xticks([0, 1], ["just trained", "after all 8 passages"])
    ax.set_xlim(-0.6, 1.6)
    ax.legend(frameon=False, loc="upper right")

    ax = fig.add_subplot(gs[1, 6:12])
    line_panel(ax, "Self-edit length", "statements per self-edit", "step")
    for (model, lr), run in runs.items():
        ls, marker = LINESTYLES[lr]
        m, e = run["n_items"].mean(0), std_err(run["n_items"])
        ax.fill_between(range(1, 9), m - e, m + e, color=COLORS[model], alpha=0.12, lw=0)
        ax.plot(range(1, 9), m, color=COLORS[model], ls=ls, marker=marker, ms=5, lw=2, label=f"{model}, lr {lr}")
    ax.set_xticks(range(1, 9))
    ax.set_ylim(0, None)
    ax.legend(frameon=False, loc="lower left")

    ax = fig.add_subplot(gs[1, 12:18])
    line_panel(ax, "Intruder dimensions", f"count (similarity < {EPSILON})", "passages trained")
    for (model, lr), run in runs.items():
        ls, marker = LINESTYLES[lr]
        m, e = run["intruders"].mean(0), std_err(run["intruders"])
        ax.fill_between(range(9), m - e, m + e, color=COLORS[model], alpha=0.12, lw=0)
        ax.plot(range(9), m, color=COLORS[model], ls=ls, marker=marker, ms=5, lw=2, label=f"{model}, lr {lr}")
    ax.set_xticks(range(9))
    ax.legend(frameon=False, loc="upper left")

    fig.suptitle("Qwen2.5-7B at different learning rates", x=0.125, ha="left", fontsize=18, fontweight="bold", color=TXT, y=0.985)
    fig.text(0.125, 0.947, "Judge Qwen2.5-14B-Instruct", fontsize=11, color=TXT2)
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    plot_all_models("figures/continual_all_models.png")
    plot_learning_rates("figures/continual_learning_rates.png")
