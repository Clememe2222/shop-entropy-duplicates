"""
Contribution of each component as a figure: the paired change in F1 when one part of the
method is switched off, mean over the bootstraps with a +- 1 sd bar.
The candidate step and the decision step are drawn side by side on a shared x-axis.

Reads    results/components.csv   (python -m experiments.run_components 50 3)
Writes   results/components_figure.png  and  .pdf (for LaTeX)

Run from the project root:   python -m experiments.plot_components
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "font.family": "serif", "font.serif": ["Latin Modern Roman", "DejaVu Serif"],
                     "mathtext.fontset": "cm", "pdf.fonttype": 42})

RESULTS = Path(__file__).resolve().parent.parent / "results"
COLOR, INK, GRID = "#2a78d6", "#0b0b0b", "#e6e5e0"
ROWS = 4                                                  # rows per panel, so both panels share a row height

# what each variant switches off, and (in brackets) its step of the method in Fig. 1 of the paper
LABELS = {
    "no shop entropy": "shop entropy (1)",
    "plain MinHash": "weighted MinHash (2)",
    "no code prefixes": "code prefixes (1)",
    "no numbers in kernels": "numbers in kernels (2)",
    "no model-code rule": "model-code rule (4)",
    "no one-to-one matching": "one-to-one matching (4)",
    "no same-shop step": "same-shop duplicates (5)",
}


def main() -> None:
    with open(RESULTS / "components.csv") as file:
        rows = list(csv.DictReader(file))
    full = next(r for r in rows if r["variant"] == "full method")

    steps = [("candidates", "Finding candidates"), ("decision", "Deciding")]
    groups = [[r for r in rows if r["step"] == step] for step, _ in steps]

    # positions in inches: [labels | candidate panel | ratios] [labels | decision panel]
    width, height, bottom, plot_w, plot_h = 4.8, 1.45, 0.36, 0.96, 0.78
    figure = plt.figure(figsize=(width, height))
    axes = [figure.add_axes([left / width, bottom / height, plot_w / width, plot_h / height])
            for left in (1.02, 3.9)]
    axes[1].sharex(axes[0])

    for axis, (step, title), variants in zip(axes, steps, groups):
        ys = [ROWS - 1 - i for i in range(len(variants))]  # first variant at the top
        axis.errorbar([float(r["delta_f1"]) for r in variants], ys,
                      xerr=[float(r["delta_f1_sd"]) for r in variants],
                      fmt="o", color=COLOR, markersize=3.5, elinewidth=1, capsize=0)
        axis.axvline(0, color=INK, linewidth=0.6)

        axis.set_title(title, fontsize=7.5, loc="left", color=INK, pad=12)
        # column header above the labels: what is listed was switched off
        axis.text(-0.03, 1.02, "switched off", transform=axis.transAxes, ha="right", va="bottom",
                  fontsize=6.5, style="italic", color=INK)
        axis.set_yticks(ys)
        axis.set_yticklabels([LABELS[r["variant"]] for r in variants])
        axis.set_ylim(-0.6, ROWS - 0.4)
        axis.grid(True, axis="x", color=GRID, linewidth=0.6)
        axis.set_axisbelow(True)
        axis.tick_params(which="both", colors=INK, labelsize=7, length=0)
        axis.tick_params(axis="x", labelsize=6)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
        axis.set_xlabel("Change in $F_1$", fontsize=7, color=INK)

        # candidate-step variants also change how many comparisons are made
        if step == "candidates":
            axis.text(1.07, 1.02, "comparisons", transform=axis.transAxes, ha="left", va="bottom",
                      fontsize=6.5, style="italic", color=INK)
            for y, r in zip(ys, variants):
                ratio = float(r["fraction"]) / float(full["fraction"])
                axis.annotate(f"{ratio:.1f}$\\times$", (1.07, y), xycoords=("axes fraction", "data"),
                              va="center", fontsize=7, color=INK)

    axes[0].set_xticks([-0.3, -0.2, -0.1, 0.0])
    axes[0].set_xlim(-0.31, 0.035)

    for suffix in (".png", ".pdf"):
        figure.savefig(RESULTS / f"components_figure{suffix}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print("written:", RESULTS / "components_figure.png", "and .pdf")


if __name__ == "__main__":
    main()
