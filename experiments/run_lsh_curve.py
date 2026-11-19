"""
The fraction of comparisons is changed through the band size of LSH (rows per
band): few rows per band = many candidates, many rows per band = few candidates.
Every band size is evaluated with the same bootstraps.

Writes   results/lsh_curve.csv   one line per band size (averages over the bootstraps)
         results/lsh_curve.png   the four measures against the fraction of comparisons

Run from the project root:   python -m experiments.run_lsh_curve  [n_bootstraps]
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # draw to a file, no window needed
import matplotlib.pyplot as plt

from experiments.run_bootstrap import MEASURES, average, run_bootstraps
from src.data import load_data

ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / "data" / "TVs-all-merged.json"
RESULTS = ROOT / "results"

# rows per band; each has to divide the signature length (240)
BAND_SIZES: list[int] =  [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18 ]


# one line per band size: the band size and the average of every measure
def lsh_curve(n_bootstraps: int) -> list[dict[str, float]]:

    products = load_data(PATH)

    curve = []
    for band_size in BAND_SIZES:
        row: dict[str, float] = {"band_size": band_size}
        row.update(average(run_bootstraps(products, n_bootstraps, band_size)))
        curve.append(row)
        print(f"band size {band_size:2d}: fraction {row['fraction']:.4f}  PQ {row['pair_quality']:.4f}  "
              f"PC {row['pair_completeness']:.3f}  F1* {row['f1_star']:.4f}  F1 {row['f1']:.3f}", flush=True)

    return curve


def save_csv(curve: list[dict[str, float]], path: Path) -> None:

    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["band_size"] + MEASURES)
        writer.writeheader()
        writer.writerows(curve)


# four small charts, one per measure, all against the fraction of comparisons
def save_plot(curve: list[dict[str, float]], path: Path) -> None:

    panels = [("pair_completeness", "Pair completeness"), ("pair_quality", "Pair quality"),
              ("f1_star", "F1*"), ("f1", "F1")]
    line_color, text_color, grid_color = "#2a78d6", "#52514e", "#e6e5e0"

    fractions = [row["fraction"] for row in curve]

    figure, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), sharex=True)
    for axis, (measure, title) in zip(axes.flat, panels):
        values = [row[measure] for row in curve]

        axis.plot(fractions, values, color=line_color, linewidth=2, marker="o", markersize=5)

        # the band size next to every point
        for row, x, y in zip(curve, fractions, values):
            axis.annotate(f"{int(row['band_size'])}", (x, y), textcoords="offset points",
                          xytext=(0, 6), ha="center", fontsize=7, color=text_color)

        axis.set_title(title, fontsize=10, loc="left", color="#0b0b0b")
        axis.set_xscale("log")
        axis.set_ylim(0, max(values) * 1.18)
        axis.grid(True, color=grid_color, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=text_color, labelsize=8, length=0)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(grid_color)

    for axis in axes[1]:
        axis.set_xlabel("Fraction of comparisons (log scale)", fontsize=8, color=text_color)

    figure.text(0.99, 0.005, "numbers at the points: rows per band", ha="right", fontsize=7, color=text_color)
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)


def main() -> None:

    n_bootstraps = int(sys.argv[1]) if len(sys.argv) > 1 else 20

    RESULTS.mkdir(exist_ok=True)
    curve = lsh_curve(n_bootstraps)
    save_csv(curve, RESULTS / "lsh_curve.csv")
    save_plot(curve, RESULTS / "lsh_curve.png")

    print("written:", RESULTS / "lsh_curve.csv", "and", RESULTS / "lsh_curve.png")


if __name__ == "__main__":
    main()
