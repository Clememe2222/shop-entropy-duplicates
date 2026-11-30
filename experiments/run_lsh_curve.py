"""
The fraction of comparisons is changed through the band size of LSH (rows per
band): few rows per band = many candidates, many rows per band = few candidates.
Every band size is evaluated with the same bootstraps.

Writes   results/lsh_curve.csv   one line per band size (mean and sd over the bootstraps)
         results/all_pairs.csv   the same for comparing every pair (no LSH)
The figure is made by plot_paper.py.

Run from the project root:   python -m experiments.run_lsh_curve  [n_bootstraps]
"""
import csv
import sys
from pathlib import Path

from experiments.run_bootstrap import MEASURES, average, run_bootstraps, ALL_PAIRS, spread
from src.data import load_data

ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / "data" / "TVs-all-merged.json"
RESULTS = ROOT / "results"

# rows per band; each has to divide the signature length (240)
BAND_SIZES: list[int] = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 24]

# mean and sd of every measure, in one row
def summary(band_size, results: list[dict[str, float]]) -> dict[str, float]:

    row = {"band_size": band_size}
    row.update(average(results))
    row.update({f"{measure}_sd": value for measure, value in spread(results).items()})
    return row


# one line per band size (mean and sd of every measure) and the all-pairs line;
# every setting uses the same splits (the same seed)
def lsh_curve(n_bootstraps: int) -> tuple[list[dict], dict]:

    products = load_data(PATH)

    curve = []
    for band_size in BAND_SIZES + [ALL_PAIRS]:
        results = run_bootstraps(products, n_bootstraps, band_size)
        label = "all" if band_size is ALL_PAIRS else band_size
        row = summary(label, results)
        if band_size is ALL_PAIRS:
            all_pairs = row
            print(f"all pairs:     F1 {row['f1']:.3f} (+- {row['f1_sd']:.3f})", flush=True)
            continue
        curve.append(row)
        print(f"band size {band_size:2d}: fraction {row['fraction']:.4f}  PQ {row['pair_quality']:.4f}  "
              f"PC {row['pair_completeness']:.3f}  F1* {row['f1_star']:.4f}  F1 {row['f1']:.3f} "
              f"(+- {row['f1_sd']:.3f})", flush=True)

    return curve, all_pairs

def save_csv(rows: list[dict], path: Path) -> None:

    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main() -> None:

    n_bootstraps = int(sys.argv[1]) if len(sys.argv) > 1 else 50

    RESULTS.mkdir(exist_ok=True)
    curve, all_pairs = lsh_curve(n_bootstraps)
    save_csv(curve, RESULTS / "lsh_curve.csv")
    save_csv([all_pairs], RESULTS / "all_pairs.csv")

    print("written: lsh_curve.csv and all_pairs.csv in", RESULTS)
if __name__ == "__main__":
    main()
