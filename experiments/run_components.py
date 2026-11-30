"""
Contribution of each component: switch off one part of the method at a time
and see how much F1 changes.

Every variant uses the same bootstrap splits as the full method (same seed),
so we can compare them bootstrap by bootstrap.

Run from the project root:   python -m experiments.run_components  [n_bootstraps]  [band_size]
Writes results/components.csv (one row per variant, read by plot_components.py)
"""
import csv
import sys
from pathlib import Path
from statistics import mean, stdev

from experiments.run_bootstrap import run_bootstraps
from src.data import load_data

ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / "data" / "TVs-all-merged.json"
RESULTS = ROOT / "results"


# name of the variant, which step it belongs to, and which switch is turned off
VARIANTS = [
    ("full method",            "",           {}),
    ("no shop entropy",        "candidates", {"shop_entropy": False}),
    ("plain MinHash",          "candidates", {"weighted": False}),
    ("no code prefixes",       "candidates", {"prefixes": False}),
    ("no numbers in kernels",  "candidates", {"feature_map": False}),
    ("no model-code rule",     "decision",   {"code_rule": False}),
    ("no one-to-one matching", "decision",   {"one_to_one": False}),
    ("no same-shop step",      "decision",   {"same_shop": False}),
]


def main() -> None:

    n_bootstraps = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    band_size = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    products = load_data(PATH)

    # 1. run every variant: a list with one result per bootstrap
    results = {}
    for name, step, switches in VARIANTS:
        results[name] = run_bootstraps(products, n_bootstraps, band_size, **switches)
        print(name, "F1", round(mean(r["f1"] for r in results[name]), 3))

    # 2. compare every variant with the full method, bootstrap by bootstrap
    full_f1 = [r["f1"] for r in results["full method"]]

    rows = []
    for name, step, switches in VARIANTS:
        f1 = [r["f1"] for r in results[name]]

        # change in F1 in every bootstrap (negative: the variant is worse)
        change = []
        for variant_f1, full in zip(f1, full_f1):
            change.append(variant_f1 - full)

        rows.append({
            "variant": name,
            "step": step,
            "fraction": mean(r["fraction"] for r in results[name]),
            "pair_completeness": mean(r["pair_completeness"] for r in results[name]),
            "f1": mean(f1),
            "delta_f1": mean(change),
            "delta_f1_sd": stdev(change) if n_bootstraps > 1 else 0.0,
            "full_wins": sum(c < 0 for c in change),        # bootstraps where the full method is better
        })

    # 3. save
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "components.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("written:", RESULTS / "components.csv")


if __name__ == "__main__":
    main()