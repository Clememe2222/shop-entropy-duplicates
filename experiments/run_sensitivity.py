"""
Sensitivity to the fixed constants: change one constant at a time and see how much F1 changes.

The constants were set by hand, not tuned: the kernel cutoff (3 bits), the number of MinHash
entries (240), the same-shop threshold (0.85), the code length (6 characters) and the smoothing
window (9 points). Every setting uses the same bootstrap splits as the full method (same seed),
so we can compare them bootstrap by bootstrap.

Run from the project root:   python -m experiments.run_sensitivity  [n_bootstraps]  [band_size]
Writes results/sensitivity.csv (one row per setting)
"""
import csv
import sys
from pathlib import Path
from statistics import mean, stdev

import src.tokens as tokens
from experiments.run_bootstrap import run_bootstraps
from src.data import load_data

ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / "data" / "TVs-all-merged.json"
RESULTS = ROOT / "results"


# constant, its value, and the switch that sets it (the code length is a setting in src/tokens.py)
SETTINGS = [
    ("full method",                 "",    {}),
    ("kernel cutoff (bits)",        2.0,   {"kernel_cutoff": 2.0}),
    ("kernel cutoff (bits)",        2.5,   {"kernel_cutoff": 2.5}),
    ("kernel cutoff (bits)",        3.5,   {"kernel_cutoff": 3.5}),
    ("kernel cutoff (bits)",        4.0,   {"kernel_cutoff": 4.0}),
    ("MinHash entries",             120,   {"n_hashes": 120}),
    ("MinHash entries",             480,   {"n_hashes": 480}),
    ("same-shop threshold",         0.75,  {"same_shop_threshold": 0.75}),
    ("same-shop threshold",         0.95,  {"same_shop_threshold": 0.95}),
    ("code length (characters)",    5,     {"code_length": 5}),
    ("code length (characters)",    7,     {"code_length": 7}),
    ("smoothing window (points)",   1,     {"window": 0}),     # 1 point: no smoothing
    ("smoothing window (points)",   5,     {"window": 2}),
    ("smoothing window (points)",   13,    {"window": 6}),
]


def run(products, n_bootstraps, band_size, switches):

    # the code length is not an argument but a setting of src/tokens.py: set it, run, put it back
    switches = dict(switches)
    code_length = switches.pop("code_length", 6)
    tokens.CODE_LENGTH = code_length
    try:
        return run_bootstraps(products, n_bootstraps, band_size, **switches)
    finally:
        tokens.CODE_LENGTH = 6


def main() -> None:

    n_bootstraps = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    band_size = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    products = load_data(PATH)

    # 1. run every setting: a list with one result per bootstrap
    results = []
    for constant, value, switches in SETTINGS:
        result = run(products, n_bootstraps, band_size, switches)
        results.append(result)
        print(constant, value, "F1", round(mean(r["f1"] for r in result), 3), flush=True)

    # 2. compare every setting with the full method, bootstrap by bootstrap
    full_f1 = [r["f1"] for r in results[0]]

    rows = []
    for (constant, value, switches), result in zip(SETTINGS, results):
        f1 = [r["f1"] for r in result]

        # change in F1 in every bootstrap (negative: the setting is worse)
        change = []
        for setting_f1, full in zip(f1, full_f1):
            change.append(setting_f1 - full)

        rows.append({
            "constant": constant,
            "value": value,
            "fraction": mean(r["fraction"] for r in result),
            "f1": mean(f1),
            "delta_f1": mean(change),
            "delta_f1_sd": stdev(change) if n_bootstraps > 1 else 0.0,
        })

    # 3. save
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "sensitivity.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("written:", RESULTS / "sensitivity.csv")


if __name__ == "__main__":
    main()
