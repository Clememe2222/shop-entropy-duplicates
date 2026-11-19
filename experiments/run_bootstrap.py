"""
For every bootstrap:
    training set (~63% of the products)   used only to choose theta
    test set     (the other products)     everything is measured here

Printed: the average over the bootstraps of
    fraction of comparisons, pair quality, pair completeness, F1*   (the LSH step)
    precision, recall, F1                                            (the final duplicates)

Run from the project root:   python -m experiments.run_bootstrap  [n_bootstraps]  [band_size]
"""
import random
import sys
from pathlib import Path
from statistics import mean, stdev

from src.aliases import Product
from src.data import load_data
from src.decide import final_decision
from src.dedupe import same_shop_duplicates
from src.evaluation import blocking_quality, bootstrap_split, pq_pc_f1, true_pairs, tune_theta
from src.pipeline import find_candidates, match_pairs

PATH = Path(__file__).resolve().parent.parent / "data" / "TVs-all-merged.json"

# the names of the numbers one bootstrap gives
MEASURES: list[str] = ["fraction", "pair_quality", "pair_completeness", "f1_star",
                       "precision", "recall", "f1", "theta"]


# Tune on the training set, measure on the test set.
def one_bootstrap(train: list[Product], test: list[Product], band_size: int) -> dict[str, float]:

    # 1. theta: the best one on the training set (the only thing that is trained)
    train_known = same_shop_duplicates(train)
    train_matched = match_pairs(train, find_candidates(train, band_size))
    theta = tune_theta(train_matched, train_known, true_pairs(train))

    # 2. the whole pipeline on the test set
    test_known = same_shop_duplicates(test)
    test_candidates = find_candidates(test, band_size)
    test_matched = match_pairs(test, test_candidates)
    duplicates = final_decision(test_matched, theta, test_known)

    # 3. measure
    truth = true_pairs(test)
    pair_quality, pair_completeness, f1_star, fraction = blocking_quality(test_candidates, truth, len(test))
    precision, recall, f1 = pq_pc_f1(duplicates, truth)

    return {"fraction": fraction, "pair_quality": pair_quality, "pair_completeness": pair_completeness,
            "f1_star": f1_star, "precision": precision, "recall": recall, "f1": f1, "theta": theta}


# every bootstrap's numbers; the same seed always gives the same splits
def run_bootstraps(products: list[Product], n_bootstraps: int = 20, band_size: int = 2,
                   seed: int = 0) -> list[dict[str, float]]:

    rng = random.Random(seed)

    results = []
    for _ in range(n_bootstraps):
        train, test = bootstrap_split(products, rng)
        results.append(one_bootstrap(train, test, band_size))

    return results


# the mean of every measure over the bootstraps
def average(results: list[dict[str, float]]) -> dict[str, float]:

    return {measure: mean(result[measure] for result in results) for measure in MEASURES}


def main() -> None:

    n_bootstraps = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    band_size = int(sys.argv[2]) if len(sys.argv) > 2 else 2

    products = load_data(PATH)
    results = run_bootstraps(products, n_bootstraps, band_size)
    avg = average(results)

    f1_spread = stdev(result["f1"] for result in results) if len(results) > 1 else 0.0

    print(f"{n_bootstraps} bootstraps, {240 // band_size} bands of {band_size} rows")
    print(f"LSH:   fraction of comparisons {avg['fraction']:.3f}  pair quality {avg['pair_quality']:.4f}  "
          f"pair completeness {avg['pair_completeness']:.3f}  F1* {avg['f1_star']:.4f}")
    print(f"final: precision {avg['precision']:.3f}  recall {avg['recall']:.3f}  "
          f"F1 {avg['f1']:.3f} (+- {f1_spread:.3f})  theta {avg['theta']:.2f}")


if __name__ == "__main__":
    main()
