"""
For every bootstrap:
    training set (~63% of the products)   used only to choose theta
    test set     (the other products)     everything is measured here

Printed: the average over the bootstraps of
    fraction of comparisons, pair quality, pair completeness, F1*   (the LSH step)
    precision, recall, F1                                            (the final duplicates)

Run from the project root:   python -m experiments.run_bootstrap  [n_bootstraps]  [band_size]
"""
import itertools
import random
import sys
from pathlib import Path
from statistics import mean, stdev

from src.aliases import Product, Pair
from src.data import load_data
from src.decide import final_decision
from src.dedupe import same_shop_duplicates
from src.evaluation import blocking_quality, bootstrap_split, pq_pc_f1, true_pairs, tune_theta
from src.pipeline import find_candidates, match_pairs


# band_size = ALL_PAIRS: no LSH, every pair of listings is a candidate
ALL_PAIRS = None

PATH = Path(__file__).resolve().parent.parent / "data" / "TVs-all-merged.json"

# the names of the numbers one bootstrap gives
MEASURES: list[str] = ["fraction", "pair_quality", "pair_completeness", "f1_star",
                       "precision", "recall", "f1", "theta"]


# The candidate pairs: from LSH, or every pair when band_size is ALL_PAIRS
# (same-shop pairs are dropped later by score_pairs, as with LSH)
def candidates_for(products: list[Product], band_size: int | None, **switches) -> set[Pair]:

    if band_size is ALL_PAIRS:
        return set(itertools.combinations(range(len(products)), 2))
    return find_candidates(products, band_size, **switches)

# Tune on the training set, measure on the test set.
def one_bootstrap(train: list[Product], test: list[Product], band_size: int,
                  shop_entropy: bool = True, weighted: bool = True, prefixes: bool = True,
                  feature_map: bool = True, code_rule: bool = True, one_to_one: bool = True,
                  same_shop: bool = True, kernel_cutoff: float = 3.0, n_hashes: int = 240,
                  same_shop_threshold: float = 0.85, window: int = 4) -> dict[str, float]:

    # the switches, split by the function that uses them (the defaults are the full method)
    find = {"shop_entropy": shop_entropy, "weighted": weighted, "prefixes": prefixes, "feature_map": feature_map,
            "kernel_cutoff": kernel_cutoff, "n_hashes": n_hashes}
    match = {"code_rule": code_rule, "one_to_one": one_to_one}

    
    # 1. theta: the best one on the training set (the only thing that is trained)
    train_known = same_shop_duplicates(train, same_shop_threshold) if same_shop else set()
    train_matched = match_pairs(train, candidates_for(train, band_size, **find), **match)
    theta = tune_theta(train_matched, train_known, true_pairs(train), window)

    # 2. the whole pipeline on the test set
    test_known = same_shop_duplicates(test, same_shop_threshold) if same_shop else set()
    test_candidates = candidates_for(test, band_size, **find)
    test_matched = match_pairs(test, test_candidates, **match)
    duplicates = final_decision(test_matched, theta, test_known)

    # 3. measure
    truth = true_pairs(test)
    pair_quality, pair_completeness, f1_star, fraction = blocking_quality(test_candidates, truth, len(test))
    precision, recall, f1 = pq_pc_f1(duplicates, truth)

    return {"fraction": fraction, "pair_quality": pair_quality, "pair_completeness": pair_completeness,
            "f1_star": f1_star, "precision": precision, "recall": recall, "f1": f1, "theta": theta}


# every bootstrap's numbers; the same seed always gives the same splits
def run_bootstraps(products: list[Product], n_bootstraps: int = 20, band_size: int = 2,
                   seed: int = 0, **switches) -> list[dict[str, float]]:

    rng = random.Random(seed)

    results = []
    for _ in range(n_bootstraps):
        train, test = bootstrap_split(products, rng)
        results.append(one_bootstrap(train, test, band_size, **switches))

    return results


# the mean of every measure over the bootstraps
def average(results: list[dict[str, float]]) -> dict[str, float]:

    return {measure: mean(result[measure] for result in results) for measure in MEASURES}

# the standard deviation of every measure over the bootstraps
def spread(results: list[dict[str, float]]) -> dict[str, float]:

    if len(results) < 2:
        return {measure: 0.0 for measure in MEASURES}
    return {measure: stdev(result[measure] for result in results) for measure in MEASURES}

def main() -> None:

    n_bootstraps = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    band_size = sys.argv[2] if len(sys.argv) > 2 else "2"
    band_size = ALL_PAIRS if band_size == "all" else int(band_size)

    products = load_data(PATH)
    results = run_bootstraps(products, n_bootstraps, band_size)
    avg, sd = average(results), spread(results)

    setting = "all pairs (no LSH)" if band_size is ALL_PAIRS else f"{240 // band_size} bands of {band_size} rows"
    print(f"{n_bootstraps} bootstraps, {setting}")
    print(f"LSH:   fraction of comparisons {avg['fraction']:.3f}  pair quality {avg['pair_quality']:.4f}  "
          f"pair completeness {avg['pair_completeness']:.3f}  F1* {avg['f1_star']:.4f}")
    print(f"final: precision {avg['precision']:.3f}  recall {avg['recall']:.3f}  "
          f"F1 {avg['f1']:.3f} (+- {sd['f1']:.3f})  theta {avg['theta']:.2f}")

if __name__ == "__main__":
    main()
