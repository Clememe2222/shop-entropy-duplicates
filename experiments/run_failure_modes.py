"""
Where the method fails: the duplicates of every test set, split by their model codes.

    shared code         both listings write the same model code
    missing code        at least one of the two listings has no model code
    different codes     both have codes, but none in common (the code rule vetoes them)
    same shop           both listings come from one shop (found by the same-shop step)

For every group: its share of the duplicates, how many of them the method finds, and how many
wrong pairs it reports per test set. Uses the same splits as the other experiments (same seed).
It also lists, on the whole data set, how the codes of the "different codes" duplicates differ.

Run from the project root:   python -m experiments.run_failure_modes  [n_bootstraps]  [band_size]
Writes results/failure_modes.csv
"""
import csv
import random
import re
import sys
from collections import Counter
from pathlib import Path

from experiments.run_bootstrap import candidates_for
from src.data import load_data
from src.decide import final_decision
from src.dedupe import same_shop_duplicates
from src.evaluation import bootstrap_split, true_pairs, tune_theta
from src.pipeline import match_pairs
from src.tokens import decision_tokens

ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / "data" / "TVs-all-merged.json"
RESULTS = ROOT / "results"
GROUPS = ["shared code", "missing code", "different codes", "same shop"]


# the group of a pair of listings a and b
def group(products, codes, a, b) -> str:
    if products[a]["shop"] == products[b]["shop"]:
        return "same shop"
    if codes[a] & codes[b]:
        return "shared code"
    if codes[a] and codes[b]:
        return "different codes"
    return "missing code"


# the duplicates the full method reports on one test set (as in run_bootstrap.one_bootstrap)
def found_duplicates(train, test, band_size) -> set:
    theta = tune_theta(match_pairs(train, candidates_for(train, band_size)), same_shop_duplicates(train),
                       true_pairs(train))
    matched = match_pairs(test, candidates_for(test, band_size))
    return {tuple(sorted(pair)) for pair in final_decision(matched, theta, same_shop_duplicates(test))}


# how the codes of two listings differ: only in - / or case, or one is the other plus a suffix
def how_codes_differ(codes_a, codes_b) -> str:
    plain_a = {re.sub(r"[-/]", "", c.lower()) for c in codes_a}
    plain_b = {re.sub(r"[-/]", "", c.lower()) for c in codes_b}
    if plain_a & plain_b:
        return "only hyphen, slash or case"
    if any(x.startswith(y) or y.startswith(x) for x in plain_a for y in plain_b):
        return "suffix"
    return "other"


def main() -> None:

    n_bootstraps = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    band_size = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    products = load_data(PATH)
    rng = random.Random(0)

    # 1. count, per group, the true duplicates, the ones found, and the wrong pairs reported
    duplicates, found, wrong = Counter(), Counter(), Counter()
    for _ in range(n_bootstraps):
        train, test = bootstrap_split(products, rng)
        codes, _ = decision_tokens(test)
        truth = {tuple(sorted(pair)) for pair in true_pairs(test)}
        reported = found_duplicates(train, test, band_size)

        for a, b in truth:
            duplicates[group(test, codes, a, b)] += 1
            if (a, b) in reported:
                found[group(test, codes, a, b)] += 1
        for a, b in reported - truth:
            wrong[group(test, codes, a, b)] += 1

    rows = []
    for g in GROUPS:
        rows.append({
            "group": g,
            "share_of_duplicates": duplicates[g] / sum(duplicates.values()),
            "found": found[g] / duplicates[g] if duplicates[g] else 0.0,
            "wrong_pairs_per_test_set": wrong[g] / n_bootstraps,
        })
        print(f"{g:16s} share {rows[-1]['share_of_duplicates']:.1%}  found {rows[-1]['found']:.1%}  "
              f"wrong pairs per test set {rows[-1]['wrong_pairs_per_test_set']:.1f}")

    # 2. the "different codes" duplicates on the whole data set: how do their codes differ?
    codes, _ = decision_tokens(products)
    kinds = Counter(how_codes_differ(codes[a], codes[b]) for a, b in true_pairs(products)
                    if group(products, codes, a, b) == "different codes")
    print("different codes, whole data set:", dict(kinds))

    # 3. save
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "failure_modes.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("written:", RESULTS / "failure_modes.csv")


if __name__ == "__main__":
    main()
