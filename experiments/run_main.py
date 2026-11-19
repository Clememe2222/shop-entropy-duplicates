"""The whole pipeline once, on the whole data set (a quick look, not the evaluation).

    0. dedupe.py      double listings inside a shop: found, set aside, recalled in step 4
    1. tokens.py      tokenise the titles
    2. scoring.py     score the tokens (surprise x entropy)
    3. minhash.py     signature of every product from its kernel tokens
       lsh.py         candidate pairs
    4. scoring.py     score every candidate pair
       decide.py      one-to-one matching between shops, threshold, grouping
    5. evaluation.py  F1 against the model IDs

Run from the project root:   python -m experiments.run_main

The evaluation asked for in the assignment is in run_bootstrap.py and run_lsh_curve.py.
"""
from pathlib import Path

from src.data import load_data
from src.decide import final_decision
from src.dedupe import same_shop_duplicates
from src.evaluation import blocking_quality, pq_pc_f1, true_pairs
from src.pipeline import find_candidates, match_pairs

PATH = Path(__file__).resolve().parent.parent / "data" / "TVs-all-merged.json"

# a matched pair needs at least this score to count as a duplicate
THETA = 0.28


def main() -> None:

    # Loads the data: [Dict 1, Dict 2,...] one entry per product
    products = load_data(PATH)

    # Double listings inside a shop: found now, set aside, recalled at the end
    double_listings = same_shop_duplicates(products)

    # LSH
    candidates = find_candidates(products)

    # The pairs that were found to be most likely duplicates
    matched_pairs = match_pairs(products, candidates)

    # Our final set of dupes (the double listings join their product here)
    duplicates = final_decision(matched_pairs, THETA, double_listings)

    # The set of all true pairs of products
    truth = true_pairs(products)

    pair_quality, pair_completeness, f1_star, fraction = blocking_quality(candidates, truth, len(products))
    precision, recall, f1 = pq_pc_f1(duplicates, truth)

    print(f"LSH:   fraction of comparisons {fraction:.3f}  pair quality {pair_quality:.4f}  "
          f"pair completeness {pair_completeness:.3f}  F1* {f1_star:.4f}")
    print(f"final: precision {precision:.3f}  recall {recall:.3f}  F1 {f1:.3f}   (theta = {THETA}, whole data set)")


if __name__ == "__main__":
    main()
