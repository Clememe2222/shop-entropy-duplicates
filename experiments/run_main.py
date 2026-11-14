"""The whole pipeline, start to finish.

    0. dedupe.py      double listings inside a shop: found, set aside, recalled in step 4
    1. tokens.py      tokenise the titles
    2. scoring.py     score the tokens (surprise x entropy)
    3. minhash.py     signature of every product from its kernel tokens
       lsh.py         candidate pairs
    4. scoring.py     score every candidate pair
       decide.py      one-to-one matching between shops, threshold, grouping
    5. evaluation.py  F1 against the model IDs

Run from the project root:   python -m experiments.run_main
"""
from pathlib import Path

from src.aliases import Pair, Product
from src.data import load_data
from src.decide import best_matching, final_decision
from src.dedupe import same_shop_duplicates
from src.evaluation import pq_pc_f1, true_pairs
from src.lsh import LSH
from src.minhash import make_random_numbers, minHashing
from src.scoring import get_stats, score_pairs, scores
from src.tokens import get_all_tokens, kernel_tokens

PATH = Path(__file__).resolve().parent.parent / "data" / "TVs-all-merged.json"

# a matched pair needs at least this score to count as a duplicate
THETA = 0.1




def find_candidates(products: list[Product]) -> set[Pair]:

    # Get stats of products
    stats = get_stats(products)

    # Get the products as tokens
    tokenized_products = stats["tokenized_products"]

    # Set of all tokens
    all_tokens = get_all_tokens(tokenized_products)

    # Dictionary of scores for each token
    token_scores = scores(all_tokens, stats)

    # ID (position in products) -> that product's kernel tokens
    kernelized_products = {}
    for i in range(len(tokenized_products)):
        kernelized_products[i] = kernel_tokens(tokenized_products[i], token_scores)

    # Vocabulary = every kernel token of every product
    vocab = set()
    for i in kernelized_products:
        vocab |= kernelized_products[i]

    # Random numbers are generated only one time, shared by all products
    random_numbers = make_random_numbers(sorted(vocab), token_scores)

    # Create a dictionary with the signatures for each product
    prod_signatures = {}
    for k in kernelized_products:
        if len(kernelized_products[k]) > 0:
            prod_signatures[k] = minHashing(kernelized_products[k], random_numbers)

    # LSH
    return LSH(prod_signatures)


def find_duplicates(products: list[Product], candidates: set[Pair], theta: float,
                    known_pairs: set[Pair]) -> set[Pair]:

    # Scoring each pair
    scored_pairs = score_pairs(products, candidates)

    # For each product we track its shop
    stores = {i: prod["shop"] for i, prod in enumerate(products)}

    # The pairs that were found to be most likely duplicates
    matched_pairs = best_matching(scored_pairs, stores)

    # Our final set of dupes (the double listings join their product here)
    return final_decision(matched_pairs, theta, known_pairs)


def main() -> None:

    # Loads the data: [Dict 1, Dict 2,...] one entry per product
    products = load_data(PATH)

    # Double listings inside a shop: found now, set aside, recalled at the end
    double_listings = same_shop_duplicates(products)

    candidates = find_candidates(products)
    duplicates = find_duplicates(products, candidates, THETA, double_listings)

    # The set of all true pairs of products
    truth = true_pairs(products)

    # final score
    F1 = pq_pc_f1(duplicates, truth)[2]

    print(F1)


if __name__ == "__main__":
    main()
