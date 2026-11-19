"""The pipeline as functions, so every experiment runs exactly the same steps.

    find_candidates   steps 1-3: tokens -> token scores -> MinHash -> LSH
    match_pairs       step 4a:   score the candidates, one-to-one matching between shops
    (decide.final_decision is step 4b: threshold + grouping)
"""
from src.aliases import Match, Pair, Product
from src.decide import best_matching
from src.lsh import LSH
from src.minhash import make_random_numbers, minHashing
from src.scoring import get_stats, score_pairs, scores
from src.tokens import get_all_tokens, kernel_tokens


def find_candidates(products: list[Product], band_size: int = 2) -> set[Pair]:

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
    return LSH(prod_signatures, band_size)


def match_pairs(products: list[Product], candidates: set[Pair]) -> list[Match]:

    # Scoring each pair
    scored_pairs = score_pairs(products, candidates)

    # For each product we track its shop
    stores = {i: prod["shop"] for i, prod in enumerate(products)}

    # The pairs that were found to be most likely duplicates, best first
    return best_matching(scored_pairs, stores)
