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
from src.tokens import get_all_tokens, kernel_tokens, featuresMap_numbers, is_code, tokenize_text


def find_candidates(products: list[Product], band_size: int = 2, feature_map: bool = True,
                    shop_entropy: bool = True, weighted: bool = True, prefixes: bool = True,
                    kernel_cutoff: float = 3.0, n_hashes: int = 240) -> set[Pair]:

    # Get stats of products
    if prefixes:
        stats = get_stats(products)
    else:
        stats = get_stats(products, [tokenize_text(product["title"], prefixes=False) for product in products])

    # Get the products as tokens
    tokenized_products = stats["tokenized_products"]

    # Set of all tokens
    all_tokens = get_all_tokens(tokenized_products)

    # Dictionary of scores for each token
    token_scores = scores(all_tokens, stats, shop_entropy)

    # ID (position in products) -> that product's kernel tokens
    kernelized_products = {}
    for i in range(len(tokenized_products)):
        kernelized_products[i] = kernel_tokens(tokenized_products[i], token_scores, kernel_cutoff)

    if feature_map:
        feature_map_numbers = []
        for product in products:
            product_numbers = set()
            for value in product["featuresMap"].values():
                product_numbers |= featuresMap_numbers(value)
            feature_map_numbers.append(product_numbers)

        number_scores = scores(get_all_tokens(feature_map_numbers), get_stats(products, feature_map_numbers), shop_entropy)

        for i in kernelized_products:
            if not any(is_code(token) for token in kernelized_products[i]):
                kernelized_products[i] |= {t for t in feature_map_numbers[i] if number_scores[t] > kernel_cutoff}

        token_scores = {**token_scores, **number_scores}

    # Vocabulary = every kernel token of every product
    vocab = set()
    for i in kernelized_products:
        vocab |= kernelized_products[i]

    # switched off (weighted=False): every kernel token weighs the same
    if not weighted:
        token_scores = {t: 1.0 for t in vocab}
    
    # Random numbers are generated only one time, shared by all products
    random_numbers = make_random_numbers(sorted(vocab), token_scores, n=n_hashes)

    # Create a dictionary with the signatures for each product
    prod_signatures = {}
    for k in kernelized_products:
        if len(kernelized_products[k]) > 0:
            prod_signatures[k] = minHashing(kernelized_products[k], random_numbers)

    # LSH
    shops = {i: product["shop"] for i, product in enumerate(products)}
    return LSH(prod_signatures, band_size, shops)


def match_pairs(products: list[Product], candidates: set[Pair], code_rule: bool = True,
                one_to_one: bool = True) -> list[Match]:

    # Scoring each pair
    scored_pairs = score_pairs(products, candidates, code_rule)

    # switched off: keep every scored pair, best first
    if not one_to_one:
        ranked = sorted(scored_pairs.items(), key=lambda item: (-item[1], item[0]))
        return [(min(a, b), max(a, b), score) for (a, b), score in ranked]
    
    # For each product we track its shop
    stores = {i: prod["shop"] for i, prod in enumerate(products)}

    # The pairs that were found to be most likely duplicates, best first
    return best_matching(scored_pairs, stores)
