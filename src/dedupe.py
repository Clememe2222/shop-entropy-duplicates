import itertools

from src.aliases import Pair, Product
from src.scoring import get_stats, surprise, weighted_jaccard
from src.tokens import decision_tokens, tokenize_text


# Two listings of ONE shop are a double listing if they share a model code and
# their titles are almost the same.
def same_shop_duplicates(products: list[Product], min_similarity: float = 0.85) -> set[Pair]:

    model_codes, _ = decision_tokens(products)
    titles = [tokenize_text(product["title"], prefixes=False) for product in products]

    # the weight of a title token is its surprise (no entropy: with entropy, the
    # codes that only one shop uses would weigh nothing)
    stats = get_stats(products, titles)
    weights = {token: surprise(token, stats) for token in stats["token_freq"].keys()}

    double_listings = set()
    for a, b in itertools.combinations(range(len(products)), 2):
        same_shop = products[a]["shop"] == products[b]["shop"]
        shared_code = model_codes[a] & model_codes[b] 

        # Sometimes non-code word can be mistaken by codes like "3dready"
        # The weighted jaccard fixes this by rejecting duplicates in same shop
        if same_shop and shared_code and weighted_jaccard(titles[a], titles[b], weights) >= min_similarity:
            double_listings.add((a, b))

    return double_listings