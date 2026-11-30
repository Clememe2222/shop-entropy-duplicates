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

    # (shop, model code) -> the listings of that shop with that code
    groups = {}
    for i, product in enumerate(products):
        for code in model_codes[i]:
            groups.setdefault((product["shop"], code), []).append(i)

    double_listings = set()
    for listings in groups.values():

        # every pair inside a group has the same shop and a shared code
        for x in range(len(listings)):
            for y in range(x + 1, len(listings)):
                a, b = listings[x], listings[y]

                # Sometimes non-code word can be mistaken by codes like "3dready"
                # The weighted jaccard fixes this by rejecting duplicates in same shop
                if weighted_jaccard(titles[a], titles[b], weights) >= min_similarity:
                    double_listings.add((a, b))

    return double_listings