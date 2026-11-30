"""Step 2: numbers for tokens, and one number for a pair of listings.

    STATS         get_stats                      counts every score needs
    SURPRISE      surprise                       rare tokens are surprising
    ENTROPY       entropy                        tokens spread over the shops have high entropy
    SCORE         score / scores                 surprise x min(entropy, 1)   -> used by MinHash + LSH
    PAIR SCORE    token_weights / score_pairs    one score per candidate pair -> used by decide.py
"""
import math
from typing import Optional

from src.aliases import Pair, PairScores, Product, Stats, Tokens, TokenScores
from src.tokens import decision_tokens, tokenize_products

########################################################################
# STATS
########################################################################

# We will need a summary of all the products for all the functions
# product_tokens: the tokens of every product; the title tokens are used if it is not given
def get_stats(products: list[Product], product_tokens: Optional[list[Tokens]] = None) -> Stats:

    if product_tokens is None:
        product_tokens = tokenize_products(products)

    # token: in how many products it appears
    token_freq: dict[str, int] = {}

    # token: {shop: count}
    token_shops: dict[str, dict[str, int]] = {}

    for product, tokens in zip(products, product_tokens):
        shop = product["shop"]

        for t in tokens:
            token_freq[t] = token_freq.get(t, 0) + 1
            shops = token_shops.setdefault(t, {})
            shops[shop] = shops.get(shop, 0) + 1

    return {"n": len(products), "token_freq": token_freq,
            "token_shops": token_shops, "tokenized_products": product_tokens}


########################################################################
# SURPRISE
########################################################################

# the surprise of seeing token t in the data
def surprise(t: str, stats: Stats) -> float:

    return -math.log2(stats["token_freq"][t] / stats["n"])


########################################################################
# ENTROPY
########################################################################

# how evenly token t is spread over the shops (0 = only one shop has it)
def entropy(t: str, stats: Stats) -> float:

    shops = stats["token_shops"][t]
    total = stats["token_freq"][t]

    h = 0.0
    for shop in shops:
        p = shops[shop] / total
        h -= p * math.log2(p)

    return h


########################################################################
# SCORE
########################################################################

def score(t: str, stats: Stats, shop_entropy: bool = True) -> float:

    if not shop_entropy:
        return surprise(t, stats)
    return surprise(t, stats) * min(entropy(t, stats), 1)


def scores(tokens: Tokens, stats: Stats, shop_entropy: bool = True) -> TokenScores:

    return {t: score(t, stats, shop_entropy) for t in tokens}


########################################################################
# PAIR SCORE
########################################################################

# weight of every token for the dupe find part: its surprise
def token_weights(products: list[Product], product_tokens: Optional[list[Tokens]] = None) -> TokenScores:

    stats = get_stats(products, product_tokens)
    return {t: surprise(t, stats) for t in stats["token_freq"]}


# weight of the shared words / weight of all the words
def weighted_jaccard(a: Tokens, b: Tokens, weights: TokenScores) -> float:

    union = sum(weights[t] for t in a | b)
    if union == 0:
        return 0.0

    return sum(weights[t] for t in a & b) / union


# Each candidate pair gets one score:
#   same shop, or both have model codes but none shared   -> skipped (never a duplicate)
#   they share a model code                               -> 1 + jaccard  (always beats a pair without one)
#   otherwise just the jaccard weight                     -> jaccard (between 0 and 1)
def score_pairs(products: list[Product], candidates: set[Pair], code_rule: bool = True) -> PairScores:

    codes, tokens = decision_tokens(products)

    # switched off: the codes become ordinary tokens (lower case, without - and /)
    if not code_rule:
        tokens = [t | {c.lower().replace("-", "").replace("/", "") for c in cs} for t, cs in zip(tokens, codes)]
        codes = [set() for _ in codes]

    weights = token_weights(products, product_tokens=tokens)

    pair_scores = {}
    for a, b in candidates:
        same_shop = products[a]["shop"] == products[b]["shop"]
        shared_codes = codes[a] & codes[b]
        conflicting_codes = codes[a] and codes[b] and not shared_codes

        if same_shop or conflicting_codes:
            continue  # we continue instead of setting it to 0 because these pairs will be useless
        elif shared_codes:
            pair_scores[(a, b)] = 1 + weighted_jaccard(tokens[a], tokens[b], weights)
        else:
            pair_scores[(a, b)] = weighted_jaccard(tokens[a], tokens[b], weights)

    return pair_scores