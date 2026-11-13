import math
from src.tokens import tokenize_products, decision_tokens


########################################################################
#STATS
########################################################################

# We will need a summary of all the products for all the functions
def get_stats(products, product_tokens = None):

    if product_tokens is None:
        product_tokens = tokenize_products(products)
    
    token_freq = {}

    # token: {shop: count}
    token_shops = {} 

    for product, tokens in zip(products, product_tokens):
        shop = product["shop"]

        for t in tokens:
            token_freq[t] = token_freq.get(t,0) + 1
            shops = token_shops.setdefault(t, {})
            shops[shop] = shops.get(shop, 0) + 1

    return({"n": len(products), "token_freq": token_freq, 
            "token_shops": token_shops, "tokenized_products": product_tokens})



########################################################################
#SURPRISE
########################################################################

# The frequency a specifc token across all products
def token_frequency(t, stats):
 
    return stats["token_freq"][t]

# the surprise of seeing token t in the data
def surprise(t, stats):

    return -math.log2(stats["token_freq"][t]/ stats["n"])


########################################################################
#ENTROPY
########################################################################

# frequency of token t in shop s
def token_frequency_shop(t, s, stats):
    return stats["token_freq_shop"][(t,s)]

# porportion of token t in shop s   
def token_prop(t, s, stats):
    #shops = {shop for shop in products["shop"]}
    return stats["token_shops"][t][s]/stats["token_freq"][t]

# entropy
def entropy(t, stats):
    shops = stats["token_shops"][t]

    total = stats["token_freq"][t]
    h = 0

    for shop in shops:
        p = shops[shop] / total
        h -= p * math.log2(p)
    return h

########################################################################
#SCORE
########################################################################

def score(t, stats):
    return surprise(t, stats) * min(entropy(t, stats), 1)

def scores(tokens, stats):
    return {t:score(t,stats) for t in tokens}

########################################################################
#PAIR SCORE 
########################################################################
# surprise/score of every word for the dupe find part
def token_weights(products, product_tokens = None, entropy=True):
    
    stats = get_stats(products, product_tokens)

    weights = {}
    for t in stats["token_freq"]:
        if not entropy:
            weights[t] = surprise(t, stats)
        else:
            weights[t] = score(t, stats)
    return weights


# weight of the shared words / weight of all the words
def weighted_jaccard(a, b, weights):
    union = sum(weights[t] for t in a | b)
    if union == 0:
        return 0.0
    return sum(weights[t] for t in a & b) / union


# Each candidate pair gets one score:
#   same shop, or both have model codes but none shared   -> skipped (never a duplicate)
#   they share a model code                               -> 1 + jaccard  (always beats a pair without one)
#   otherwise just the jaccard weight                     -> jaccard (between 0 and 1)
def score_pairs(products, candidates):
    codes, tokens = decision_tokens(products)
    weights = token_weights(products, product_tokens=tokens)

    pair_scores = {}
    for a, b in candidates:
        same_shop = products[a]["shop"] == products[b]["shop"]
        shared_codes = codes[a] & codes[b]
        conflicting_codes = codes[a] and codes[b] and not shared_codes

        if same_shop or conflicting_codes:
            continue # we continue instead of setting it to 0 because this pairs will be useless                                  
        elif shared_codes:
            pair_scores[(a, b)] = 1 + weighted_jaccard(tokens[a], tokens[b], weights)
        else:
            pair_scores[(a, b)] = weighted_jaccard(tokens[a], tokens[b], weights)

    return pair_scores

