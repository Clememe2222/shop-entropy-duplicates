import math
from src.tokens import tokenize_products


########################################################################
#STATS
########################################################################

# We will need a summary of all the products for all the functions
def get_stats(products):
    product_tokens = tokenize_products(products)

    token_freq = {}

    token_freq_shop = {}

    for product, tokens in zip(products, product_tokens):
        shop = product["shop"]

        for t in tokens:
            token_freq[t] = token_freq.get(t,0) + 1
            
            token_freq_shop[(t, shop)] = token_freq_shop.get((t,shop),0) +1

    return({"n": len(products), "token_freq": token_freq, 
            "token_freq_shop": token_freq_shop, "tokenized_products": product_tokens})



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
    return stats["token_freq_shop"][(t,s)]/stats["token_freq"][t]

# entropy
def entropy(t, stats):

    sum = 0

    for key in stats["token_freq_shop"]:

        # only if it is teh token we asked for
        if key[0] == t:
            p = token_prop(t, key[1], stats)
            if p != 0:
                sum += p*math.log2(p)

    #entropy
    return -sum

########################################################################
#SCORE
########################################################################

def score(t, stats):
    return surprise(t, stats) * min(entropy(t, stats), 1)

def scores(tokens, stats):
    return {t:score(t,stats) for t in tokens}