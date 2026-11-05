import math
from src.tokens import tokenize_products

########################################################################
#SURPRISE
########################################################################

# The frequency a specifc token across all products
def token_frequency(t, products):
    product_tokens = tokenize_products(products)
    counter = 0
    for product in product_tokens:
        if t in product:
            counter += 1
    return counter

# the surprise of seeing token t in the data
def surprise(t, products):
    product_tokens = tokenize_products(products)

    return -math.log2(token_frequency(t, products)/ len(product_tokens))


########################################################################
#ENTROPY
########################################################################

# frequency of token t in shop s
def token_frequency_shop(t, s, products):

    product_tokens = tokenize_products(products)

    counter = 0
    for i in range(0, len(product_tokens)):
        if t in product_tokens[i] and products[i]["shop"] == s:
            counter += 1
    return counter

# porportion of token t in shop s   
def token_prop(t, s, products):
    #shops = {shop for shop in products["shop"]}
    return token_frequency_shop(t,s, products)/token_frequency(t, products)

# entropy
# VEEEEERY SLOW NEED TO IMPROVE IT
def entropy(t, products):

    entropy = 0
    print(len(products))
    for i in range(0, len(products)):
        shop = products[i]["shop"]
        p = token_prop(t, shop, products)
        if p != 0:
            entropy += p*math.log2(p)

    return entropy

########################################################################
#SCORE
########################################################################

def score(t, products):
    return surprise(t, products) * min(entropy(t, products), 1)