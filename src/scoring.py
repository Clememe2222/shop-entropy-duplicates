import math
from src.tokens import tokenize
from src.data import data_load

# The frequency a specifc token across all products
def token_frequency(t,product_tokens):
    counter = 0
    for product in product_tokens:
        if t in product_tokens[product]:
            counter += 1
    return counter

# the surprise of seeing token t in the data
def surprise(t, product_tokens):
    return -math.log2(token_frequency(t, product_tokens) / len(product_tokens))


# shop entropy of token t in shop s
def shop_entropy(t, s, product_tokens):
    
    return
