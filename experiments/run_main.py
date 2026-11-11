from src.data import load_data
from  src.tokens import *
from src.scoring import *
from src.minhash import *
from src.lsh import LSH


# TODO make the path more flexible
PATH = "/Users/clementeconcha/Erasmus Rotterdam/Text Mining and Recommender Systems/shop-entropy-duplicates/data/TVs-all-merged.json"

# Loads the data: [Dict 1, Dict 2,...] one entrance per product
products = load_data(PATH) 

# Get stats of products
stats = get_stats(products)

# Get the products as tokens
tokenized_products = stats["tokenized_products"]

# Dictionary of all tokens
all_tokens = get_all_tokens(tokenized_products)

# Dictionary of scores for each token
token_scores = scores(all_tokens)

# Get useful tokens
important_tokens = kernel_tokens(all_tokens, token_scores)

# Distill the products to their most important tokens
kernelized_products = []
for tokenized_product in tokenized_products:
    kernelized_products.append(token for token in tokenized_product if token in important_tokens)

# Create a dictionary with the signatures for each product
prod_signatures = {}
for kernelized_prod in kernelized_products:

    # We generate the random numbers to do the minHashing
    random_numbers = make_random_numbers(kernelized_prod, scores)
    # Find the minHash
    minhashes = minHashing(kernelized_prod, random_numbers)
    # Add to dic
    prod_signatures[kernelized_prod] = minhashes

#LSH
duplicates = LSH(prod_signatures, tokenized_products)

print(duplicates)


