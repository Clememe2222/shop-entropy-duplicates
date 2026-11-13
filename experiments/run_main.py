from pathlib import Path


from src.data import load_data
from  src.tokens import *
from src.scoring import *
from src.minhash import *
from src.lsh import LSH
from src.decide import *
from src.evaluation import *


PATH = Path(__file__).resolve().parent.parent / "data" / "TVs-all-merged.json"

# Loads the data: [Dict 1, Dict 2,...] one entrance per product
products = load_data(PATH) 

# Get stats of products
stats = get_stats(products)

# Get the products as tokens
tokenized_products = stats["tokenized_products"]

# Dictionary of all tokens
all_tokens = get_all_tokens(tokenized_products)

# Dictionary of scores for each token
token_scores = scores(all_tokens, stats)

# ID (position in products) -> that product's kernel token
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

#LSH
candidates = LSH(prod_signatures, tokenized_products)

# Scoring each pair
scored_pairs = score_pairs(products, candidates)

# For each product we track its shop
stores = {i: prod["shop"] for i, prod in enumerate(products)}

# The pairs that were found to be most likely duplicates
matched_pairs = best_matching(products, stores, candidates)

# Our final list of dupes
duplicates = final_decision(matched_pairs, 0.1)

# A list of tuples of all true pairs of prducts
truth = true_pairs(products)

# final score
F1 = pq_pc_f1(duplicates, truth)[2]

print(F1)

