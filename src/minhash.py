from  src.tokens import *
import math
import random

def make_random_numbers(tokens, scores, n=240, seed=0):
    rng = random.Random(seed)
    return [{t: -math.log(1.0 - rng.random()) / scores[t] for t in tokens}
            for _ in range(n)]


def token_to_number(t, p=2**61 - 1):
    return int.from_bytes(t.encode("utf-8"), "big") % p

def hash_tokens(tokens):

    return {k : token_to_number(k) for k in tokens}

def minHashing(tokenized_product, tokens):
    
    return min([hash_tokens(tokens)[token] for token in tokenized_product])


