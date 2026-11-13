from  src.tokens import *
import random

def make_random_numbers(tokens, scores, n=240, seed=8):
    rng = random.Random(seed)
    return [{t: rng.expovariate(scores[t]) for t in tokens} for _ in range(n)]

def minHashing(tokens, random_numbers):
    return [min(r[t] for t in tokens) for r in random_numbers]




