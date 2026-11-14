"""Step 3a: weighted MinHash.

Every round, every token draws a random number; tokens with a higher score tend
to draw smaller numbers. A listing keeps the smallest number among its tokens.
Two listings keep the same number with probability equal to their weighted
Jaccard similarity.
"""
import random

from src.aliases import Signature, Tokens, TokenScores


# n rounds of random numbers, one number per token per round
# Random numbers are generated only one time, shared by all products
def make_random_numbers(tokens: list[str], scores: TokenScores,
                        n: int = 240, seed: int = 8) -> list[dict[str, float]]:

    rng = random.Random(seed)

    return [{t: rng.expovariate(scores[t]) for t in tokens} for _ in range(n)]


# the signature of one listing: its smallest number in every round
def minHashing(tokens: Tokens, random_numbers: list[dict[str, float]]) -> Signature:

    return [min(r[t] for t in tokens) for r in random_numbers]
