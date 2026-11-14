"""Names for the types that travel through the pipeline.

Every function in src/ states its input and output types with these names,
so a signature reads like a sentence:

    score_pairs(products: list[Product], candidates: set[Pair]) -> PairScores
"""
from typing import Any

# one listing as it comes out of the json: {"shop": ..., "title": ..., "featuresMap": {...}, "modelID": ..., "url": ...}
Product = dict[str, Any]

# a listing as a set of tokens
Tokens = set[str]

# a number for every token (surprise, entropy score, weight, ...)
TokenScores = dict[str, float]

# two listings, by their position in the products list, smaller position first
Pair = tuple[int, int]

# a number for every scored pair
PairScores = dict[Pair, float]

# a pair the matching picked, with its score
Match = tuple[int, int, float]

# what get_stats returns: {"n", "token_freq", "token_shops", "tokenized_products"}
Stats = dict[str, Any]

# one MinHash signature: one number per round
Signature = list[float]
