"""Step 4: which scored pairs are duplicates.

    best_matching     between every two shops, the one-to-one matching with the best total score
    final_decision    keep the matches above theta, add the double listings set aside by
                      dedupe.py, and close everything into products (A=B, B=C -> A=C)
"""
import itertools
from collections.abc import Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment  # Hungarian algorithm

from src.aliases import Match, Pair, PairScores

def best_matching(pair_scores: PairScores, shop: dict[int, str]) -> list[Match]:

    # (product, shop) -> this product already has a partner in that shop
    taken: set[tuple[int, str]] = set()

    matched_pairs = []

    # Best pairs first
    for (a, b), score in sorted(pair_scores.items(), key=lambda item: (-item[1], item[0])):

        # Skip the pair if one of the two already has a partner in the other's shop
        if (a, shop[b]) in taken or (b, shop[a]) in taken:
            continue

        taken.add((a, shop[b]))
        taken.add((b, shop[a]))
        matched_pairs.append((min(a, b), max(a, b), score))

    return matched_pairs

def final_decision(matched_pairs: list[Match], theta: float,
                   known_pairs: Iterable[Pair] = ()) -> set[Pair]:
    """
    Groups matched pairs into unified products using a threshold and transitivity.

    If product A == B, and B == C, then A == C. This uses a Union-Find algorithm
    to connect these chains across multiple shops.

    matched_pairs: output of best_matching, sorted from highest score to lowest
    theta:         a match needs at least this score
    known_pairs:   pairs already known to be duplicates (the double listings found
                   by dedupe.py); they join their product's group whatever theta is
    """
    parent_map: dict[int, int] = {}

    def find_root(product_id: int) -> int:
        """Finds the 'root' or main bucket this product belongs to."""
        # setdefault makes sure that if a product is completely new,
        # it starts out as its own root.
        while parent_map.setdefault(product_id, product_id) != product_id:

            # We permanently modify the dictionary so that in the next iteration
            # lookup is easier
            parent_map[product_id] = parent_map[parent_map[product_id]]
            product_id = parent_map[product_id]
        return product_id

    # 1. Connect pairs that pass the threshold
    for prod_a, prod_b, score in matched_pairs:

        if score < theta:
            # Since our list of matches is sorted highest-to-lowest,
            # once we hit a bad score, we can safely stop checking the rest!
            break

        # Union: Find the root buckets for both products, and merge them
        root_a = find_root(prod_a)
        root_b = find_root(prod_b)
        parent_map[root_b] = root_a

    # 1b. Recall the pairs that were set aside before LSH
    for prod_a, prod_b in known_pairs:
        root_a = find_root(prod_a)
        root_b = find_root(prod_b)
        parent_map[root_b] = root_a

    # 2. Group all products by their shared root bucket using a standard dictionary
    product_clusters: dict[int, list[int]] = {}
    for product_id in parent_map:
        root = find_root(product_id)
        # setdefault creates an empty list if the bucket doesn't exist yet
        product_clusters.setdefault(root, []).append(product_id)

    # 3. Generate all 1-to-1 combinations within each bucket
    final_duplicate_pairs = set()
    for cluster in product_clusters.values():

        # Sort the cluster so pairs are always formatted as (smaller_id, larger_id)
        sorted_cluster = sorted(cluster)

        for pair in itertools.combinations(sorted_cluster, 2):
            final_duplicate_pairs.add(pair)

    return final_duplicate_pairs
