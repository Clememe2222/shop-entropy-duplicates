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
    """
    Finds the optimal one-to-one product matching between different shops.
    Runs the Hungarian Algorithm on every pair of shops to prevent a single
    store from claiming the same product twice.

    pair_scores: the score of every candidate pair (scoring.score_pairs)
    shop:        {product: its shop}
    """

    # 1. Group candidates into "Store vs Store" battles (e.g., Amazon vs BestBuy)
    shop_battles: dict[tuple[str, str], list[Match]] = {}
    for (prod_a, prod_b), pair_score in pair_scores.items():
        shop_a = shop[prod_a]
        shop_b = shop[prod_b]

        # Alphabetize shops so (BestBuy, Amazon) and (Amazon, BestBuy) go into the same bucket
        if shop_a > shop_b:
            prod_a, prod_b = prod_b, prod_a
            shop_a, shop_b = shop_b, shop_a

        shop_battles.setdefault((shop_a, shop_b), []).append((prod_a, prod_b, pair_score))

    master_winning_list = []

    # 2. Set up the grid for every pair of stores (for 4 stores: 4 choose 2 = 6 rounds)
    for list_candidates in shop_battles.values():

        # Gather the unique products to make our grid
        # We use a set to remove dupes and then sorted to make it a list for consistency
        shop_a_products = sorted({a for a, b, score in list_candidates})
        shop_b_products = sorted({b for a, b, score in list_candidates})

        # Map the actual product IDs to matrix row/column numbers (0, 1, 2...)
        row_map = {prod_id: row_num for row_num, prod_id in enumerate(shop_a_products)}
        col_map = {prod_id: col_num for col_num, prod_id in enumerate(shop_b_products)}

        # Build the grid out of pure zeros
        score_grid = np.zeros((len(shop_a_products), len(shop_b_products)))

        # Fill in the cells with the scores from our candidates
        for prod_a, prod_b, score in list_candidates:
            score_grid[row_map[prod_a], col_map[prod_b]] = score

        # 3. Run the Hungarian Algorithm to find the perfect 1-to-1 matches
        winning_rows, winning_cols = linear_sum_assignment(score_grid, maximize=True)

        # 4. Save the winning pairs, tossing out any zeros
        for row, col in zip(winning_rows, winning_cols):
            winning_score = float(score_grid[row, col])

            if winning_score > 0:
                winner_a = shop_a_products[row]
                winner_b = shop_b_products[col]

                # We put the smaller prod ID first, it is consistent later
                master_winning_list.append((min(winner_a, winner_b), max(winner_a, winner_b), winning_score))

    # 5. Sort the massive master list from highest score to lowest
    # (lambda match: match[2] means sort by the 3rd item in the tuple: the score)
    return sorted(master_winning_list, key=lambda match: match[2], reverse=True)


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
