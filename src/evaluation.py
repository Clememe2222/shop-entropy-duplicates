"""Step 5: how good is the answer. The only place where modelID is read.

    true_pairs          the real duplicates
    pq_pc_f1            precision / recall / F1 of a set of pairs
    blocking_quality    pair quality, pair completeness, F1* and fraction of comparisons of LSH
    bootstrap_split     one bootstrap: ~63% training products, the rest test products
    tune_theta          the threshold with the best F1 on training data
"""
import itertools
import random
from collections.abc import Iterable

from src.aliases import Match, Pair, Product
from src.decide import final_decision


# all pairs of products with the same model ID
def true_pairs(products: list[Product]) -> set[Pair]:

    # 1. Group product indices by their exact model ID using a standard dictionary
    products_by_model: dict[str, list[int]] = {}
    for index, product in enumerate(products):
        model_id = product["modelID"]
        # setdefault creates an empty list if the key doesn't exist yet, then appends
        products_by_model.setdefault(model_id, []).append(index)

    # 2. Generate all 2-item combinations for products that share a model ID
    actual_duplicate_pairs = set()
    for product_indices in products_by_model.values():

        # itertools.combinations([1, 2, 3], 2) generates (1,2), (1,3), and (2,3)
        for pair in itertools.combinations(product_indices, 2):
            actual_duplicate_pairs.add(pair)

    return actual_duplicate_pairs


# returns (pair quality, pair completeness, F1)
def pq_pc_f1(predicted: Iterable[Pair], truth: Iterable[Pair]) -> tuple[float, float, float]:

    # 1. Make them sets
    predicted_set = set(predicted)
    truth_set = set(truth)

    # 2. True Positives: The pairs that are in BOTH the predictions and the answer key
    correctly_predicted_pairs = len(predicted_set & truth_set)

    # 3. Pair Quality: Out of all the pairs we guessed, how many were correct?
    if len(predicted_set) > 0:
        pair_quality = correctly_predicted_pairs / len(predicted_set)
    else:
        pair_quality = 0.0

    # 4. Pair Completeness: Out of all the true duplicates, how many did we find?
    if len(truth_set) > 0:
        pair_completeness = correctly_predicted_pairs / len(truth_set)
    else:
        pair_completeness = 0.0

    # 5. F1 Score: The harmonic mean of Pair Quality and Pair Completeness.
    total_score = pair_quality + pair_completeness
    if total_score > 0:
        f1_score = 2 * (pair_quality * pair_completeness) / total_score
    else:
        f1_score = 0.0

    return pair_quality, pair_completeness, f1_score


# How good is the LSH step on its own? Returns
#   pair quality        duplicates among the candidates / comparisons made
#   pair completeness   duplicates among the candidates / all true duplicates
#   F1*                 harmonic mean of the two
#   fraction            comparisons made / all possible comparisons
# Every candidate pair counts as one comparison.
def blocking_quality(candidates: set[Pair], truth: set[Pair],
                     n_products: int) -> tuple[float, float, float, float]:

    pair_quality, pair_completeness, f1_star = pq_pc_f1(candidates, truth)

    possible_comparisons = n_products * (n_products - 1) / 2
    fraction = len(candidates) / possible_comparisons 

    return pair_quality, pair_completeness, f1_star, fraction


# One bootstrap: draw as many products as there are, with replacement.
# The distinct products drawn (about 63%) are the training set, the others the test set.
def bootstrap_split(products: list[Product],
                    rng: random.Random) -> tuple[list[Product], list[Product]]:

    n = len(products)
    drawn = {rng.randrange(n) for _ in range(n)}

    train = [products[i] for i in range(n) if i in drawn]
    test = [products[i] for i in range(n) if i not in drawn]

    return train, test


# every threshold we try: 0.10, 0.11, ..., 0.60
THETAS: list[float] = [round(0.10 + 0.01 * i, 2) for i in range(51)]


# The theta with the best F1 on training data.
# The F1-against-theta curve is jagged on a small sample, so each point is first
# averaged with its neighbours (window points on each side); picking the raw
# maximum would fit the noise.
def tune_theta(matched_pairs: list[Match], known_pairs: set[Pair], truth: set[Pair],
               window: int = 4) -> float:

    f1 = [pq_pc_f1(final_decision(matched_pairs, theta, known_pairs), truth)[2] for theta in THETAS]

    smooth_f1 = []
    for i in range(len(f1)):
        neighbours = [f1[min(max(j, 0), len(f1) - 1)] for j in range(i - window, i + window + 1)]
        smooth_f1.append(sum(neighbours) / len(neighbours))

    best = max(range(len(THETAS)), key=lambda i: smooth_f1[i])

    return THETAS[best]