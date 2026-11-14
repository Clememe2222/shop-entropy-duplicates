"""Step 5: how good is the answer. The only place where modelID is read."""
import itertools
from collections.abc import Iterable

from src.aliases import Pair, Product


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
