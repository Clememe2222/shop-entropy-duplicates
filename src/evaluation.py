import itertools

def true_pairs(products):
    
    # 1. Group product indices by their exact model ID using a standard dictionary
    products_by_model = {}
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


def pq_pc_f1(predicted, truth):
    
    # 1. Make themm sets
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

    # 5. F1 Score: The harmonic mean of Pai Quality and Pair Completeness. 
    total_score = pair_quality + pair_completeness
    if total_score > 0:
        f1_score = 2 * (pair_quality * pair_completeness) / total_score
    else:
        f1_score = 0.0
        
    return pair_quality, pair_completeness, f1_score
