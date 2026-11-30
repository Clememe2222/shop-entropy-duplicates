"""
The numbers about the data set that the paper reports.

Run from the project root:   python -m experiments.describe_data
"""
import random
from collections import Counter
from pathlib import Path
from statistics import mean

from src.data import load_data
from src.evaluation import bootstrap_split, true_pairs
from src.tokens import tokenize_text

ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / "data" / "TVs-all-merged.json"


def main() -> None:

    products = load_data(PATH)
    n = len(products)
    duplicates = true_pairs(products)
    same_shop = [(a, b) for a, b in duplicates if products[a]["shop"] == products[b]["shop"]]

    print("listings:", n)
    print("listings per shop:", dict(Counter(product["shop"] for product in products)))
    print("possible pairs:", n * (n - 1) // 2)
    print("duplicate pairs:", len(duplicates), " of which within one shop:", len(same_shop))

    # how common 1080p is (it becomes a code when codes may have 5 characters)
    print("titles with the token 1080p:", sum("1080p" in tokenize_text(p["title"], prefixes=False) for p in products))

    # share of the listings in the training set (the same splits as the experiments)
    rng = random.Random(0)
    shares = [len(bootstrap_split(products, rng)[0]) / n for _ in range(50)]
    print(f"training set: {mean(shares):.1%} of the listings on average (50 bootstraps)")


if __name__ == "__main__":
    main()
