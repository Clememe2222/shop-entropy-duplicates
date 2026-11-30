"""Step 3b: LSH. Listings whose signatures agree on a whole band become candidates."""
from src.aliases import Pair, Signature


# prod_signatures: {product: its signature}
# band_size has to be a divisor of the signature length (240)
def LSH(prod_signatures: dict[int, Signature], band_size: int = 100, shops: dict[int, str] | None = None) -> set[Pair]:
    signature_length = len(next(iter(prod_signatures.values())))

    buckets = {}

    for b in range(0, signature_length // band_size):
        bucket: dict[tuple, set[int]] = {}  # To hold this band's bucket

        for p in prod_signatures:

            # all positions of the signature we consider for this band
            band_loc = range(b * band_size, b * band_size + band_size)

            # key is a specific signature pattern
            key = tuple(prod_signatures[p][j] for j in band_loc)

            # add the product to the products with this pattern
            bucket.setdefault(key, set()).add(p)

        buckets[b] = bucket  # adds this band's bucket to buckets

    candidates = set()

    # We go through each bucket and take all m choose 2 possible candidates for each key
    for b in buckets:
        bucket = buckets[b]  # select bucket

        for key in bucket:
            if len(bucket[key]) > 1:
                prods = sorted(bucket[key])  # the products that share this key

                # m choose 2
                for i in range(0, len(prods)):
                    for j in range(i + 1, len(prods)):
                        # dont add two dupes from the same shop
                        if shops is not None and shops[prods[i]] == shops[prods[j]]:
                            continue
                        candidates.add((prods[i], prods[j]))

    return candidates
