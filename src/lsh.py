

# bands has to be a divisor of 240
# M is a dic of Product : signature

def LSH(prod_signatures, tokenized_products, band_size = 2, threshold = 0.6):
    
    buckets = {}

    for b in range (0, 240//band_size):
        bucket = {} # To hold this band's bucket
        
        for p in prod_signatures:

            band_loc = [i for i in range(b * band_size , b * band_size + band_size)] # all vals from signature we consider
            
            key = tuple(prod_signatures[p][j] for j in band_loc) # key is a specifc signature pattern

            bucket.setdefault(key, set()).add(p) # add the patetrn to the signatures

        
        buckets[b] = bucket # adds this band's bucket to buckets

    candidates = set()

    # We go through each bucket and take all possible m choose 2 possible candidates for each key
    for b in buckets:
        bucket = buckets[b] # select bucket

        for key in bucket:
            prods = bucket[key] # get a key in a bucket and loos at its prods
            if len(prods) > 1:
                prods = sorted(prods)

                # m choose 2
                for i in range(0, len(prods)):
                    for j in range(0,len(prods)):
                        candidates.add(([prods[i]], prods[j]) )

    duplicates = []

    for candidate in candidates:
        candidate = list(candidate)
        tokens_p1 = tokenized_products[candidate[0]]
        tokens_p2 = tokenized_products[candidate[1]]

        union = set().union(t for t in tokens_p1)
        intersec = set().intersection(t for t in tokens_p2)
        score = len(intersec)/len(union)
        if score > threshold:
            duplicates.append(list(candidate))

    return duplicates

        

  