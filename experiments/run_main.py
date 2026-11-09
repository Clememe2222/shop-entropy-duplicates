from src.data import load_data
from  src.tokens import *
from src.scoring import *
from src.minhash import *





# TODO make the path more flexible
PATH = "/Users/clementeconcha/Erasmus Rotterdam/Text Mining and Recommender Systems/shop-entropy-duplicates/data/TVs-all-merged.json"

products = load_data(PATH)

shop = products[0]["shop"]

stats = get_stats(products)

x = token_frequency("and", stats)
x = entropy("the", stats)


#print(x)
#print(shop)
#print(products[0].keys())
#print(products[0]["title"])

tokenized_products = tokenize_products(products)

tokenized_product = tokenize_product(products[0])

tokens = get_all_tokens(tokenized_products)
print(minHashing(tokenized_products, tokens))
#print(product_tokens[0])

#print(tokenized_products[0])


#print(products[0])

"""
PIPELINE:
load the data -> tokenize it -> calculate score for each token


"""
