from src.data import load_data
from  src.tokens import tokenize_products, tokenize_product
from src.scoring import *




# TODO make the path more flexible
PATH = "/Users/clementeconcha/Erasmus Rotterdam/Text Mining and Recommender Systems/shop-entropy-duplicates/data/TVs-all-merged.json"

products = load_data(PATH)

shop = products[0]["shop"]

stats = get_stats(products)

x = token_frequency("and", stats)
x = entropy("the", stats)

print(x)
#print(shop)
#print(products[0].keys())
#print(products[0]["title"])

product_tokens = tokenize_products(products)
#print(product_tokens[0])

"""
PIPELINE:
load the data -> tokenize it -> calculate score for each token


"""
