from src.data import load_data
from  src.tokens import tokenize_products, tokenize_product



# TODO make the path more flexible
PATH = "/Users/clementeconcha/Erasmus Rotterdam/Text Mining and Recommender Systems/shop-entropy-duplicates/data/TVs-all-merged.json"

products = load_data(PATH)



#print(products[0].keys())
#print(products[0]["title"])

tokenized_products = tokenize_products(products)
print(tokenized_products[0])

"""
PIPELINE:
load the data -> tokenize it -> calculate score for each token


"""
