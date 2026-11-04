from src.data import load_data


PATH = "/Users/clementeconcha/Erasmus Rotterdam/Text Mining and Recommender Systems/shop-entropy-duplicates/data/TVs-all-merged.json"

data = load_data(PATH)

print(len(data))