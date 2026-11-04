import json

def load_data(path):

    # utf-8 in case someone is running windows
    # this prevent reading to be agarbled mess
    with open(path, encoding = "utf-8") as file:

        # Dictionary of wheer we have {TVcode : [listing1, listing2, ...]}
        data = json.load(file)

    # We return a list 
    return [product for listing in data.values() for product in listing]

print(load_data)

