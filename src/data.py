"""Reading the data set."""
import json
from pathlib import Path
from typing import Union

from src.aliases import Product


def load_data(path: Union[str, Path]) -> list[Product]:

    # utf-8 in case someone is running windows
    # this prevents the text from being read as a garbled mess
    with open(path, encoding="utf-8") as file:

        # Dictionary where we have {TVcode : [listing1, listing2, ...]}
        data = json.load(file)

    # We return a list with all products
    return [product for listing in data.values() for product in listing]
