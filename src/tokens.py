"""Step 1: from text to tokens.

    TITLE TOKENS          tokenize_text / tokenize_product(s)   used by the token scores and LSH
    KERNEL TOKENS         kernel_tokens                         the best tokens of a listing, hashed by MinHash
    DECISION TOKENS       decision_tokens                       model codes + other tokens, used to score pairs
"""
import re

from src.aliases import Product, Tokens, TokenScores

########################################################################
# UNITS
########################################################################

UNITS: dict[str, list[str]] = {
    "inch": ['"', "”", "''", "inches", "inch", "in."],
    "hz":   ["hertz", "hz"],
    "lbs":  ["pounds", "pound", "lbs.", "lbs", "lb.", "lb"],
    "kg":   ["kilograms", "kilogram", "kg"],
    "mm":   ["millimeters", "millimetres", "mm"],
    "w":    ["watts", "watt", "w"],
    "ms":   ["milliseconds", "ms"],
    "nit":  ["cd/m²", "cd/m2", "cd/m", "nits", "nit"],
    "year": ["years", "year", "yrs", "yr"],
}


# We rewrite every spelling of "unit" after a number in a single form NumberUnit
def replace_unit(text: str, unit: str) -> str:

    # e.g. for lbs: 'pounds(?![a-z0-9])|pound(?![a-z0-9])|lbs\.(?!\d)|lbs(?![a-z0-9])|...'
    # longer spellings come first, so "pounds" is tried before "pound"
    options = "|".join(re.escape(typed_unit)
                       + (r"(?![a-z0-9])" if typed_unit[-1].isalpha() else r"(?!\d)")
                       for typed_unit in UNITS[unit])

    # Match a number followed by a unit, e.g. 46", 60 Hz, 20.8 lbs., 46-inch:
    #   (?<![a-z0-9.])     the number must stand on its own: not preceded by a letter,
    #                      digit or dot, so we never match inside a code like kdl55w900a
    #   (\d+(?:\.\d+)?)    the whole number, with an optional decimal part (46, 45.9)
    #                      -> captured as group 1
    #   \s*-?\s*           optional spaces, an optional dash, optional spaces
    #   (?:{options})      one of the spellings of this unit; each spelling ending in a
    #                      letter may not be followed by a letter or digit (so "lb" does
    #                      not match in "lb45rqd"), a symbol like " may not be followed
    #                      by a digit
    # Replaced by the number (\g<1>), the standard unit name, and a space, so a unit
    # glued to the next word is split off: 31.5"Diagonal -> 31.5inch diagonal
    return re.sub(rf"(?<![a-z0-9.])(\d+(?:\.\d+)?)\s*-?\s*(?:{options})",
                  rf"\g<1>{unit} ",
                  text)


def normalise(text: str) -> str:

    # Lowercase everything
    text = text.lower()

    # We normalize every unit
    for unit in UNITS:
        text = replace_unit(text, unit)

    return text


########################################################################
# TITLE TOKENS
########################################################################

# We check if a word is the special code word
def is_code(word: str, min_code_size: int = 6) -> bool:

    # protect against stuff like 54.6inch
    units = "|".join(UNITS)
    if re.fullmatch(rf"\d+(\.\d+)?({units})", word):
        return False

    has_letter = re.search(r"[a-zA-Z]", word) is not None
    has_digit = re.search(r"\d", word) is not None

    return len(word) >= min_code_size and has_letter and has_digit


# tokenize the text, this is done very much not optimally, a lot of space to improve speed
def tokenize_text(text: str, prefixes: bool = True) -> Tokens:

    min_prefix_size = 6

    text = normalise(text)

    # 0. brackets separate words: class(64.5inch -> class 64.5inch
    text = re.sub(r"[()\[\]]", " ", text)

    # 1. split into proto-tokens
    words = text.split()

    # 2. Remove fluff from beginning and end of each word
    words = [re.sub(r"^\W+|\W+$", "", word) for word in words]

    # 3. glue codes together: lc-80le650u -> lc80le650u (only words with a digit)
    words = [re.sub(r"[-/]", "", word) if re.search(r"\d", word) else word for word in words]

    # 4. Remove empty words
    words = [word for word in words if word]

    # unordered set
    tokens = set(words)

    # 5. a code also gives its prefixes: lc80le650u -> lc80le, lc80le6, ...
    if prefixes:
        for word in words:
            if is_code(word):
                for i in range(min_prefix_size, len(word)):
                    tokens.add(word[:i])

    return tokens


def tokenize_product(product: Product, featuresMap: bool = False) -> Tokens:

    tokens = tokenize_text(product["title"])

    if featuresMap:
        for value in product["featuresMap"].values():
            tokens |= tokenize_text(str(value))

    return tokens


def tokenize_products(products: list[Product], featuresMap: bool = False) -> list[Tokens]:

    return [tokenize_product(product, featuresMap) for product in products]


def get_all_tokens(tokenized_products: list[Tokens]) -> Tokens:

    return {token for tokens in tokenized_products for token in tokens}


########################################################################
# KERNEL TOKENS (what MinHash hashes)
########################################################################

# the tokens of a listing with a score above the cutoff;
# if that leaves fewer than min_kernel_len, the best-scoring ones are added
def kernel_tokens(tokens: Tokens, scores: TokenScores,
                  score_cutoff: float = 3.0, min_kernel_len: int = 2) -> Tokens:

    kernel = {t for t in tokens if scores[t] > score_cutoff}

    if len(kernel) < min_kernel_len:
        ranked = sorted((t for t in tokens if scores[t] != 0), key=lambda t: -scores[t])
        kernel |= set(ranked[:min_kernel_len])

    return kernel


########################################################################
# TOKENS FOR THE DECISION STEP
########################################################################

# 18-3/8 or 18 3/8 -> groups (18, 3, 8)
FRACTION = re.compile(r"(\d+)[\s-](\d+)/(\d+)")

# a number that stands on its own: not glued to a letter, digit or dot before it
NUMBER = re.compile(r"(?<![a-z0-9.])(\d+(?:\.\d+)?)")


# every number in a featuresMap value, without its unit, rounded to 1 decimal
#   '18-3/8 inches' -> {'#18.4'}     '29.8 lbs.' -> {'#29.8'}     '1,920 x 1,080' -> {'#1920', '#1080'}
# the '#' keeps them apart from title words
def featuresMap_numbers(value: object) -> Tokens:

    text = str(value).lower().replace(",", "")

    # Convert mixed fractions (e.g., 18-3/8 -> 18.375)
    text = FRACTION.sub(
        lambda m: str(int(m.group(1)) + int(m.group(2)) / max(int(m.group(3)), 1)),
        text
    )

    numbers = set()
    for text_number in NUMBER.findall(text):

        # Add 1e-9 to fix Python's binary rounding quirk
        x = round(float(text_number) + 1e-9, 1)

        # Format the number: drop the .0 if it's a whole number
        formatted_value = str(int(x)) if x == int(x) else str(x)

        # Add to the set with a hashtag prefix
        numbers.add(f"#{formatted_value}")

    return numbers


# for every product: (its model codes, its other tokens)
def decision_tokens(products: list[Product], take_dash = True) -> tuple[list[Tokens], list[Tokens]]:

    # 1. Tokenize all product titles (no prefixes)
    title_tokens = [tokenize_text(product["title"], prefixes=False) for product in products]

    # 2. Count the total number of shops
    unique_shops = {product["shop"] for product in products}
    total_shop_count = len(unique_shops)

    # 3. Find all tokens that *look* like codes (length >= 4)
    # (for example 1080p is not a code, but it looks like one)
    code_like_tokens = [
        {token for token in tokens if is_code(token, min_code_size=4)}
        for tokens in title_tokens
    ]

    # 4. Count in how many products each code-like token appears
    code_frequencies: dict[str, int] = {}
    for tokens in code_like_tokens:
        for token in tokens:
            code_frequencies[token] = code_frequencies.get(token, 0) + 1

    # 5. Keep only the real model codes.
    # Logic: a real model code shouldn't appear in more products than there are
    # shops (each shop lists a product about once). A code-like token that appears
    # in hundreds of products across 4 shops (like '1080p') is a generic spec token.
    model_codes = []
    for tokens in code_like_tokens:
        model_codes.append({token for token in tokens if code_frequencies[token] <= total_shop_count})

    # 6. Build the other tokens of each product
    other_tokens = []
    for product, tokens, codes in zip(products, title_tokens, model_codes):

        # All title tokens except the model codes (rejected code-like tokens such as 1080p stay)
        product_tokens = tokens - codes

        # Add the standalone numbers from the product's featuresMap
        for feature_value in product["featuresMap"].values():
            product_tokens |= featuresMap_numbers(feature_value)

        other_tokens.append(product_tokens)

    if take_dash:
        # 7. The model codes exactly as the shop wrote them: LC-70LE847U and LC70LE847U
        # become different codes (so do E241i-A1 and E241I-A1)
        written_codes = []
        for product, codes in zip(products, model_codes):
            written = set()
            for word in product["title"].split():
                word = word.strip("()[]{},.;:!?\"'")
                if re.sub(r"[-/]", "", word.lower()) in codes:
                    written.add(word)
            written_codes.append(written)
        model_codes = written_codes

    return model_codes, other_tokens
