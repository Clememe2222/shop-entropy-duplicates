import re

UNITS = {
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

# We rewrite every spelling of "unit" after a number in a single form UnitNumber
def replace_unit(text, unit):

    # e.g. for lbs: 'pounds(?![a-z0-9])|pound(?![a-z0-9])|lbs\.(?!\d)|lbs(?![a-z0-9])|...'
# longer spellings come first, so "pounds" is tried before "pound"
    options = "|".join(re.escape(typed_unit)  
                       + (r"(?![a-z0-9])" if typed_unit[-1].isalpha() else r"(?!\d)") # 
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

def normalise(text): 
    # Lowercase everything
    text = text.lower()

    #We normalize every unit
    for unit in UNITS:
        text = replace_unit(text, unit)
    
    return text


# We check if a word is the special code word
def is_code(word):

    # protect against stuff like 54.6inch
    units = "|".join(UNITS)
    if re.fullmatch(rf"\d+(\.\d+)?({units})", word):
        return False

    min_code_size = 6

    return len(word) >= min_code_size and re.search(r"[a-zA-Z]", word) is not None and re.search(r"\d", word) is not None

# tokenize the text, this is done very much not optimally  a lot o space to improve speed
def tokenize_text(text, prefixes = True):

    min_prefix_size = 6

    text = normalise(text)

    # 1. split into proto-tokens
    words = text.split()

    # 2. Remove fluff from begginig and end of each word
    words = [re.sub(r"^\W+|\W+$", "", word) for word in words]

    # 3. glue codes together: lc-80le650u -> lc80le650u (only words with a digit)
    words = [re.sub(r"[-/]", "", word) if re.search(r"\d", word) else word for word in words]
     
    # 4. Remove empty words
    words = [word for word in words if word]

    # unordered set 
    tokens = set(words)

    if prefixes:
        for word in words:
            if is_code(word):
                for i in range(min_prefix_size, len(word)):
                    tokens.add(word[:i])

    return tokens

def tokenize_product(product, featuresMap = False):
    
    tokens = tokenize_text(product["title"])

    if featuresMap == True:
        for value in product["featuresMap"].values():
            tokens |= tokenize_text(str(value))  

    return tokens

def tokenize_products(products, featuresMap = False):
    
    return [tokenize_product(product, featuresMap) for product in products ]


def get_all_tokens(tokenized_products):

    return {token for i in tokenized_products for token in i}

def product_kernel(tokens, scores, score_cutoff=3.0, min_kernel_len=2):
    kernel = {t for t in tokens if scores[t] > score_cutoff}
    if len(kernel) < min_kernel_len:                                   
        ranked = sorted((t for t in tokens if scores[t] != 0), key=lambda t: -scores[t])
        kernel |= set(ranked[:min_kernel_len])
    return kernel
