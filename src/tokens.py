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

# We rewrite every spelling of "unit" after a number in a single from UnitNumber
def replace_unit(text, unit):
    options = "|".join(re.escape(typed_unit) for typed_unit in UNITS[unit])
    # for example: 'pounds|pound|lbs\\.|lbs|lb\\.|lb'
    
    # a digit (\d) any number of spaces \s* maybe followed by a dash -? any number of spaces \s* followed by a possible unit and not followed by another character
    # replaced by the first thing that got matched \g<1> and teh unit
    return re.sub(rf"(\d)\s*-?\s*({options})(?!([az]))",rf"\g<1>{unit}", text)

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
def tokenize(text, prefixes = True):

    min_prefix_size = 6

    text = normalise(text)

    # 1. split into proto-tokens
    words = text.split()

    # 2. Remove fluff from begginig and end of each word
    words = [re.sub(r"^\W+|\W+$", "", word) for word in words]
     
    # 3. Remove empty words
    words = [word for word in words if word]

    # unordered set 
    tokens = set(words)

    if prefixes:
        for word in words:
            if is_code(word):
                for i in range(min_prefix_size, len(word)):
                    tokens.add(word[:i])

    return tokens

print(tokenize("32SL410UABCD"))



