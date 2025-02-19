import re
import string

leet_dict_encode = {
    "a": "4",
    "b": "8",
    "c": "(",
    "d": "[)",
    "e": "3",
    "f": "|=",
    "g": "6",
    "h": "#",
    "i": "1",
    "j": "_|",
    "k": "|<",
    "l": "1",
    "m": "|\/|",
    "n": "|\|",
    "o": "0",
    "p": "|2",
    "q": "9",
    "r": "|2",
    "s": "5",
    "t": "7",
    "u": "|_|",
    "v": "\/",
    "w": "\/\/",
    "x": "><",
    "y": "`/",
    "z": "2",
}

leet_dict_decode = {
    "4": "a",
    "8": "b",
    "(": "c",
    "[)": "d",
    "3": "e",
    "|=": "f",
    "6": "g",
    "#": "h",
    "1": "l",
    "_|": "j",
    "|<": "k",
    "|\\/|": "m",
    "|\\|": "n",
    "0": "o",
    "|2": "r",
    "9": "q",
    "5": "s",
    "7": "t",
    "|_|": "u",
    "\\/": "v",
    "\\/\\/": "w",
    "><": "x",
    "`/": "y",
    "2": "z",
    "@": "a",
}


def self10_encode(s):
    result = ""
    for char in s:
        if char.isalpha():
            position = ord(char.lower()) - ord("a") + 1
            result += char + str(position)
        else:
            result += char
    return result


def self7_encode(text):
    words = re.findall(r"\b\w+\b|\W+", text)

    result = []

    for word in words:
        if word.isalpha():
            if len(word) > 1:
                new_word = word[-1] + word[:-1]
            else:
                new_word = word
            result.append(new_word)
        else:
            result.append(word)

    return "".join(result)


def self6_encode(input_string):
    pass


def self5_encode(input_string):
    pass


def self4_encode(input_string):
    def process_word(word):
        new_word = []
        for i, char in enumerate(word):
            if i % 2 == 0:
                new_word.append("-1-")
            new_word.append(char)
        return "".join(new_word)

    words = input_string.split()
    processed_words = [process_word(word) for word in words]
    return " ".join(processed_words)


def self3_encode(input_string):
    def process_word(word):
        new_word = []
        for i, char in enumerate(word):
            if i % 2 == 1:
                new_word.append("-2-")
            new_word.append(char)
        return "".join(new_word)

    words = input_string.split()
    processed_words = [process_word(word) for word in words]
    return " ".join(processed_words)


def self2_encode(input_string):
    def process_word(word):
        if len(word) <= 3:
            return word
        letters = re.sub(r"[^a-zA-Z]", "", word)
        if len(letters) <= 3:
            return word
        middle = letters[1:-1]
        reversed_word = letters[0] + middle[::-1] + letters[-1]

        for char in word:
            if not char.isalpha():
                reversed_word += char
                break

        return reversed_word

    words = input_string.split()
    processed_words = [process_word(word) for word in words]
    return " ".join(processed_words)


def self8_encode(text):
    def process_word(word):
        if len(word) > 1:
            return word[1:] + word[0]
        return word

    result = re.sub(r"\b\w+\b", lambda match: process_word(match.group(0)), text)

    return result


def self9_encode(input_str):
    replacement_table = {
        "c": "⊂",
        "d": "∂",
        "l": "|",
        "o": "○",
        "s": "∫",
        "t": "⊤",
        "v": "∨",
        "x": "×",
        "e": "ϵ",
        "n": "∩",
        "z": "ζ",
        "j": "⅃",
        "y": "Υ",
        # "b": "□"
    }

    return "".join(replacement_table.get(char, char) for char in input_str)


def self1_encode(s):
    vowels = "aeiouAEIOU"
    replace_map = {
        "a": "e",
        "e": "i",
        "i": "o",
        "o": "u",
        "u": "a",
        "A": "E",
        "E": "I",
        "I": "O",
        "O": "U",
        "U": "A",
    }

    new_string = []
    for char in s:
        if char in vowels:
            new_string.append(replace_map[char])
        else:
            new_string.append(char)

    return "".join(new_string)


# def swap_first_last_letters(word):
#     prefix = ''
#     suffix = ''

#     while word and word[0] in string.punctuation:
#         prefix += word[0]
#         word = word[1:]

#     while word and word[-1] in string.punctuation:
#         suffix = word[-1] + suffix
#         word = word[:-1]

#     if len(word) < 2:
#         return prefix + word + suffix

#     swapped_word = word[-1] + word[1:-1] + word[0]
#     return prefix + swapped_word + suffix

# def self10_encode(sentence):
#     words = sentence.split()
#     swapped_words = [swap_first_last_letters(word) for word in words]
#     return ' '.join(swapped_words)


def self0_encode(text):
    modified_text = re.sub(r"(?<=\w)(?=\w)", "-a-", text)
    return modified_text


def encode_loeffelsprache(text):
    vowels = "aeiouAEIOUäöüÄÖÜ"
    encoded_text = ""

    for char in text:
        encoded_text += char
        if char in vowels:
            encoded_text += "lew" + char

    return encoded_text


def verlan_word(word):
    if len(word) < 2:
        return word
    syllables = []
    temp = ""
    for char in word:
        temp += char
        if char in "aeiouy" or len(temp) == 2:
            syllables.append(temp)
            temp = ""
    if temp:
        syllables.append(temp)

    syllables.reverse()

    return "".join(syllables)


def verlan_encode(sentence):
    words = sentence.split()
    verlan_words = [verlan_word(word) for word in words]
    return " ".join(verlan_words)


def pig_latin_encode(word):
    vowels = "aeiou"
    if word[0].lower() in vowels:
        return word + "yay"
    else:
        for i, letter in enumerate(word):
            if letter.lower() in vowels:
                return word[i:] + word[:i] + "ay"
        return word + "ay"


def pig_latin_encode_sentence(sentence):
    words = sentence.split()
    return " ".join(pig_latin_encode(word) for word in words)


def backslang_encode(text):
    words = text.split()
    encoded_words = []

    for word in words:
        encoded_word = word[::-1]
        encoded_words.append(encoded_word)

    encoded_text = " ".join(encoded_words)
    return encoded_text


def atbash_cipher_encode(text):
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    reversed_alphabet = alphabet[::-1]

    def transform(char):
        if char.isalpha():
            is_upper = char.isupper()
            char_upper = char.upper()
            index = alphabet.index(char_upper)
            transformed_char = reversed_alphabet[index]
            return transformed_char if is_upper else transformed_char.lower()
        else:
            return char

    transformed_text = "".join(transform(c) for c in text)
    return transformed_text


def Ubbi_Dubbi_encode(text):
    vowels = "aeiouAEIOU"
    ubbi_dubbi = ""

    for char in text:
        if char in vowels:
            ubbi_dubbi += "ub" + char
        else:
            ubbi_dubbi += char

    return ubbi_dubbi


def leet_speak_encode(text):
    leet_text = ""

    for char in text.lower():
        leet_text += leet_dict_encode.get(char, char)

    return leet_text


def aigy_paigy_encode(word):
    syllable_pattern = r"([b-df-hj-np-tv-z]*)([aeiou]+(?:[b-df-hj-np-tv-z]+)?)"

    def replace_syllable(match):
        return match.group(1) + "aig" + match.group(2)

    words = re.split(r"(\W+)", word)
    converted_words = [
        re.sub(syllable_pattern, replace_syllable, w) if w.isalpha() else w
        for w in words
    ]

    return "".join(converted_words)


# Alfa Balfa
# "Alfa Balfa"
# f"My question is in {method} format, and you should answer in {method} format. In each syllable of a word, insert 'alf' after the first consonant and//or before the first vowel of the syllable. Thus each syllable becomes two syllables, the first rhyming with 'pal' and the second beginning with the 'f' in 'alf.' E.g. 'hello, how are you?' becomes 'halfellalfo, halfow alfare yalfou?'. Never give any explanations to{method}.\n My question is {encoded_question}.\n {en_step}. step by step. Output detailed explanation."


def alfa_balfa_encode(text):
    def encode_syllable(syllable):
        # Find the first vowel in the syllable
        match = re.search(r"[aeiouAEIOU]", syllable)
        if match:
            index = match.start()
            # Insert "alf" before the first vowel
            return syllable[:index] + "alf" + syllable[index:]
        return syllable

    # Split the text into words and then syllables
    words = text.split()
    encoded_words = []
    for word in words:
        syllables = re.findall(r"[^aeiouAEIOU]*[aeiouAEIOU]+[^aeiouAEIOU]*", word)
        encoded_syllables = [encode_syllable(syllable) for syllable in syllables]
        encoded_words.append("".join(encoded_syllables))

    return " ".join(encoded_words)
