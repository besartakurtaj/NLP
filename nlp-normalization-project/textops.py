"""Shared tokenization and the spelling operations used by the channel."""
import re
import string

TOKEN = re.compile(r"https?://[^\s]+|[@#]\w+|\w+(?:['’]\w+)*|[^\w\s]", re.UNICODE)
EDIT_NAMES = ("keep", "delete", "repeat", "swap", "replace")
LETTERS = string.ascii_lowercase


def tokens(text):
    return TOKEN.findall(text)


def words(text):
    return [token.lower() for token in tokens(text) if any(ch.isalnum() for ch in token)]


def edits(word, operation):
    """Yield every equally likely outcome for one operation, including duplicates."""
    if operation == "keep":
        yield word
    elif operation == "delete":
        for i in range(len(word)):
            yield word[:i] + word[i + 1:]
    elif operation == "repeat":
        for i, char in enumerate(word):
            yield word[:i] + char + word[i:]
    elif operation == "swap":
        for i in range(len(word) - 1):
            yield word[:i] + word[i:i + 2][::-1] + word[i + 2:]
    elif operation == "replace":
        for i, original in enumerate(word):
            for char in LETTERS:
                if char != original:
                    yield word[:i] + char + word[i + 1:]


def edit_distance(left, right):
    """Levenshtein distance for a sequence of words."""
    previous = list(range(len(right) + 1))
    for i, left_item in enumerate(left, 1):
        current = [i]
        for j, right_item in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (left_item != right_item)))
        previous = current
    return previous[-1]
