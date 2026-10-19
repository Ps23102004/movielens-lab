"""Tokenising shared by indexing and query parsing: accent-folded, casefolded, unicode-aware, lightly stemmed."""
import re
import unicodedata

_WORD = re.compile(r"[^\W_]+")


def fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.casefold())
    return "".join(c for c in s if not unicodedata.combining(c))


def stem(t: str) -> str:
    # ponytail: plural-only stemmer; a real Porter stemmer if recall on inflections matters
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def words(s: str) -> list[str]:
    return _WORD.findall(fold(s))


def tokenize(s: str) -> list[str]:
    return [stem(w) for w in words(s)]


def gkey(genre: str) -> str:
    """'Sci-Fi' -> 'scifi', 'Film-Noir' -> 'filmnoir'."""
    return "".join(words(genre))
