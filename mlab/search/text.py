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


# Dataset spellings that differ from the parser genre keys (MovieLens 100K spells it "Children's").
_GENRE_ALIASES = {"childrens": "children"}


def gkey(genre: str) -> str:
    """'Sci-Fi' -> 'scifi', "Children's" -> 'children', 'Film-Noir' -> 'filmnoir' (same keys the query parser emits)."""
    k = "".join(words(genre))
    return _GENRE_ALIASES.get(k, k)
