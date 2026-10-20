"""Query parser: pulls year/decade/genre filters and mood synonyms out of free text, leaves the rest as search terms."""
import re
from dataclasses import dataclass

from mlab.search.text import fold, stem, tokenize, words

# word (after folding) -> genre keys it implies; all genres in a query must match (animated family = Animation AND Children)
GENRE_WORDS: dict[str, tuple[str, ...]] = {
    "scifi": ("scifi",), "animated": ("animation",), "animation": ("animation",), "cartoon": ("animation",),
    "cartoons": ("animation",), "family": ("children",), "kids": ("children",), "kid": ("children",),
    "children": ("children",), "childrens": ("children",), "scary": ("horror",), "horror": ("horror",),
    "spooky": ("horror",), "creepy": ("horror",), "funny": ("comedy",), "comedy": ("comedy",),
    "comedies": ("comedy",), "hilarious": ("comedy",), "romantic": ("romance",), "romance": ("romance",),
    "romcom": ("romance", "comedy"), "action": ("action",), "adventure": ("adventure",),
    "thriller": ("thriller",), "thrillers": ("thriller",), "suspense": ("thriller",), "suspenseful": ("thriller",),
    "crime": ("crime",), "gangster": ("crime",), "heist": ("crime",), "mystery": ("mystery",),
    "whodunit": ("mystery",), "drama": ("drama",), "dramas": ("drama",), "fantasy": ("fantasy",),
    "war": ("war",), "western": ("western",), "westerns": ("western",), "cowboy": ("western",),
    "musical": ("musical",), "musicals": ("musical",), "documentary": ("documentary",),
    "documentaries": ("documentary",), "noir": ("filmnoir",), "imax": ("imax",),
}
# multi-word spellings collapsed before splitting
PHRASES = [(r"\bscience[ -]?fiction\b|\bsci[ -]?fi\b|\bsf\b", "scifi"), (r"\bfilm[ -]?noir\b", "noir"),
           (r"\brom[ -]?com\b|\bromantic comed(?:y|ies)\b", "romcom"),
           (r"\bmind[ -]?(?:bending|blowing)\b", "mindbending"), (r"\bfeel[ -]?good\b", "heartwarming")]
# mood words -> extra terms that user tags/titles actually use
EXPAND: dict[str, tuple[str, ...]] = {
    "mindbending": ("mindfuck", "twist", "surreal"), "twisty": ("twist", "ending"),
    "heartwarming": ("heartwarming", "feel", "good", "uplifting"), "dark": ("dark", "gritty"),
    "gritty": ("gritty", "dark"), "atmospheric": ("atmospheric",), "quirky": ("quirky", "offbeat"),
    "cult": ("cult", "classic"),
}
STOP = set("a an the of and or in on at for from with about some any me my to is are movie movies film films "
           "show watch find early mid late that which".split())
# quality words are noise next to a genre or year ("best horror 1980s") but are the whole query in "the good", "new", "like"
WEAK = {"good", "best", "great", "old", "new", "like"}

_DECADE4 = re.compile(r"(?<!\w)(1[89]\d|20[0-2])0'?s(?!\w)")
_DECADE2 = re.compile(r"(?<!\w)'?(\d)0'?s(?!\w)")
_RANGE = re.compile(r"(?<!\d)(1[89]\d\d|20[0-2]\d)\s*(?:-|to)\s*(1[89]\d\d|20[0-2]\d)(?!\d)")
_BOUND = re.compile(r"\b(before|until|after|since)\s+(1[89]\d\d|20[0-2]\d)\b")
_YEAR_END = re.compile(r"\s*\(\d{4}\)\s*$")
_AKA = re.compile(r"\(a\.k\.a\.\s*([^)]*)\)")
_PAREN = re.compile(r"\([^)]*\)")
_ARTICLE = re.compile(r"^(.*), (the|a|an|les|le|la|el|il|das|der|die|l')$")
ARTICLES = frozenset("the a an les le la el il das der die l".split())
_BARE_YEAR = re.compile(r"(1[89]|20)\d\d")


def title_keys(titles) -> frozenset[str]:
    """Normalised spellings of catalogue titles ('Kid, The (1921)' -> 'the kid', 'kid' and the joined 'thekid'/'kid'; a.k.a. names
    and parenthetical translations are indexed too) so parse() can tell that 'war games' or 'scary movie' is a title, not a
    genre request, whether or not the user types the leading article."""
    keys: set[str] = set()
    for t in titles:
        t = _YEAR_END.sub("", t)
        for n in [_AKA.sub("", t), *_AKA.findall(t)]:
            for name in {n, _PAREN.sub("", n)}:
                m = _ARTICLE.match(fold(name.strip()))
                toks = tokenize(f"{m.group(2)} {m.group(1)}" if m else name)
                for v in (toks, toks[1:] if toks and toks[0] in ARTICLES else []):  # with and without the article
                    if v:
                        keys.update((" ".join(v), "".join(v)))
    return frozenset(keys)


@dataclass(frozen=True)
class Parsed:
    terms: tuple[str, ...] = ()
    genres: frozenset[str] = frozenset()
    year_min: int | None = None
    year_max: int | None = None

    @property
    def empty(self) -> bool:
        return not (self.terms or self.genres or self.year_min is not None or self.year_max is not None)


def parse(query: str, titles: frozenset[str] | None = None) -> Parsed:
    """`titles` (from title_keys) lets a multi-word query that spells a catalogue title exactly, or near-exactly (spacing,
    plurals, leading article), skip genre/synonym handling when that handling would otherwise rewrite it."""
    q = fold(query)
    # decades and ranges are alternatives ("80s or 90s": union); before/after/since/until are constraints (intersection)
    span_lo: list[int] = []
    span_hi: list[int] = []
    bound_lo: list[int] = []
    bound_hi: list[int] = []

    def decade(m: re.Match, d4: bool) -> str:
        if not d4 and m.group(1) == "2":  # '20s' is 1920s or 2020s; guessing silently is worse than no filter (use 1920s)
            return " "
        d = int(m.group(1)) * 10 if d4 else (1900 + int(m.group(1)) * 10 if int(m.group(1)) >= 2 else 2000 + int(m.group(1)) * 10)
        span_lo.append(d), span_hi.append(d + 9)
        return " "

    def rng(m: re.Match) -> str:
        a, b = sorted((int(m.group(1)), int(m.group(2))))
        span_lo.append(a), span_hi.append(b)
        return " "

    def bound(m: re.Match) -> str:
        y = int(m.group(2))
        {"before": lambda: bound_hi.append(y - 1), "until": lambda: bound_hi.append(y),
         "after": lambda: bound_lo.append(y + 1), "since": lambda: bound_lo.append(y)}[m.group(1)]()
        return " "

    q = _RANGE.sub(rng, q)
    q = _BOUND.sub(bound, q)
    q = _DECADE4.sub(lambda m: decade(m, True), q)
    q = _DECADE2.sub(lambda m: decade(m, False), q)
    # ponytail: several decades widen to one hull ("50s or 90s" also admits the 60s-80s); Parsed holds a single interval
    los = ([min(span_lo)] if span_lo else []) + bound_lo
    his = ([max(span_hi)] if span_hi else []) + bound_hi
    year_min, year_max = (max(los) if los else None), (min(his) if his else None)
    plain = tokenize(q)
    for pat, rep in PHRASES:
        q = re.sub(pat, rep, q)
    genres: set[str] = set()
    terms: list[str] = []
    weak: list[str] = []
    for w in words(q):
        if w in GENRE_WORDS:
            genres.update(GENRE_WORDS[w])
        elif w in EXPAND:
            terms.extend(stem(t) for t in EXPAND[w])
        elif w in WEAK:
            weak.append(stem(w))
        elif w not in STOP:
            terms.append(stem(w))
    if titles and len(plain) >= 2 and (genres or weak):  # only when the WHOLE query is a title: filters are never dropped otherwise
        cands = [plain]
        if _BARE_YEAR.fullmatch(plain[-1]):
            cands.append(plain[:-1])  # "mystery men 1999": a title plus its year
        m = _ARTICLE.match(q.strip())  # catalogue style typed as the query: "city of lost children, the"
        if m:
            cands.append(tokenize(m.group(1)))
        cands += [c[1:] for c in cands if c[0] in ARTICLES]  # "the city of lost children" vs a catalogue key without the article
        for c in cands:
            if len(c) >= 2 and " ".join(c) in titles:
                return Parsed(tuple(plain), frozenset(), year_min, year_max)
            if len(c) >= 2 and "".join(c) in titles:  # "war games" for "WarGames": the joined spelling is the only indexed token
                return Parsed((*plain, "".join(c)), frozenset(), year_min, year_max)
    if not (terms or genres or los or his):
        terms = weak
    return Parsed(tuple(terms), frozenset(genres), year_min, year_max)
