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

# a "period" is a year ("1995"), a decade ("1990s", "90s", "'90s"); "20s" is ambiguous (1920s or 2020s) and never guessed
_PER = r"(?:(?:1[89]\d|20[0-2])0'?s|'?\d0'?s|1[89]\d\d|20[0-2]\d)"
_BETWEEN = re.compile(rf"(?<!\w)between\s+(?:the\s+)?({_PER})\s+and\s+(?:the\s+)?({_PER})(?!\w)")
_RANGE = re.compile(rf"(?<!\w)({_PER})\s*(?:-|to|through)\s*({_PER})(?!\w)")
_BOUND = re.compile(rf"(?<!\w)(before|until|after|since|by)\s+(?:the\s+)?({_PER})(?!\w)")
_DECADE = re.compile(r"(?<!\w)((?:(?:1[89]\d|20[0-2])0'?s)|(?:'?\d0'?s))(?!\w)")
MIN_YEAR, MAX_YEAR = 0, 9999  # open ends of a year interval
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
    years: tuple[tuple[int, int], ...] = ()  # union of inclusive (lo, hi) intervals; () = no year filter; lo > hi matches nothing

    @property
    def year_min(self) -> int | None:
        lo = min((a for a, _ in self.years), default=MIN_YEAR)
        return None if lo == MIN_YEAR else lo

    @property
    def year_max(self) -> int | None:
        hi = max((b for _, b in self.years), default=MAX_YEAR)
        return None if hi == MAX_YEAR else hi

    @property
    def empty(self) -> bool:
        return not (self.terms or self.genres or self.years)


def _period(text: str) -> tuple[int, int] | None:
    """'1995' -> (1995, 1995); '1990s' / "'90s" / '90s' -> (1990, 1999); '20s' -> None (ambiguous)."""
    t = text.strip("'")
    if not t.endswith("s"):
        return int(t), int(t)
    d = t[:-1].strip("'")
    if len(d) == 4:
        return int(d), int(d) + 9
    if d[0] == "2":
        return None
    start = 1900 + int(d) if int(d) >= 20 else 2000 + int(d)
    return start, start + 9


def _union(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1] + 1:  # overlapping or adjacent (1980s + 1990s) merge; a gap (1990-92, 1994-96) stays
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def parse(query: str, titles: frozenset[str] | None = None) -> Parsed:
    """`titles` (from title_keys) lets a multi-word query that spells a catalogue title exactly, or near-exactly (spacing,
    plurals, leading article), skip genre/synonym handling when that handling would otherwise rewrite it."""
    q = fold(query)
    # decades and ranges are alternatives ("80s or 90s": union); before/after/since/until/by are constraints (intersection)
    spans: list[tuple[int, int]] = []
    lowers: list[int] = []
    uppers: list[int] = []

    def span(*texts: str) -> str:
        ps = [_period(t) for t in texts]
        if None not in ps:  # an ambiguous "20s" contributes no filter, and its words are not left behind as search terms
            spans.append((min(a for a, _ in ps), max(b for _, b in ps)))
        return " "

    def bound(m: re.Match) -> str:
        per = _period(m.group(2))
        if per is None:
            return " "
        lo, hi = per
        {"before": lambda: uppers.append(lo - 1), "until": lambda: uppers.append(hi), "by": lambda: uppers.append(hi),
         "after": lambda: lowers.append(hi + 1), "since": lambda: lowers.append(lo)}[m.group(1)]()
        return " "

    q = _BETWEEN.sub(lambda m: span(m.group(1), m.group(2)), q)
    q = _RANGE.sub(lambda m: span(m.group(1), m.group(2)), q)
    q = _BOUND.sub(bound, q)
    q = _DECADE.sub(lambda m: span(m.group(1)), q)
    ivs = _union(spans) if spans else [(MIN_YEAR, MAX_YEAR)]
    clipped = [(max(a, max(lowers, default=MIN_YEAR)), min(b, min(uppers, default=MAX_YEAR))) for a, b in ivs]
    live = [iv for iv in clipped if iv[0] <= iv[1]]
    years = tuple(live) if live else (clipped[0],)  # everything clipped away: keep one empty interval so the filter still matches nothing
    if not (spans or lowers or uppers):
        years = ()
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
                return Parsed(tuple(plain), frozenset(), years)
            if len(c) >= 2 and "".join(c) in titles:  # "war games" for "WarGames": the joined spelling is the only indexed token
                return Parsed((*plain, "".join(c)), frozenset(), years)
    if not (terms or genres or years):
        terms = weak
    return Parsed(tuple(terms), frozenset(genres), years)
