"""Mark spans that must survive translation unchanged with <keep>…</keep> tags.

Kept: URLs, function calls such as ``parse_config()`` or ``parse_config(path)``, snake_case
identifiers, CLI flags, Unix file paths and any terms from the user's do-not-translate list.
After translation, ``is_intact`` checks that every kept span came back verbatim with the
expected count.
"""
import csv
import re
from collections import Counter
from pathlib import Path

KEEP_OPEN, KEEP_CLOSE = "<keep>", "</keep>"
KEEP_TAG = re.compile(r"</?\s*keep\s*>", re.I)

URL = re.compile(r"https?://[^\s<>\"']+")
CALL = re.compile(r"\b[A-Za-z_][\w.]*\(\)")
CALL_ARGS = re.compile(r"\b[A-Za-z_][\w.]*(?:_|\.)[\w.]*\([^()\n]{1,80}\)")
SNAKE = re.compile(r"\b[A-Za-z]\w*_\w+\b")
CLI_FLAG = re.compile(r"(?<!\w)--[A-Za-z][A-Za-z0-9-]*(?!\w)")
UNIX_PATH = re.compile(r"(?<![\w:/])/(?:[A-Za-z0-9._-]+/)+[A-Za-z0-9._-]*[A-Za-z0-9_-]")


def _trim_url(url: str) -> str:
    """Drop sentence punctuation and unbalanced closing parentheses from a URL's end."""
    while url and url[-1] in ".,;:!?)":
        if url[-1] == ")" and url.count("(") >= url.count(")"):
            break
        url = url[:-1]
    return url


def _find_spans(text: str, keep_terms) -> list[tuple[int, int]]:
    found = []
    for m in URL.finditer(text):
        found.append((m.start(), m.start() + len(_trim_url(m.group()))))
    for pattern in (CALL, CALL_ARGS, SNAKE, CLI_FLAG, UNIX_PATH):
        found += [(m.start(), m.end()) for m in pattern.finditer(text)]
    for term in keep_terms:
        if not term:
            continue
        # Terms never start or end inside a word ("x" must not match the x in "index").
        pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w)"
        found += [(m.start(), m.end()) for m in re.finditer(pattern, text)]
    # Keep the earliest, then longest, span; drop anything overlapping it.
    found.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    spans, end = [], -1
    for start, stop in found:
        if start >= end:
            spans.append((start, stop))
            end = stop
    return spans


def protect(text: str, keep_terms=()) -> tuple[str, list[str]]:
    """Return the text with kept spans wrapped in <keep> tags, and the list of kept spans."""
    spans = _find_spans(text, keep_terms)
    out, last = [], 0
    for start, stop in spans:
        out += [text[last:start], KEEP_OPEN, text[start:stop], KEEP_CLOSE]
        last = stop
    out.append(text[last:])
    return "".join(out), [text[a:b] for a, b in spans]


def is_intact(translation: str, spans: list[str]) -> bool:
    return all(translation.count(s) >= count for s, count in Counter(spans).items())


def unprotect(text: str) -> str:
    return KEEP_TAG.sub("", text)


def load_glossary(path) -> dict[str, str]:
    """Load a two-column ``source,target`` CSV glossary into a dict."""
    glossary: dict[str, str] = {}
    saw_data = False
    with open(Path(path), encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if not row or len(row) < 2:
                continue
            src, dst = row[0].strip(), row[1].strip()
            if not src or not dst or src.startswith("#"):
                continue
            if not saw_data and src.lower() in ("source", "src", "term", "original") and dst.lower() in (
                "target", "dst", "translation", "traducao", "tradução"
            ):
                saw_data = True
                continue
            saw_data = True
            glossary[src] = dst
    return glossary


WORD = re.compile(r"\w+")


class _GlossaryIndex:
    """Finds a glossary's terms in a text without trying every term on every text.

    A whole-term match always starts its first run of word characters at a word of the text (that is what
    the ``(?<!\\w)`` guard means), so only terms whose first word occurs in the text are checked, each with
    its own precompiled pattern. Terms whose first word is not plain ASCII (where Python's case folding and
    the regex engine's may differ) or that have no word characters are always checked.
    """

    def __init__(self, glossary: dict[str, str]):
        self.by_word: dict[str, list] = {}
        self.always: list = []
        for order, (src, dst) in enumerate(glossary.items()):
            entry = (order, src, dst, re.compile(r"(?<!\w)" + re.escape(src) + r"(?!\w)", re.I))
            first = WORD.search(src)
            if first and first.group().isascii():
                self.by_word.setdefault(first.group().casefold(), []).append(entry)
            else:
                self.always.append(entry)

    def matches(self, text: str) -> list[tuple[str, str]]:
        candidates = list(self.always)
        for word in {w.casefold() for w in WORD.findall(text)}:
            candidates += self.by_word.get(word, ())
        return [(src, dst) for _, src, dst, rx in sorted(candidates, key=lambda e: e[0]) if rx.search(text)]


_indexes: dict[int, tuple[dict, int, _GlossaryIndex]] = {}


def _index_for(glossary: dict[str, str]) -> _GlossaryIndex:
    cached = _indexes.get(id(glossary))
    if cached is None or cached[0] is not glossary or cached[1] != len(glossary):
        if len(_indexes) > 8:
            _indexes.clear()
        cached = (glossary, len(glossary), _GlossaryIndex(glossary))
        _indexes[id(glossary)] = cached
    return cached[2]


def matching_glossary(text: str, glossary: dict[str, str] | None) -> list[tuple[str, str]]:
    """Return glossary pairs whose source term appears as a whole term in ``text`` (in glossary order)."""
    if not glossary:
        return []
    return _index_for(glossary).matches(text)
