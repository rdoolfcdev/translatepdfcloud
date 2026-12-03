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


def matching_glossary(text: str, glossary: dict[str, str] | None) -> list[tuple[str, str]]:
    """Return glossary pairs whose source term appears as a whole term in ``text``."""
    if not glossary:
        return []
    hits = []
    for src, dst in glossary.items():
        if re.search(r"(?<!\w)" + re.escape(src) + r"(?!\w)", text, re.I):
            hits.append((src, dst))
    return hits
