"""Resumable translation job: every block's state lives in SQLite and is saved as soon as it is done.

Blocks are sent to the translator several at a time (``slots``). Identical source text is
translated once. A translation that drops a protected span is retried once and otherwise
replaced by the source text, so code and URLs are never corrupted.

One bad block never stops the book: a text the engine refuses is split into smaller pieces, and a
block that keeps failing is kept in the original language (status ``failed``) and retried on the
next run. Only an engine that stops answering altogether ends the run, with all finished work saved.
"""
import re
import sqlite3
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from .docmodel import Block, Book, text_hash
from .engine import TranslationRejected
from .protect import is_intact, matching_glossary, protect, unprotect

SCHEMA_VERSION = 2  # 1: keys were the plain text hash; 2: keys include language, model, keep terms and glossary
SCHEMA = """
CREATE TABLE IF NOT EXISTS blocks (
    id TEXT PRIMARY KEY,
    hash TEXT NOT NULL,
    src TEXT NOT NULL,
    translatable INTEGER NOT NULL,
    out TEXT,
    status TEXT NOT NULL DEFAULT 'pending'  -- pending | done | kept_source | failed
);
CREATE INDEX IF NOT EXISTS blocks_hash ON blocks(hash);
-- Every finished translation by source-text hash, so it survives blocks being renumbered.
CREATE TABLE IF NOT EXISTS cache (
    hash TEXT PRIMARY KEY,
    out TEXT NOT NULL,
    status TEXT NOT NULL
);
"""


def block_cache_key(block: Block, keep_terms=(), glossary: dict[str, str] | None = None,
                    cache_salt: str = "") -> str:
    """Cache key for ``block`` that invalidates only when its text, applicable rules, or model salt change."""
    matched_keep = sorted({t for t in (*keep_terms, *block.keep)
                           if t and re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", block.text)})
    matched_gloss = sorted(matching_glossary(block.text, glossary))
    if not matched_keep and not matched_gloss and not cache_salt:
        return block.hash
    parts = [block.hash]
    if cache_salt:
        parts.append(f"salt={cache_salt}")
    if matched_keep:
        parts.append("keep=" + "\x1f".join(matched_keep))
    if matched_gloss:
        parts.append("gloss=" + "\x1f".join(f"{s}={d}" for s, d in matched_gloss))
    return text_hash("\x1e".join(parts))


def legacy_cache_key(block: Block, keep_terms=(), glossary: dict[str, str] | None = None) -> str | None:
    """The key versions before the cache salt used (the plain text hash), so their finished work is reused
    after an update. Not for blocks that a do-not-translate term or a glossary term applies to: the old key
    did not record those rules, so the old translation may not follow them."""
    if matching_glossary(block.text, glossary):
        return None
    if any(t and re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", block.text) for t in keep_terms):
        return None
    return block.hash


class JobStore:
    def __init__(self, path):
        self.db = sqlite3.connect(Path(path))
        self.db.executescript(SCHEMA)
        if self.db.execute("PRAGMA user_version").fetchone()[0] < SCHEMA_VERSION:
            self.db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            self.db.commit()

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def load(self, book: Book, hashes: dict[str, str] | None = None):
        rows = [(b.id, hashes[b.id] if hashes else b.hash, b.text, int(b.translatable)) for b in book.blocks]
        # A block whose text or translation rules changed starts over; unchanged text is reused through its hash.
        self.db.executemany("""
            INSERT INTO blocks (id, hash, src, translatable) VALUES (?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET hash = excluded.hash, src = excluded.src,
                translatable = excluded.translatable, out = NULL, status = 'pending'
            WHERE blocks.hash != excluded.hash OR blocks.translatable != excluded.translatable""", rows)
        current = {b.id for b in book.blocks}
        stale = [(i,) for (i,) in self.db.execute("SELECT id FROM blocks") if i not in current]
        self.db.executemany("DELETE FROM blocks WHERE id = ?", stale)
        # Untranslatable blocks (code) are final as they are.
        self.db.execute("UPDATE blocks SET out = src, status = 'done' WHERE translatable = 0 AND status = 'pending'")
        # Blocks that failed last time get another chance.
        self.db.execute("UPDATE blocks SET out = NULL, status = 'pending' WHERE status = 'failed'")
        self.db.commit()

    def pending(self) -> list[tuple[str, str, str]]:
        return self.db.execute("SELECT id, hash, src FROM blocks WHERE status = 'pending' ORDER BY id").fetchall()

    def done_for_hash(self, h: str):
        return self.db.execute("SELECT out, status FROM cache WHERE hash = ?", (h,)).fetchone()

    def reusable(self, h: str, legacy: str | None = None):
        """A finished translation for key ``h``, or one saved under the ``legacy`` key by an older version."""
        row = self.done_for_hash(h)
        if row is None and legacy and legacy != h:
            old = self.done_for_hash(legacy)
            if old and old[1] == "done":
                row = old
        return row

    def save(self, ids, out: str, status: str, *, cache: bool = True):
        self.db.executemany("UPDATE blocks SET out = ?, status = ? WHERE id = ?", [(out, status, i) for i in ids])
        if cache:
            self.db.execute("INSERT OR REPLACE INTO cache (hash, out, status) "
                            "SELECT hash, ?, ? FROM blocks WHERE id = ?", (out, status, ids[0]))
        self.db.commit()

    def counts(self) -> tuple[int, int]:
        done, total = self.db.execute("SELECT SUM(status != 'pending'), COUNT(*) FROM blocks").fetchone()
        return done or 0, total

    def translations(self) -> dict[str, str]:
        return dict(self.db.execute("SELECT id, out FROM blocks WHERE status != 'pending'").fetchall())

    def status(self, block_id: str) -> str:
        return self.db.execute("SELECT status FROM blocks WHERE id = ?", (block_id,)).fetchone()[0]

    def kept_source_ids(self) -> list[str]:
        return [i for (i,) in self.db.execute("SELECT id FROM blocks WHERE status = 'kept_source'")]

    def failed_ids(self) -> list[str]:
        return [i for (i,) in self.db.execute("SELECT id FROM blocks WHERE status = 'failed'")]


MAX_GROWTH = 3  # a translation longer than 3x its source (+ slack) is an answer, not a translation


def looks_like_translation(src: str, out: str) -> bool:
    """Reject outputs where the model answered or explained the text instead of translating it."""
    return len(out) <= MAX_GROWTH * len(src) + 40


OPENING_QUOTES, CLOSING_QUOTES = "“\"‘«„", "”\"’»“"


def _clean(src: str, out: str) -> str:
    """Drop Markdown bold markers the model added on its own, and put back quotation marks that
    enclosed the whole source but were lost."""
    out = out.strip()
    if "**" not in src:
        out = out.replace("**", "")
    src = src.strip()
    if "“" in src and '"' in out and "“" not in out:  # the model wrote straight quotes: use the book's
        parts = out.split('"')
        out = "".join(p + ("“" if i % 2 == 0 else "”") for i, p in enumerate(parts[:-1])) + parts[-1]
    if src[:1] in OPENING_QUOTES and out and out[0] not in OPENING_QUOTES:
        out = src[0] + out
    if src[-1:] in CLOSING_QUOTES and out and out[-1] not in CLOSING_QUOTES:
        out = out + src[-1]
    return out


# "2 How Maps Are Made", "2.1 Measuring the ground": models tend to drop such numbers.
SECTION_NUMBER = re.compile(r"^(\d{1,2}(?:\.\d{1,3})*\.?\s+)(?=[A-Z])")
SECTION_TITLE_WORDS = 12


SHORT_WORDS = 3  # texts this short are translated with their page as context
CONTEXT_CHARS = 300


def page_contexts(book: Book) -> dict[int, str]:
    """For each page: its title (the largest text) and its longest passage, to tell short labels what they
    are about."""
    by_page: dict[int, list] = {}
    for b in book.blocks:
        if b.translatable and b.parts:
            by_page.setdefault(b.page, []).append(b)
    contexts = {}
    for page, blocks in by_page.items():
        title = max(blocks, key=lambda b: b.parts[0].size).text
        longest = max(blocks, key=lambda b: len(b.text)).text
        text = title if longest == title else f"{title}. {longest}"
        contexts[page] = text[:CONTEXT_CHARS]
    return contexts


# Longer texts are translated in pieces: one request must fit the engine's context (4096 tokens per slot)
# together with its answer. Scripts without spaces (Chinese, Japanese) use about one token per character.
MAX_PIECE_CHARS = 2400
MAX_PIECE_CHARS_CJK = 900
MIN_PIECE_CHARS = 200  # below this a refused text is kept as it is instead of being split further
CJK = re.compile(r"[぀-ヿ一-鿿가-힯]")
CJK_STOPS = "。！？"
SENTENCE_BREAK = re.compile(r"(?<=[.!?…])\s+|(?<=[。！？])")


def piece_limit(text: str) -> int:
    return MAX_PIECE_CHARS_CJK if len(CJK.findall(text)) > 0.3 * max(len(text), 1) else MAX_PIECE_CHARS


def join_pieces(pieces: list[str]) -> str:
    """Join translated pieces: with a space, except after or before Chinese/Japanese text."""
    text = ""
    for p in pieces:
        if not p:
            continue
        glue = "" if not text or text[-1] in CJK_STOPS or CJK.match(p[0]) else " "
        text += glue + p
    return text


def _split_words(sentence: str, limit: int) -> list[str]:
    pieces, current = [], ""
    for word in sentence.split(" "):
        while len(word) > limit:  # a run with no spaces at all: cut it
            if current:
                pieces.append(current)
                current = ""
            pieces.append(word[:limit])
            word = word[limit:]
        candidate = f"{current} {word}" if current else word
        if len(candidate) <= limit:
            current = candidate
        else:
            pieces.append(current)
            current = word
    if current:
        pieces.append(current)
    return [p for p in pieces if p.strip()]


def split_long_text(text: str, limit: int) -> list[str]:
    """Split ``text`` into pieces of at most ``limit`` characters, at sentence ends where possible."""
    if len(text) <= limit:
        return [text]
    pieces, current = [], ""
    for sentence in (s for s in SENTENCE_BREAK.split(text) if s and s.strip()):
        if len(sentence) > limit:
            if current:
                pieces.append(current)
                current = ""
            pieces += _split_words(sentence, limit)
            continue
        candidate = join_pieces([current, sentence])
        if len(candidate) <= limit:
            current = candidate
        else:
            pieces.append(current)
            current = sentence
    if current:
        pieces.append(current)
    return pieces


def _translate_pieces(pieces: list[str], translate, keep_terms) -> tuple[str, str]:
    results = [_translate_one(p, translate, keep_terms) for p in pieces]
    status = "done" if all(s == "done" for _, s in results) else "kept_source"
    return join_pieces([out for out, _ in results]), status


def _translate_one(src: str, translate, keep_terms, context: str | None = None) -> tuple[str, str]:
    number = SECTION_NUMBER.match(src)
    if number and len(src.split()) <= SECTION_TITLE_WORDS:
        out, status = _translate_one(src[number.end():], translate, keep_terms, context)
        return (number.group(1) + out, status) if status == "done" else (src, status)
    limit = piece_limit(src)
    if len(src) > limit:
        return _translate_pieces(split_long_text(src, limit), translate, keep_terms)
    tagged, spans = protect(src, keep_terms)
    with_context = context and getattr(translate, "accepts_context", False)
    for _ in range(2):
        try:
            raw = translate(tagged, context=context) if with_context else translate(tagged)
        except TranslationRejected:
            # Refused or cut off: smaller pieces usually work; a short text stays in the original.
            halves = split_long_text(src, max(len(src) // 2, MIN_PIECE_CHARS))
            if len(halves) > 1:
                return _translate_pieces(halves, translate, keep_terms)
            return src, "kept_source"
        out = _clean(src, raw)
        if is_intact(out, spans) and looks_like_translation(tagged, out):
            return unprotect(out), "done"
    return src, "kept_source"


# The engine itself is unreachable (crashed, killed, out of memory): no block can succeed until it is back.
ENGINE_ERRORS = (ConnectionError, TimeoutError, requests.ConnectionError, requests.Timeout)
MAX_BLOCK_ATTEMPTS = 3  # a block that fails this often for other reasons is kept in the original for now


def translate_book(book: Book, store: JobStore, translate, *, slots: int = 1, keep_terms=(), on_progress=None,
                   should_stop=None, glossary: dict[str, str] | None = None, cache_salt: str = "",
                   errors: list | None = None) -> bool:
    """Translate every pending block of ``book`` with ``translate(text) -> text`` and save it in ``store``.

    Returns True when the whole book is done, False when ``should_stop()`` asked to pause;
    work in flight is finished and saved before returning. A block that keeps failing is saved in the
    original language with status ``failed`` (and its error appended to ``errors``); if the engine stops
    answering, the run ends with that error once the work in flight is saved.
    """
    hashes = {b.id: block_cache_key(b, keep_terms, glossary, cache_salt) for b in book.blocks}
    store.load(book, hashes=hashes)
    legacy = {b.id: legacy_cache_key(b, keep_terms, glossary) for b in book.blocks}
    inline_code = {b.id: b.keep for b in book.blocks}

    # Group pending blocks by source text; reuse anything already translated.
    groups: dict[str, list[str]] = {}
    sources: dict[str, str] = {}
    terms: dict[str, list[str]] = {}
    contexts: dict[str, str | None] = {}
    page_of = {b.id: b.page for b in book.blocks}
    page_context = page_contexts(book)
    for block_id, h, src in store.pending():
        prior = store.reusable(h, legacy.get(block_id))
        if prior:
            store.save([block_id], *prior)
            continue
        groups.setdefault(h, []).append(block_id)
        sources[h] = src
        terms[h] = [*keep_terms, *inline_code.get(block_id, [])]
        if h not in contexts:
            short = len(src.split()) <= SHORT_WORDS
            contexts[h] = page_context.get(page_of.get(block_id)) if short else None

    def report():
        if on_progress:
            on_progress(*store.counts())

    report()
    todo = deque(groups)
    attempts: Counter = Counter()
    engine_failures = 0
    max_engine_failures = max(1, slots) + 2  # every slot failed, and then some: the engine is gone
    fatal: BaseException | None = None
    stopped = False
    with ThreadPoolExecutor(max_workers=max(1, slots)) as pool:
        in_flight = {}
        while todo or in_flight:
            # Keep exactly `slots` blocks in flight, in reading order, unless asked to pause.
            while todo and len(in_flight) < max(1, slots) and not stopped and fatal is None:
                if should_stop and should_stop():
                    stopped = True
                    break
                h = todo.popleft()
                in_flight[pool.submit(_translate_one, sources[h], translate, terms[h], contexts[h])] = h
            if not in_flight:
                break
            fut = next(as_completed(in_flight))
            h = in_flight.pop(fut)
            try:
                out, status = fut.result()
            except ENGINE_ERRORS as e:
                todo.appendleft(h)  # stays pending; tried again first
                engine_failures += 1
                if engine_failures >= max_engine_failures and fatal is None:
                    fatal = e  # stop sending; finish and save what is in flight, then report the error
                continue
            except Exception as e:  # something about this block: retry it later, then keep the original
                engine_failures = 0
                attempts[h] += 1
                if attempts[h] < MAX_BLOCK_ATTEMPTS:
                    todo.append(h)
                    continue
                out, status = sources[h], "failed"
                if errors is not None:
                    errors.append((groups[h][0], f"{type(e).__name__}: {e}"))
            else:
                engine_failures = 0
            # A failure is not cached, so the next run tries the block again.
            store.save(groups[h], out, status, cache=status != "failed")
            report()
    if fatal is not None:
        raise fatal
    return not todo
