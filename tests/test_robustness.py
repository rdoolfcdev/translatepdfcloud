"""Long Colab runs: a bad block, a damaged PDF or a large glossary must never cost the finished work."""
import hashlib
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pymupdf
import pytest

from ratica import lifeline
from ratica.docmodel import Block, Book
from ratica.engine import TranslationRejected, TranslationTruncated, make_translator, server_args, EngineConfig
from ratica.protect import matching_glossary
from ratica.queue import (JobStore, _translate_one, block_cache_key, join_pieces, split_long_text,
                          translate_book)


def make_book(*texts):
    return Book(source="x.pdf", title="x",
                blocks=[Block(id=f"b{i}", kind="paragraph", text=t, page=1) for i, t in enumerate(texts)])


def serve(handler_body):
    """A one-route HTTP server; ``handler_body(handler, body) -> (status, dict)``."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            status, reply = handler_body(self, body)
            data = json.dumps(reply).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


# --- glossary -----------------------------------------------------------------------------------------------------

def _naive(text, glossary):
    return [(s, d) for s, d in glossary.items() if re.search(r"(?<!\w)" + re.escape(s) + r"(?!\w)", text, re.I)]


def test_glossary_index_finds_exactly_what_the_plain_search_finds():
    glossary = {"hash": "hash", "hash table": "tabela hash", "C++": "C++", ".NET": ".NET", "Node.js": "Node.js",
                "→": "→", "Café": "Café", "naïve": "ingênuo", "x": "xis", "_init": "_init"}
    texts = ["A HASH TABLE in C++ and .NET", "index of the hash", "Node.js → café naïve",
             "ASP.NET uses x and __init__ but not _init()", "nothing here", "hash-table hashing"]
    for text in texts:
        assert matching_glossary(text, glossary) == _naive(text, glossary), text


def test_large_glossary_is_fast():
    glossary = {f"term{i} word": f"termo{i}" for i in range(2000)}
    blocks = [f"This paragraph number {i} talks about term{i % 2000} word and other things." for i in range(1000)]
    t0 = time.perf_counter()
    hits = [matching_glossary(b, glossary) for b in blocks]
    assert time.perf_counter() - t0 < 5  # was ~95 s with one regex per term per block
    assert hits[7] == [("term7 word", "termo7")]


# --- long texts and refused requests -------------------------------------------------------------------------------

def test_long_text_is_split_at_sentences_and_joined_back():
    text = " ".join(f"Sentence number {i} says something useful about tables." for i in range(80))
    pieces = split_long_text(text, 500)
    assert len(pieces) > 1 and all(len(p) <= 500 for p in pieces)
    assert all(p.endswith(".") for p in pieces)
    assert join_pieces(pieces) == text


def test_a_sentence_without_spaces_is_cut_to_fit():
    pieces = split_long_text("字" * 2500, 900)
    assert all(len(p) <= 900 for p in pieces) and join_pieces(pieces) == "字" * 2500


def test_a_very_long_paragraph_is_translated_in_pieces():
    sent = []

    def translate(text):
        sent.append(text)
        return text.upper()

    src = " ".join(f"Line {i} of a very long paragraph about trees." for i in range(120))
    out, status = _translate_one(src, translate, [])
    assert status == "done" and out == src.upper()
    assert len(sent) > 1 and all(len(t) <= 2400 for t in sent)


def test_a_refused_text_is_split_and_retried():
    def translate(text):
        if len(text) > 300:
            raise TranslationRejected("HTTP 400: the request exceeds the available context size")
        return text.upper()

    src = " ".join(f"Sentence {i} is here." for i in range(40))
    out, status = _translate_one(src, translate, [])
    assert status == "done" and out == src.upper()


def test_a_short_refused_text_keeps_the_original():
    def translate(text):
        raise TranslationTruncated("cut off")

    assert _translate_one("Short text.", translate, []) == ("Short text.", "kept_source")


def test_http_400_is_a_rejection_not_a_crash():
    srv, url = serve(lambda h, body: (400, {"error": {"message": "exceeds the available context size"}}))
    try:
        with pytest.raises(TranslationRejected):
            make_translator(url, "en", "pt")("Hello.")
    finally:
        srv.shutdown()


def test_an_answer_still_cut_off_after_the_retry_is_not_saved():
    srv, url = serve(lambda h, body: (200, {"choices": [{"finish_reason": "length",
                                                         "message": {"content": "Cut"}}]}))
    try:
        with pytest.raises(TranslationTruncated):
            make_translator(url, "en", "pt")("Hello world.")
    finally:
        srv.shutdown()


# --- one bad block, or a dead engine --------------------------------------------------------------------------------

def test_a_block_that_keeps_failing_does_not_stop_the_book(tmp_path):
    def translate(text):
        if "bad" in text:
            raise ValueError("unexpected answer")
        return text.upper()

    errors = []
    db = tmp_path / "job.sqlite"
    with JobStore(db) as store:
        assert translate_book(make_book("good one", "bad one", "good two"), store, translate, errors=errors)
        assert store.translations() == {"b0": "GOOD ONE", "b1": "bad one", "b2": "GOOD TWO"}
        assert store.failed_ids() == ["b1"]
    assert errors and errors[0][0] == "b1"

    calls = []  # the next run tries the failed block again, and only that one
    with JobStore(db) as store:
        translate_book(make_book("good one", "bad one", "good two"), store,
                       lambda t: calls.append(t) or t.upper())
        assert calls == ["bad one"] and store.failed_ids() == []


def test_a_dead_engine_ends_the_run_and_keeps_finished_work(tmp_path):
    lock = threading.Lock()
    done = []

    def translate(text):
        with lock:
            if len(done) >= 3:
                raise ConnectionError("engine stopped")
            done.append(text)
        return text.upper()

    db = tmp_path / "job.sqlite"
    with pytest.raises(ConnectionError):
        translate_book(make_book(*[f"p{i}" for i in range(10)]), JobStore(db), translate, slots=2)
    with JobStore(db) as store:
        assert len(store.translations()) == 3
        assert len(store.pending()) == 7


# --- resuming work saved by older versions -------------------------------------------------------------------------

def test_work_saved_before_the_cache_salt_is_reused(tmp_path):
    book = make_book(*[f"Paragraph {i} about hash tables." for i in range(5)])
    db = tmp_path / "job.sqlite"
    with JobStore(db) as store:  # the old keys: the plain text hash
        translate_book(book, store, str.upper)
    calls = []
    with JobStore(db) as store:
        translate_book(book, store, lambda t: calls.append(t) or t.upper(), cache_salt="en->pt:model.gguf")
        assert calls == [] and len(store.translations()) == 5


def test_old_work_is_not_reused_where_a_glossary_now_applies(tmp_path):
    book = make_book("A closure captures variables.", "Plain sentence.")
    db = tmp_path / "job.sqlite"
    with JobStore(db) as store:
        translate_book(book, store, str.upper)
    calls = []
    with JobStore(db) as store:
        translate_book(book, store, lambda t: calls.append(t) or t.upper(), cache_salt="en->pt:m",
                       glossary={"closure": "clausura"})
    assert calls == ["A closure captures variables."]


def test_new_keys_differ_from_the_legacy_key():
    b = make_book("Some text.").blocks[0]
    assert block_cache_key(b, cache_salt="en->pt:m") != b.hash


# --- downloads ------------------------------------------------------------------------------------------------------

def test_a_complete_partial_download_is_finished_not_stuck(tmp_path):
    from ratica.install import download
    data = bytes(range(256)) * 100
    sha = hashlib.sha256(data).hexdigest()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            start = int(self.headers["Range"].split("=")[1].split("-")[0]) if "Range" in self.headers else 0
            if start >= len(data):
                self.send_response(416)
                self.end_headers()
                return
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(data) - start))
            self.end_headers()
            self.wfile.write(data[start:])

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        (tmp_path / "f.bin.part").write_bytes(data)
        path = download(f"http://127.0.0.1:{srv.server_address[1]}/f", tmp_path / "f.bin", sha)
        assert path.read_bytes() == data and not (tmp_path / "f.bin.part").exists()
    finally:
        srv.shutdown()


# --- orphan engines -------------------------------------------------------------------------------------------------

class FakeProc:
    def __init__(self, pid, exe, cmdline=None):
        self.pid = pid
        self.info = {"pid": pid, "exe": exe, "cmdline": cmdline}
        self.killed = False

    def ppid(self):
        return 1

    def create_time(self):
        return 100.0

    def kill(self):
        self.killed = True


def test_only_marked_engines_are_stopped_in_a_shared_folder(tmp_path, monkeypatch):
    shared = tmp_path / "usr-bin"
    mine = FakeProc(1, str(shared / "llama-server"), ["llama-server", "--alias", lifeline.ENGINE_MARK])
    service = FakeProc(2, str(shared / "llama-server"), ["llama-server", "--port", "8080"])
    other_tool = FakeProc(3, str(shared / "tmux"), ["tmux"])
    own_dir_tool = FakeProc(4, str(tmp_path / "engines" / "b1" / "llama-cli"), ["llama-cli"])
    procs = [mine, service, other_tool, own_dir_tool]
    monkeypatch.setattr(lifeline.psutil, "process_iter", lambda attrs=None: iter(procs))
    monkeypatch.setattr(lifeline, "_start_time", lambda pid: None)
    assert lifeline.kill_orphans(tmp_path / "engines", foreign_dirs=[shared]) == 1
    assert [p.killed for p in procs] == [True, False, False, False]


def test_engines_carry_the_mark(tmp_path):
    args = server_args(EngineConfig(server=tmp_path / "s", model=tmp_path / "m.gguf"), port=9000)
    assert args[args.index("--alias") + 1] == lifeline.ENGINE_MARK


# --- writing the outputs --------------------------------------------------------------------------------------------

def test_a_failing_layout_pdf_still_gives_an_epub_and_a_reflowed_pdf(book_pdf, fake_llama, tmp_path, monkeypatch):
    from ratica import service

    def broken(*a, **k):
        raise pymupdf.mupdf.FzErrorFormat("code=7: cannot find object in xref (4 0 R)")

    monkeypatch.setattr(service, "write_layout_pdf", broken)
    url, _ = fake_llama
    out = tmp_path / "out"
    result = service.translate_pdf(book_pdf, "tr", out_dir=out, server_url=url)
    assert result["epub"].exists() and result["pdf"].exists()
    assert result["stats"]["pdf_fallback"] == "reflow"
    assert "cannot find object" in (out / "book.tr.ratica" / "write-errors.txt").read_text(encoding="utf-8")


def test_failing_font_deduplication_never_loses_the_book(book_pdf, fake_llama, tmp_path, monkeypatch):
    from ratica import layout, service

    def broken(doc, stats=None):
        raise RuntimeError("damaged font table")

    monkeypatch.setattr(layout, "deduplicate_fonts", broken)
    url, _ = fake_llama
    result = service.translate_pdf(book_pdf, "tr", out_dir=tmp_path / "out", server_url=url)
    assert result["pdf"].exists() and "pdf_fallback" not in result["stats"]
    assert any("deduplication skipped" in w for w in result["stats"]["warnings"])


def test_a_failing_compact_save_falls_back_to_a_plain_save(book_pdf, fake_llama, tmp_path, monkeypatch):
    from ratica import service
    real_save = pymupdf.Document.save

    def picky_save(self, *a, **k):
        if k.get("garbage") == 2:
            raise RuntimeError("cannot compact this file")
        return real_save(self, *a, **k)

    monkeypatch.setattr(pymupdf.Document, "save", picky_save)
    url, _ = fake_llama
    result = service.translate_pdf(book_pdf, "tr", out_dir=tmp_path / "out", server_url=url)
    assert result["pdf"].exists() and "pdf_fallback" not in result["stats"]
    with pymupdf.open(result["pdf"]) as doc:
        assert len(doc) == 3


def test_nothing_written_is_a_clear_error_and_no_half_files(book_pdf, fake_llama, tmp_path, monkeypatch):
    from ratica import service

    def broken(*a, **k):
        raise RuntimeError("disk full")

    for name in ("write_layout_pdf", "write_pdf", "write_epub"):
        monkeypatch.setattr(service, name, broken)
    url, _ = fake_llama
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="translation is saved"):
        service.translate_pdf(book_pdf, "tr", out_dir=out, server_url=url)
    assert not (out / "book.tr.pdf").exists() and not (out / "book.tr.epub").exists()


# --- command line ---------------------------------------------------------------------------------------------------

def test_one_broken_book_does_not_stop_the_others(fake_llama, tmp_path):
    from conftest import write_pages
    from ratica.cli import main
    folder = tmp_path / "books"
    folder.mkdir()
    write_pages(folder / "a.pdf", [[("A closure captures variables.", "helv", 11, 90)]])
    (folder / "broken.pdf").write_bytes(b"this is not a pdf")
    write_pages(folder / "c.pdf", [[("A thread runs concurrently.", "helv", 11, 90)]])
    url, _ = fake_llama
    out = tmp_path / "out"
    assert main(["translate", str(folder), "--to", "pt", "--source", "en", "--server-url", url,
                 "--out", str(out)]) == 1
    assert (out / "a.pt.pdf").exists() and (out / "c.pt.pdf").exists()


def test_translations_into_other_languages_are_not_translated_again(fake_llama, tmp_path):
    from conftest import write_pages
    from ratica.cli import _collect_pdfs
    folder = tmp_path / "books"
    folder.mkdir()
    for name in ("book.pdf", "book.de.pdf", "notes.de.pdf"):
        write_pages(folder / name, [[("Text.", "helv", 11, 90)]])
    pdfs, _ = _collect_pdfs([str(folder)], "pt")
    assert sorted(p.name for p in pdfs) == ["book.pdf", "notes.de.pdf"]  # no notes.pdf: a book of its own


def test_unknown_language_and_zero_slots_are_rejected(tmp_path):
    from ratica.cli import main
    with pytest.raises(SystemExit):
        main(["translate", str(tmp_path / "x.pdf"), "--to", "portuguese"])
    with pytest.raises(SystemExit):
        main(["translate", str(tmp_path / "x.pdf"), "--to", "pt", "--slots", "0"])


def test_a_book_already_in_the_target_language_is_not_sent(fake_llama, tmp_path, capsys):
    from conftest import write_pages
    from ratica.cli import main
    url, seen = fake_llama
    pdf = write_pages(tmp_path / "en.pdf", [[("This book is written in English and stays in English.", "helv", 11, 90)]])
    assert main(["translate", str(pdf), "--to", "en", "--source", "en", "--server-url", url]) == 2
    assert seen == [] and "already in English" in capsys.readouterr().err


# --- an engine that dies mid-book (Colab: the out-of-memory killer ends llama-server without a word) ---------------

# A stand-in for llama-server, started by the real Engine. After `crash_after` translations it exits at once, as if
# killed: once if `marker` names a file (created on the crash), on every start if `marker` is "-".
FAKE_SERVER = r'''
import json, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
port, marker, crash_after = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
served = 0

class Handler(BaseHTTPRequestHandler):
    def _send(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send({"status": "ok"})

    def do_POST(self):
        global served
        self.rfile.read(int(self.headers["Content-Length"]))
        served += 1
        if served > crash_after and (marker == "-" or not os.path.exists(marker)):
            if marker != "-":
                open(marker, "w").close()
            print("fake engine: killed", flush=True)
            os._exit(3)
        self._send({"choices": [{"message": {"content": "Merhaba."}, "finish_reason": "stop"}]})

    def log_message(self, *a):
        pass

print("fake engine ready", flush=True)
ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
'''


@pytest.fixture
def fake_engine(monkeypatch, tmp_path):
    """Make the real Engine start FAKE_SERVER; returns ``configure(marker, crash_after, slots) -> Settings``."""
    import functools
    import sys
    from ratica import engine as engine_mod, service

    # No waiting between retries: a dead engine is noticed at once.
    monkeypatch.setattr(service, "make_translator",
                        functools.partial(engine_mod.make_translator, retries=0, retry_delay=0))

    def configure(marker: str, crash_after: int, slots: int = 2):
        monkeypatch.setattr(engine_mod, "server_args", lambda cfg, port: [
            sys.executable, "-I", "-c", FAKE_SERVER, str(port), marker, str(crash_after)])
        return service.Settings("gpu", str(tmp_path / "llama-server"), str(tmp_path / "m.gguf"), slots, 0, "")

    return configure


def test_engine_args_keep_the_prompt_cache_small(tmp_path):
    args = server_args(EngineConfig(server=tmp_path / "s", model=tmp_path / "m.gguf"), port=9000)
    assert args[args.index("--cache-ram") + 1] == "1024"  # llama-server's default, 8 GiB, sank a 12 GB Colab VM


def test_the_way_an_engine_ended_is_put_in_words():
    from ratica.engine import describe_exit
    assert "ran out of memory" in describe_exit(-9)
    assert describe_exit(None) == "llama-server stopped answering"
    assert describe_exit(3) == "llama-server exited with code 3"


def test_a_dead_engine_is_restarted_and_the_book_finishes(book_pdf, fake_engine, tmp_path):
    from ratica import service
    settings = fake_engine(str(tmp_path / "crashed-once"), crash_after=2)
    heard = []
    out = tmp_path / "out"
    result = service.translate_pdf(book_pdf, "tr", settings, out_dir=out, log=heard.append)
    assert result["finished"] and result["pdf"].exists() and result["epub"].exists()
    assert result["stats"]["engine_restarts"] == ["llama-server exited with code 3"]
    assert result["stats"]["failed_blocks"] == 0
    assert heard and "restarting it" in heard[0]
    log = (out / "book.tr.ratica" / "llama-server.log").read_text(encoding="utf-8")
    assert "fake engine: killed" in log and "Ratica restarted llama-server" in log  # the crash stays in the log


def test_an_engine_that_keeps_dying_stops_with_a_clear_error(book_pdf, fake_engine, tmp_path):
    from ratica import service
    from ratica.engine import EngineStopped
    settings = fake_engine("-", crash_after=0, slots=1)
    heard = []
    with pytest.raises(EngineStopped, match="run the same command again"):
        service.translate_pdf(book_pdf, "tr", settings, out_dir=tmp_path / "out", log=heard.append)
    assert len(heard) == service.MAX_FRUITLESS_RESTARTS  # it tried a few times, then gave up


def test_the_engine_restarts_on_a_new_port_and_keeps_its_log(fake_engine, tmp_path):
    from ratica.engine import Engine
    settings = fake_engine("-", crash_after=99)
    log = tmp_path / "engine.log"
    with Engine(settings.engine_config(), log_path=log, timeout_s=30) as engine:
        first_url = engine.url
        engine.proc.kill()
        engine.proc.wait(timeout=10)
        assert engine.exit_code() is not None
        engine.restart("test")
        assert engine.exit_code() is None and engine.url != first_url
    text = log.read_text(encoding="utf-8")
    assert text.count("fake engine ready") == 2 and "Ratica restarted llama-server: test" in text


def test_the_command_line_explains_a_dead_engine_without_a_traceback(book_pdf, fake_engine, tmp_path, monkeypatch,
                                                                     capsys):
    from ratica.cli import main
    monkeypatch.setenv("RATICA_HOME", str(tmp_path / "home"))
    fake_engine("-", crash_after=0, slots=1)
    code = main(["translate", str(book_pdf), "--to", "tr", "--source", "en", "--slots", "1",
                 "--llama-server", str(tmp_path / "llama-server"), "--model", str(tmp_path / "m.gguf"),
                 "--out", str(tmp_path / "out")])
    err = capsys.readouterr().err
    assert code == 1 and "Traceback" not in err
    assert "error: llama-server exited with code 3" in err and "run the same command again" in err
