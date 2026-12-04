"""High-level operations shared by the command line and the GUI.

``prepare`` gets the machine ready (hardware probe, downloads, speed test) and saves the
result; ``translate_pdf`` runs one book from start, or from where it paused, to PDF + EPUB.
"""
import json
import shutil
import time
import traceback
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from . import hardware, install, paths
from .docmodel import Book
from .engine import Engine, EngineConfig, EngineStopped, describe_exit, make_translator
from .extract import extract
from .layout import write_layout_pdf
from .queue import ENGINE_ERRORS, JobStore, block_cache_key, legacy_cache_key, translate_book
from .render import write_epub, write_pdf
from .tune import measure


@dataclass
class Settings:
    backend: str
    server: str
    model: str
    slots: int
    words_per_second: float
    llama_build: str
    seconds_per_block: float = 0  # fixed cost of each request, measured on short texts
    real_words_per_second: float = 0  # learned from whole books; beats the short speed test once known

    def is_current(self) -> bool:
        return (self.llama_build == install.LLAMA_BUILD and Path(self.server).exists()
                and Path(self.model).exists())

    def engine_config(self) -> EngineConfig:
        return EngineConfig(server=Path(self.server), model=Path(self.model), slots=self.slots,
                            gpu=self.backend != "cpu")


def load_settings(path=None) -> Settings | None:
    path = Path(path or paths.config_path())
    try:
        return Settings(**json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return None


def save_settings(s: Settings, path=None):
    Path(path or paths.config_path()).write_text(json.dumps(asdict(s), indent=1), encoding="utf-8")


def estimate_seconds(book: Book, words_per_second: float, done_ids=frozenset(), seconds_per_block: float = 0) -> float:
    """Words over measured speed, plus a fixed cost per paragraph (books have many short ones)."""
    todo = [b for b in book.blocks if b.translatable and b.id not in done_ids]
    return sum(len(b.text.split()) for b in todo) / words_per_second + len(todo) * seconds_per_block


ENGINE_START_SECONDS = 45  # loading the model before the first paragraph
REAL_TEXT_FACTOR = 1.25  # real books translate ~20-25% slower than the calibration text (longer paragraphs)


def book_estimate(book: Book, settings: Settings, done_ids=frozenset()) -> float:
    """Seconds this computer needs for the rest of ``book``, as shown to the user before starting."""
    if settings.real_words_per_second:  # measured on real books: already includes every overhead
        return estimate_seconds(book, settings.real_words_per_second, done_ids) + ENGINE_START_SECONDS
    work = estimate_seconds(book, settings.words_per_second, done_ids, settings.seconds_per_block)
    return work * REAL_TEXT_FACTOR + ENGINE_START_SECONDS


LEARN_MIN_WORDS = 2000  # shorter runs say little about sustained speed


def learn_speed(settings: Settings, words: int, seconds: float) -> Settings:
    """Fold the speed of a finished translation into the settings (averaged with earlier books)."""
    observed = words / max(seconds, 1)
    old = settings.real_words_per_second
    return replace(settings, real_words_per_second=round((old + observed) / 2 if old else observed, 2))


def prepare(on_progress=None, should_stop=None, log=print) -> Settings:
    """Download what this machine needs and measure its speed. Safe to call again: finished steps are skipped."""
    progress = on_progress or (lambda stage, done, total: None)
    hw = hardware.probe()
    (paths.logs_dir() / "hardware.json").write_text(json.dumps(hw, indent=1), encoding="utf-8")
    log(f"Hardware: {hw['system']} {hw['machine']}, "
        f"{', '.join(g['name'] for g in hw['nvidia']) or 'no NVIDIA GPU'} -> {hw['backend']}")

    model = install.install_model(lambda d, t: progress("model", d, t), should_stop)
    # Try the best engine first; fall back if it cannot start (for example, an old driver).
    order = {"cuda": ["cuda", "vulkan", "cpu"], "vulkan": ["vulkan", "cpu"], "metal": ["metal", "cpu"],
             "cpu": ["cpu"]}[hw["backend"]]
    last_error = None
    for backend in order:
        try:
            server = install.install_engine(hw["system"], backend, lambda d, t: progress("engine", d, t),
                                            should_stop)
            cfg = EngineConfig(server=server, model=model, gpu=backend != "cpu")
            progress("speed test", 0, 1)
            result = measure(cfg, log_path=paths.logs_dir() / f"speedtest-{backend}.log",
                             on_step=lambda k, wps: log(f"  {k} at once: {wps:.1f} words/s"))
            progress("speed test", 1, 1)
        except (RuntimeError, TimeoutError, OSError) as e:
            log(f"{backend} did not work ({e}); trying the next option")
            last_error = e
            continue
        s = Settings(backend=backend, server=str(server), model=str(model), slots=result["slots"],
                     words_per_second=round(result["words_per_second"], 2), llama_build=install.LLAMA_BUILD,
                     seconds_per_block=round(result["seconds_per_block"], 3))
        save_settings(s)
        log(f"Ready: {backend}, {s.slots} paragraphs at once, {s.words_per_second:.0f} words/s")
        return s
    raise RuntimeError(f"no engine could start on this computer: {last_error}")


def _download_dirs() -> list[Path]:
    return [paths.engines_dir(), paths.models_dir(), paths.data_dir() / "downloads"]


def downloads_size() -> int:
    """Bytes taken by the downloaded engine and model."""
    return sum(f.stat().st_size for d in _download_dirs() if d.exists() for f in d.rglob("*") if f.is_file())


def remove_downloads():
    """Delete the engine and model (setup downloads them again when needed). Logs are kept for bug reports;
    translated books and their saved progress live next to the PDFs and are not touched."""
    for d in _download_dirs():
        shutil.rmtree(d, ignore_errors=True)
    paths.config_path().unlink(missing_ok=True)


def work_dir(pdf: Path, out_dir: Path, lang: str, *, create: bool = True) -> Path:
    d = out_dir / f"{pdf.stem}.{lang}.ratica"
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def translate_pdf(pdf, lang: str, settings: Settings | None = None, out_dir=None, source: str = "en",
                  server_url: str | None = None, keep_terms=(), on_progress=None, should_stop=None,
                  reflow_pdf: bool = False, *, book: Book | None = None,
                  glossary: dict[str, str] | None = None, engine: Engine | None = None, log=None) -> dict:
    """Translate one PDF. Returns {"finished", "pdf", "epub", "seconds", "stats"}; paused jobs resume on the next call.

    The PDF keeps the original page layout unless ``reflow_pdf`` asks for a newly typeset book;
    the EPUB is always reflowed. The engine is ``server_url`` (run by someone else), else ``engine`` (shared by
    several books), else one started here from ``settings``. An engine Ratica runs is restarted if it dies;
    ``log(message)`` hears about it.
    """
    pdf = Path(pdf)
    out_dir = Path(out_dir) if out_dir else pdf.parent
    work = work_dir(pdf, out_dir, lang)
    book = book if book is not None else extract(pdf)
    model_tag = Path(settings.model).name if settings and settings.model else ""
    cache_salt = f"{source}->{lang}:{model_tag}"

    errors: list[tuple[str, str]] = []
    with JobStore(work / "job.sqlite") as store:
        done_before = set(store.translations())
        new_words = sum(
            len(b.text.split()) for b in book.blocks
            if b.translatable and b.id not in done_before
            and not store.reusable(block_cache_key(b, keep_terms, glossary, cache_salt),
                                   legacy_cache_key(b, keep_terms, glossary))
        )
        t0 = time.monotonic()

        def run(url, slots):
            translator = make_translator(url, source, lang, glossary=glossary)
            return translate_book(book, store, translator, slots=slots, keep_terms=keep_terms,
                                  on_progress=on_progress, should_stop=should_stop,
                                  glossary=glossary, cache_salt=cache_salt, errors=errors)

        restarts: list[str] = []
        if server_url:
            finished = run(server_url, settings.slots if settings else 1)
        elif engine is not None:
            finished = _run_restarting(engine, run, engine.cfg.slots, store, restarts, log)
        else:
            with Engine(settings.engine_config(), log_path=work / "llama-server.log") as own:
                finished = _run_restarting(own, run, settings.slots, store, restarts, log)

        elapsed = time.monotonic() - t0
        kept_ids = set(store.kept_source_ids())
        failed_ids = set(store.failed_ids())
        translations = store.translations() if finished else {}

    if errors:  # blocks the engine could not translate: they stay in the original and are retried next run
        (work / "block-errors.txt").write_text("\n".join(f"{i}: {msg}" for i, msg in errors), encoding="utf-8")
    translatable_blocks = sum(1 for b in book.blocks if b.translatable)
    kept_pages = sorted({b.page for b in book.blocks if b.id in kept_ids})
    stats = {
        "translatable_blocks": translatable_blocks,
        "kept_source": len(kept_ids),
        "kept_source_pages": kept_pages,
        "failed_blocks": len(failed_ids),
        "failed_block_pages": sorted({b.page for b in book.blocks if b.id in failed_ids}),
        "skipped_fit": 0,
        "skipped_overlap": 0,
        "skipped_pages": [],
        "deduplicated_font_streams": 0,
        "engine_restarts": restarts,
    }
    result = {"finished": finished, "pdf": None, "epub": None, "seconds": elapsed, "stats": stats}
    # Learn this computer's real speed from whole books run on the installed engine.
    if finished and settings and settings.llama_build and new_words >= LEARN_MIN_WORDS:
        save_settings(learn_speed(settings, new_words, result["seconds"]))
    if finished:
        _write_outputs(book, translations, pdf, out_dir, lang, work, reflow_pdf, result, stats)
    return result


MAX_FRUITLESS_RESTARTS = 3  # restarts in a row that did not finish a single paragraph: something else is wrong


def _run_restarting(engine: Engine, run, slots: int, store: JobStore, restarts: list[str], log=None) -> bool:
    """``run(url, slots)`` on ``engine``; if the engine dies or stops answering, restart it and go on from where
    the work stopped (everything finished is already saved). ``restarts`` collects the reasons."""
    fruitless = 0
    done_at_restart = None  # blocks finished when the engine was last restarted
    while True:
        try:
            return run(engine.url, slots)
        except ENGINE_ERRORS as e:
            why = describe_exit(engine.exit_code())
            done = store.counts()[0]
            fruitless = fruitless + 1 if done == done_at_restart else 0
            if fruitless >= MAX_FRUITLESS_RESTARTS:
                raise EngineStopped(f"{why}, again and again without finishing a paragraph, so the run stops here; "
                                    f"the progress is saved: run the same command again to continue") from e
            restarts.append(why)
            if log:
                log(f"{why}; restarting it (the work done so far is saved)")
            done_at_restart = done
            try:
                engine.restart(why)
            except (RuntimeError, TimeoutError, OSError) as start_error:
                raise EngineStopped(f"{why}, and it could not be started again ({start_error}); the progress is "
                                    f"saved: run the same command again to continue") from start_error


def _write_outputs(book: Book, translations: dict[str, str], pdf: Path, out_dir: Path, lang: str, work: Path,
                   reflow_pdf: bool, result: dict, stats: dict):
    """Write the EPUB and the PDF. Hours of translation are already saved, so a failure in one output never
    costs the other: the EPUB comes first (it does not depend on the page layout), and if the layout PDF cannot
    be written, a reflowed PDF is written in its place. Details of any failure go to ``write-errors.txt``."""
    first_heading = next((b.id for b in book.blocks if b.kind == "heading"), None)
    book.title = translations.get(first_heading, book.title)
    failures: list[str] = []

    def attempt(what: str, write):
        try:
            return write()
        except Exception as e:
            failures.append(f"{what}: {type(e).__name__}: {e}\n{traceback.format_exc()}")
            stats["write_errors"].append(f"{what}: {type(e).__name__}: {e}")
            return None

    stats.setdefault("write_errors", [])
    stats.setdefault("warnings", [])
    epub_out = out_dir / f"{pdf.stem}.{lang}.epub"
    pdf_out = out_dir / f"{pdf.stem}.{lang}.pdf"
    result["epub"] = attempt("EPUB", lambda: write_epub(book, translations, epub_out, lang=lang))
    if reflow_pdf:
        result["pdf"] = attempt("reflowed PDF", lambda: write_pdf(book, translations, pdf_out, lang=lang))
    else:
        layout_report: dict = {}
        result["pdf"] = attempt("layout PDF",
                                lambda: write_layout_pdf(book, translations, pdf_out, report=layout_report))
        stats["skipped_fit"] = layout_report.get("skipped_fit", 0)
        stats["skipped_overlap"] = layout_report.get("skipped_overlap", 0)
        stats["skipped_pages"] = layout_report.get("skipped_pages", [])
        stats["failed_pages"] = layout_report.get("failed_pages", [])
        stats["deduplicated_font_streams"] = layout_report.get("deduplicated_font_streams", 0)
        stats["warnings"] += layout_report.get("warnings", [])
        if result["pdf"] is None:  # keep the translation usable: typeset a new PDF instead
            result["pdf"] = attempt("reflowed PDF (fallback)",
                                    lambda: write_pdf(book, translations, pdf_out, lang=lang))
            if result["pdf"] is not None:
                stats["pdf_fallback"] = "reflow"
    for path, key in ((pdf_out, "pdf"), (epub_out, "epub")):
        if result[key] is None:
            path.unlink(missing_ok=True)  # never leave a half-written file that looks finished
    if failures:
        (work / "write-errors.txt").write_text("\n\n".join(failures), encoding="utf-8")
    if result["pdf"] is None and result["epub"] is None:
        raise RuntimeError(f"the translation is saved, but no output file could be written; "
                           f"see {work / 'write-errors.txt'}")
