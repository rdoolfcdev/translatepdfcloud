"""Command line.

    ratica setup                      download the engine and model, run the speed test
    ratica translate book.pdf --to tr translate (sets itself up on first use)
    ratica info                       hardware and settings, for bug reports

Work is saved as it goes, so running the same translate command again continues where it stopped.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from . import __version__, hardware, lifeline, paths
from .detect import detect_language
from .engine import Engine, language_name
from .extract import extract
from .protect import load_glossary
from .service import Settings, book_estimate, load_settings, prepare, translate_pdf


def _err(msg):
    print(msg, file=sys.stderr)


def _progress_printer():
    start, first = time.monotonic(), None

    def show(done, total):
        nonlocal first
        if first is None:
            first = done  # blocks already done before this run (resume, code)
        elapsed = time.monotonic() - start
        rate = (done - first) / elapsed if elapsed > 0 else 0
        # Like the window: only once enough parts are done for the speed to mean something.
        eta = (f", about {int((total - done) / rate // 60) + 1} min left" if done - first >= 20 and done < total
               else "")
        print(f"\rTranslated {done}/{total} blocks{eta}   ", end="", file=sys.stderr, flush=True)

    return show


def _download_printer():
    def show(stage, done, total):
        if total > 1:
            print(f"\r{stage}: {done / 2**20:,.0f} / {total / 2**20:,.0f} MB   ", end="", file=sys.stderr, flush=True)
        elif stage == "speed test" and done == 0:
            print("\nMeasuring speed (about a minute)...", file=sys.stderr)
    return show


def _ready_settings() -> Settings:
    s = load_settings()
    if s and s.is_current():
        return s
    _err("First run: getting Ratica ready. This downloads about 5 GB once.")
    return prepare(on_progress=_download_printer(), log=_err)


def setup_command(a) -> int:
    prepare(on_progress=_download_printer(), log=_err)
    return 0


def info_command(a) -> int:
    hw = hardware.probe()
    s = load_settings()
    print(f"Ratica {__version__}")
    print(f"System: {hw['system']} {hw['machine']}")
    print(f"NVIDIA GPUs: {', '.join(f'{g['name']} ({g['total_mib']} MiB)' for g in hw['nvidia']) or 'none'}")
    print(f"Backend: {s.backend if s else hw['backend']}")
    print(json.dumps(s.__dict__, indent=1) if s else "Not set up yet: run `ratica setup`.")
    print(f"Data folder: {paths.data_dir()}")
    return 0


def _collect_pdfs(raw_paths: list[str], target_lang: str) -> tuple[list[Path] | None, str | None]:
    pdfs: list[Path] = []
    suffix = f".{target_lang}.pdf".lower()
    for raw in raw_paths:
        p = Path(raw)
        if not p.exists():
            return None, f"error: {p} not found"
        if p.is_dir():
            found = [
                f for f in sorted(p.iterdir(), key=lambda x: x.name.lower())
                if f.is_file() and not f.name.startswith(".") and f.suffix.lower() == ".pdf"
                and not f.name.lower().endswith(suffix)
            ]
            pdfs.extend(found)
        else:
            pdfs.append(p)
    if not pdfs:
        return None, "error: no PDF files found"
    return pdfs, None


def _report_stats(stats: dict):
    if stats.get("translatable_blocks", 1) == 0:
        _err("Warning: no translatable text found (this PDF may be scanned/image-only).")
        return
    notes = []
    if stats.get("kept_source"):
        pages = ", ".join(map(str, stats.get("kept_source_pages", [])[:15]))
        notes.append(f"{stats['kept_source']} kept in original after protection/length check (pages: {pages})")
    if stats.get("skipped_fit") or stats.get("skipped_overlap"):
        total = stats.get("skipped_fit", 0) + stats.get("skipped_overlap", 0)
        pages = ", ".join(map(str, stats.get("skipped_pages", [])[:15]))
        notes.append(f"{total} kept in original to avoid layout overflow/overlap (pages: {pages})")
    if notes:
        _err("Note: " + "; ".join(notes))


def translate_command(a) -> int:
    pdfs, err = _collect_pdfs(a.pdf, a.to)
    if err:
        _err(err)
        return 2

    glossary = None
    if a.glossary:
        gpath = Path(a.glossary)
        if not gpath.exists():
            _err(f"error: glossary {gpath} not found")
            return 2
        glossary = load_glossary(gpath)

    keep = [t.strip() for t in a.keep.split(",") if t.strip()] if a.keep else []
    use_installed = not (a.server_url or (a.llama_server and a.model))
    if a.server_url:
        settings = Settings("external", "", "", a.slots or 1, 0, "")
    elif a.llama_server and a.model:
        settings = Settings("cpu" if a.cpu else "gpu", a.llama_server, a.model, a.slots or 1, 0, "")
    else:
        settings = _ready_settings()
        if a.slots:
            settings.slots = a.slots

    def run_one(pdf: Path, shared_url: str | None):
        book = extract(pdf)
        source = a.source
        if source == "auto":
            sample = " ".join(b.text for b in book.blocks if b.translatable)[:20000]
            source = detect_language(sample) or "en"
            _err(f"Source language: {language_name(source)} (detected; use --source to change it)")
        if use_installed:
            minutes = book_estimate(book, settings) / 60
            _err(f"Estimated time on this computer: about {max(1, round(minutes))} min")
        result = translate_pdf(
            pdf, a.to, settings, out_dir=a.out, source=source, server_url=shared_url,
            keep_terms=keep, on_progress=_progress_printer(), reflow_pdf=a.reflow,
            book=book, glossary=glossary,
        )
        _err("")
        _report_stats(result.get("stats") or {})
        _err(f"Wrote {result['pdf']}\nWrote {result['epub']}")

    if len(pdfs) > 1 and not a.server_url:
        with Engine(settings.engine_config(), log_path=paths.logs_dir() / "batch-llama-server.log") as engine:
            for idx, pdf in enumerate(pdfs, 1):
                _err(f"[{idx}/{len(pdfs)}] {pdf.name}")
                run_one(pdf, engine.url)
    else:
        for idx, pdf in enumerate(pdfs, 1):
            if len(pdfs) > 1:
                _err(f"[{idx}/{len(pdfs)}] {pdf.name}")
            run_one(pdf, a.server_url)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ratica", description="Translate PDF books on your own computer.")
    ap.add_argument("--version", action="version", version=f"ratica {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    sub.add_parser("setup", help="download the engine and model and measure this computer's speed")
    sub.add_parser("info", help="show hardware and settings (useful for bug reports)")

    t = sub.add_parser("translate", help="translate PDF file(s) or folder(s) into PDF + EPUB")
    t.add_argument("pdf", nargs="+", help="PDF file(s) or folder(s) to translate")
    t.add_argument("--to", required=True, help="target language code, e.g. tr, de, zh")
    t.add_argument("--source", default="auto", help="source language code (default: detected from the book)")
    t.add_argument("--out", help="output folder (default: next to the PDF)")
    t.add_argument("--keep", help="comma-separated names that must not be translated")
    t.add_argument("--glossary", help="CSV file of source,target terminology pairs")
    t.add_argument("--slots", type=int, help="paragraphs translated at once (default: measured)")
    t.add_argument("--reflow", action="store_true",
                   help="typeset a new PDF instead of keeping the original page layout")
    adv = t.add_argument_group("advanced: use your own engine")
    adv.add_argument("--server-url", help="URL of a running llama-server")
    adv.add_argument("--llama-server", help="path to a llama-server executable")
    adv.add_argument("--model", help="path to a .gguf model")
    adv.add_argument("--cpu", action="store_true", help="with --llama-server: do not use the GPU")

    a = ap.parse_args(argv)
    if a.command in ("setup", "translate"):
        dirs = [paths.engines_dir()]
        if a.command == "translate" and a.llama_server:
            dirs.append(Path(a.llama_server).resolve().parent)
        lifeline.kill_orphans(*dirs)  # engines left behind by an earlier crash
    return {"setup": setup_command, "info": info_command, "translate": translate_command}[a.command](a)


if __name__ == "__main__":
    sys.exit(main())
