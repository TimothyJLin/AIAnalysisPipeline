"""Download (or register hand-saved copies of) the corpus sources and freeze them.

Run from the repo root on your own machine:

    python -m tools.fetch_corpus                     # try to download every include=yes source
    python -m tools.fetch_corpus --all               # also the optional (include=no) sources
    python -m tools.fetch_corpus --register-only     # just hash files you saved by hand

For each source it saves ``<doc_id>.<ext>`` next to the manifest and fills in
``local_file``, ``sha256`` and ``retrieved_utc``. If a site blocks the download (cisa.gov often
does), open the URL in a browser, save the page as HTML or PDF (or paste the article text into
``<doc_id>.txt``), put it in the corpus folder, and rerun with ``--register-only``.

Once the corpus is frozen, do not re-download: the sha256 column is what makes the run
reproducible and lets reviewers check that claims were graded against the same text.
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import httpx

import config
from corpus import SUPPORTED_SUFFIXES, load_manifest, write_manifest

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def find_saved_file(corpus_dir: Path, doc_id: str) -> Path | None:
    for suffix in (".pdf", ".html", ".htm", ".txt", ".md"):
        candidate = corpus_dir / f"{doc_id}{suffix}"
        if candidate.exists() and candidate.stat().st_size > 0:
            return candidate
    return None


def _extension_for(response: httpx.Response, url: str) -> str:
    ctype = response.headers.get("content-type", "").lower()
    if "pdf" in ctype or url.lower().endswith(".pdf"):
        return ".pdf"
    return ".html"


def download(url: str, dest_stem: Path, timeout: float = 45.0) -> tuple[Path, str]:
    """Download url to dest_stem + extension. Returns (path, final_url)."""
    with httpx.Client(follow_redirects=True, timeout=timeout, headers={"User-Agent": _USER_AGENT}) as client:
        resp = client.get(url)
        resp.raise_for_status()
        if len(resp.content) < 2000:
            raise ValueError(f"response too small ({len(resp.content)} bytes); probably a block page")
        path = dest_stem.with_suffix(_extension_for(resp, str(resp.url)))
        path.write_bytes(resp.content)
        return path, str(resp.url)


def register(row: dict[str, str], path: Path) -> None:
    row["local_file"] = path.name
    row["sha256"] = sha256_of(path)
    if not row.get("retrieved_utc"):
        row["retrieved_utc"] = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%MZ"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus-dir", type=Path, default=config.RAW_TEST_DIR)
    parser.add_argument("--all", action="store_true", help="Include optional (include=no) sources.")
    parser.add_argument("--register-only", action="store_true", help="Do not download; hash saved files.")
    parser.add_argument("--refetch", action="store_true", help="Re-download even if a file is saved.")
    args = parser.parse_args()

    rows = load_manifest(args.corpus_dir)
    if not rows:
        raise SystemExit(f"No manifest.csv in {args.corpus_dir}")

    ok, todo = 0, []
    for row in rows:
        wanted = args.all or row.get("include", "").lower() in {"yes", "y", "true", "1"}
        if not wanted:
            continue
        doc_id = row["doc_id"]
        saved = find_saved_file(args.corpus_dir, doc_id)

        if saved and not args.refetch:
            register(row, saved)
            ok += 1
            print(f"[saved]  {row['source_id']} {saved.name}")
            continue
        if args.register_only:
            todo.append(row)
            continue

        last_error = ""
        for url in (row.get("url", ""), row.get("url_alt", "")):
            if not url:
                continue
            try:
                path, final_url = download(url, args.corpus_dir / doc_id)
                row["retrieved_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
                register(row, path)
                if final_url.rstrip("/") != url.rstrip("/"):
                    row["notes"] = (row.get("notes", "") + f" Fetched via redirect: {final_url}").strip()
                ok += 1
                print(f"[fetched] {row['source_id']} {path.name} <- {final_url}")
                break
            except Exception as exc:  # noqa: BLE001 - report every failure and move on
                last_error = f"{type(exc).__name__}: {exc}"
        else:
            todo.append(row)
            print(f"[FAILED] {row['source_id']} {doc_id}: {last_error}")

    write_manifest(args.corpus_dir, rows)
    print(f"\n{ok} source(s) saved and hashed. Manifest updated: {args.corpus_dir / config.CORPUS_MANIFEST_NAME}")
    if todo:
        print("\nSave these by hand (browser 'Save as' HTML/PDF, or paste text into .txt), then rerun with --register-only:")
        for row in todo:
            exts = "/".join(sorted(SUPPORTED_SUFFIXES))
            print(f"  {row['source_id']}  {args.corpus_dir / row['doc_id']}.{{{exts.replace('.', '')}}}  <- {row.get('url', '')}")


if __name__ == "__main__":
    main()
