"""Frozen-corpus manifest helpers.

A corpus directory holds the saved source texts (``<doc_id>.html|.pdf|.txt|.md``) plus a
``manifest.csv`` that records, for every source, where it came from, when it was saved, its
sha256, whether it is included in the run, and how it relates to the target actor:

* ``explicit``   - the document itself names the target actor (or says its subject overlaps it).
* ``contextual`` - the document is about the actor's campaign but never names it
                   (e.g. CISA's December 2024 hardening guide says "PRC-affiliated actor").
* ``contested``  - the document is about a vendor cluster whose equivalence to the target actor
                   is disputed (Earth Estries, GhostEmperor, FamousSparrow for Salt Typhoon).

The actor check in Stage 2 passes ``explicit`` and ``contextual`` documents at document level,
and requires ``contested`` documents to name an alias inside the chunk (and flags the claim).
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Literal

import config

Attribution = Literal["explicit", "contextual", "contested", "unknown"]
SUPPORTED_SUFFIXES = {".html", ".htm", ".pdf", ".txt", ".md"}


def manifest_path(corpus_dir: Path) -> Path:
    return corpus_dir / config.CORPUS_MANIFEST_NAME


def load_manifest(corpus_dir: Path) -> list[dict[str, str]]:
    """Return manifest rows, or an empty list when the directory has no manifest."""
    path = manifest_path(corpus_dir)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return [{k: (v or "").strip() for k, v in row.items()} for row in csv.DictReader(f)]


def write_manifest(corpus_dir: Path, rows: list[dict[str, str]]) -> None:
    path = manifest_path(corpus_dir)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def included_doc_ids(corpus_dir: Path) -> set[str] | None:
    """doc_ids marked include=yes, or None when there is no manifest (ingest everything)."""
    rows = load_manifest(corpus_dir)
    if not rows:
        return None
    return {r["doc_id"] for r in rows if r.get("include", "").lower() in {"yes", "y", "true", "1"}}


def doc_attribution(corpus_dir: Path) -> dict[str, Attribution]:
    """Map doc_id -> attribution class from the manifest."""
    out: dict[str, Attribution] = {}
    for r in load_manifest(corpus_dir):
        value = r.get("attribution", "").lower()
        out[r["doc_id"]] = value if value in {"explicit", "contextual", "contested"} else "unknown"  # type: ignore[assignment]
    return out


def doc_meta(corpus_dir: Path) -> dict[str, dict[str, str]]:
    """Map doc_id -> {"publisher", "names_used", "attribution"} from the manifest."""
    return {
        r["doc_id"]: {
            "publisher": r.get("publisher", ""),
            "names_used": r.get("names_used", ""),
            "attribution": r.get("attribution", ""),
        }
        for r in load_manifest(corpus_dir)
    }


def corpus_files(corpus_dir: Path) -> list[Path]:
    """Source files to ingest: supported suffixes, filtered by the manifest when present."""
    if not corpus_dir.exists():
        raise FileNotFoundError(
            f"Corpus directory does not exist: {corpus_dir}. Save the sources there first "
            "(see tools/fetch_corpus.py)."
        )
    keep = included_doc_ids(corpus_dir)
    files = [
        p
        for p in sorted(corpus_dir.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES and p.name != config.CORPUS_MANIFEST_NAME
    ]
    if keep is not None:
        files = [p for p in files if p.stem in keep]
    return files


def missing_sources(corpus_dir: Path) -> list[str]:
    """doc_ids marked include=yes that have no saved file yet."""
    keep = included_doc_ids(corpus_dir) or set()
    present = {
        p.stem for p in corpus_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    } if corpus_dir.exists() else set()
    return sorted(keep - present)
