"""Stage 0: Section-aware HTML/PDF advisory parser and 2-sentence situating header generator."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pymupdf
from bs4 import BeautifulSoup

import config
from corpus import corpus_files, missing_sources
from llm_client import LLMBackend
from schemas import ContextualChunk


def _clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def strip_html_to_plain_text(text: str) -> str:
    """Strip any HTML tags, scripts, or CSS blocks down to clean plain text."""
    if "<" in text and ">" in text:
        soup = BeautifulSoup(text, "html.parser")
        for noisy in soup(["script", "style", "nav", "footer", "noscript"]):
            noisy.decompose()
        lines = [ln.strip() for ln in soup.get_text("\n").splitlines() if ln.strip()]
        return "\n".join(lines)
    return text.strip()


def parse_text_sections(txt_path: Path) -> tuple[str, str, list[tuple[str, str]]]:
    """Parse a plain-text or markdown advisory into (doc_title, doc_preamble, sections)."""
    raw_content = txt_path.read_text(encoding="utf-8")
    cleaned_content = strip_html_to_plain_text(raw_content)

    doc_title = txt_path.stem
    preamble_parts: list[str] = []
    sections: list[tuple[str, list[str]]] = []
    current_title = "Overview"
    current_paras: list[str] = []
    seen_section = False

    for line in cleaned_content.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("# ") and doc_title == txt_path.stem:
            doc_title = stripped[2:].strip()
            continue
        if stripped.startswith("## "):
            seen_section = True
            if current_paras:
                sections.append((current_title, current_paras))
                current_paras = []
            current_title = stripped[3:].strip()
            continue

        if not seen_section:
            preamble_parts.append(stripped)
        else:
            current_paras.append(stripped)

    if current_paras:
        sections.append((current_title, current_paras))

    if not sections and preamble_parts:
        sections.append(("Overview", preamble_parts))

    doc_preamble = " ".join(preamble_parts) if preamble_parts else doc_title
    chunked: list[tuple[str, str]] = []
    for sec_title, paras in sections:
        chunked.extend(_split_long_section(sec_title, paras))
    return doc_title, doc_preamble, chunked


def _split_long_section(
    section_title: str,
    paragraphs: list[str],
    max_chars: int = config.MAX_CHUNK_CHARS,
) -> list[tuple[str, str]]:
    """Split a long section cleanly on paragraph boundaries without dropping text."""
    chunks: list[tuple[str, str]] = []
    current_parts: list[str] = []
    current_len = 0

    for para in paragraphs:
        para_clean = _clean_whitespace(para)
        if not para_clean:
            continue
        if current_parts and current_len + len(para_clean) + 1 > max_chars:
            chunks.append((section_title, "\n".join(current_parts)))
            current_parts = [para_clean]
            current_len = len(para_clean)
        else:
            current_parts.append(para_clean)
            current_len += len(para_clean) + 1

    if current_parts:
        chunks.append((section_title, "\n".join(current_parts)))
    return chunks


# Headings that start page boilerplate (links to other reports, author bios, vendor blurbs).
_STOP_HEADINGS = re.compile(
    r"^(related (articles|posts|content|reading|research)|recent (posts|articles)|more from|"
    r"from the same authors|in the same category|you (may|might) also like|latest (posts|news|research)|"
    r"read more|authors?|about eset|about trend micro|share this|subscribe)\b",
    re.IGNORECASE,
)


# Short paragraphs/list items that mark the start of trailing link lists (narrower than headings,
# since "Authors"/"Read more" also appear inside bylines near the top of an article).
_STOP_PARAGRAPHS = re.compile(
    r"^(from the same authors|in the same category|related (articles|posts|content)|great webinars)$",
    re.IGNORECASE,
)


def _content_root(soup: BeautifulSoup):
    """Pick the element holding the article itself, not the whole page.

    Vendor blogs append "related posts" about OTHER actors after the article (Talos, ESET).
    Because the actor check can pass at document level, that text must not be ingested.
    Use the largest <article> when it holds most of the page's text; otherwise <main>/<body>.
    """
    page = soup.find("main") or soup.body or soup
    page_words = len(page.get_text(" ", strip=True).split()) or 1
    articles = soup.find_all("article")
    if articles:
        best = max(articles, key=lambda a: len(a.get_text(" ", strip=True).split()))
        best_words = len(best.get_text(" ", strip=True).split())
        if best_words >= 300 and best_words >= 0.6 * page_words:
            return best
    return page


def parse_html_sections(html_path: Path) -> tuple[str, str, list[tuple[str, str]]]:
    """Parse an HTML advisory into (doc_title, doc_preamble, [(section_title, section_text)])."""
    html_content = html_path.read_text(encoding="utf-8")
    soup = BeautifulSoup(html_content, "html.parser")

    for noisy in soup(["script", "style", "nav", "footer", "noscript", "aside", "form"]):
        noisy.decompose()

    title_tag = soup.find("h1") or soup.find("title")
    doc_title = _clean_whitespace(title_tag.get_text(" ", strip=True)) if title_tag else html_path.stem

    header_tag = soup.find("header")
    doc_preamble = (
        _clean_whitespace(header_tag.get_text(" ", strip=True))
        if header_tag
        else doc_title
    )

    sections: list[tuple[str, list[str]]] = []
    current_title = "Overview"
    current_paras: list[str] = []

    root = _content_root(soup)
    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "tr"]):
        if el.name in {"h1", "h2", "h3", "h4"}:
            heading_text = _clean_whitespace(el.get_text(" ", strip=True))
            if not heading_text:
                continue
            if _STOP_HEADINGS.match(heading_text):
                break
            if current_paras:
                sections.append((current_title, current_paras))
                current_paras = []
            current_title = heading_text
        else:
            # Skip nested elements already captured inside a parent <p> or <li>
            if el.name == "tr" and el.find_parent("table") is None:
                continue
            text = _clean_whitespace(el.get_text(" ", strip=True))
            first_line = text.split("\n", 1)[0]
            if len(first_line) <= 60 and _STOP_PARAGRAPHS.match(first_line.strip()):
                break
            if text and text != doc_title:
                current_paras.append(text)

    if current_paras:
        sections.append((current_title, current_paras))

    if not sections:
        fallback_text = _clean_whitespace(root.get_text(" ", strip=True))
        if fallback_text:
            sections.append(("Overview", [fallback_text]))

    chunked: list[tuple[str, str]] = []
    for sec_title, paras in sections:
        chunked.extend(_split_long_section(sec_title, paras))

    return doc_title, doc_preamble, chunked


def parse_pdf_sections(pdf_path: Path) -> tuple[str, str, list[tuple[str, str]]]:
    """Parse a PDF advisory using PyMuPDF character-weighted font-size heuristics."""
    doc = pymupdf.open(pdf_path)
    try:
        char_size_counts: Counter[float] = Counter()
        lines_extracted: list[tuple[float, str]] = []

        for page in doc:
            page_dict = page.get_text("dict")
            for block in page_dict.get("blocks", []):
                if block.get("type", 0) != 0:
                    continue
                for line in block.get("lines", []):
                    line_parts: list[str] = []
                    line_sizes: list[float] = []
                    for span in line.get("spans", []):
                        txt = span.get("text", "").strip()
                        if txt:
                            line_parts.append(txt)
                            sz = round(float(span.get("size", 10.0)), 1)
                            line_sizes.append(sz)
                            char_size_counts[sz] += len(txt)
                    joined = _clean_whitespace(" ".join(line_parts))
                    if joined and line_sizes:
                        lines_extracted.append((max(line_sizes), joined))

        body_size = char_size_counts.most_common(1)[0][0] if char_size_counts else 10.0
        heading_threshold = body_size * 1.15

        doc_title = pdf_path.stem
        sections: list[tuple[str, list[str]]] = []
        current_title = "Overview"
        current_paras: list[str] = []
        preamble_parts: list[str] = []

        for idx, (max_sz, text) in enumerate(lines_extracted):
            is_heading = (
                max_sz >= heading_threshold and len(text) <= 140
            ) or bool(
                re.match(r"^(?:\d+(?:\.\d+)*\.?\s+)?[A-Z][A-Za-z0-9\s,&/-]{3,80}$", text)
                and len(text.split()) <= 10
                and not text.endswith(".")
            )

            if idx == 0 and is_heading:
                doc_title = text
                preamble_parts.append(text)
                continue

            if is_heading:
                if current_paras:
                    sections.append((current_title, current_paras))
                    current_paras = []
                current_title = text
            else:
                if len(preamble_parts) < 2:
                    preamble_parts.append(text)
                current_paras.append(text)

        if current_paras:
            sections.append((current_title, current_paras))

        doc_preamble = " ".join(preamble_parts) if preamble_parts else doc_title
        chunked: list[tuple[str, str]] = []
        for sec_title, paras in sections:
            chunked.extend(_split_long_section(sec_title, paras))

        return doc_title, doc_preamble, chunked
    finally:
        doc.close()


def parse_any(path: Path) -> tuple[str, str, list[tuple[str, str]]]:
    """Dispatch to the right parser by file suffix."""
    suffix = path.suffix.lower()
    if suffix in {".html", ".htm"}:
        return parse_html_sections(path)
    if suffix == ".pdf":
        return parse_pdf_sections(path)
    if suffix in {".txt", ".md"}:
        return parse_text_sections(path)
    raise ValueError(f"Unsupported advisory format: {path.suffix}")


def _enforce_two_sentences(header: str, fallback: str) -> str:
    """Normalize LLM situating header to strictly 2 sentences."""
    cleaned = _clean_whitespace(header)
    if not cleaned:
        return fallback
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    if len(sentences) >= 2:
        return f"{sentences[0]} {sentences[1]}"
    if len(sentences) == 1:
        fb_sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", fallback) if s.strip()]
        second = fb_sentences[1] if len(fb_sentences) > 1 else "Confidence caveats follow the advisory wording."
        return f"{sentences[0]} {second}"
    return fallback


def generate_situating_header(
    doc_title: str,
    doc_preamble: str,
    section_title: str,
    raw_text: str,
    llm: LLMBackend,
) -> str:
    """Generate a 2-sentence LLM situating header resolving coreferences and caveats."""
    raw_header = llm.generate_situating_header(
        model=config.GENERATOR_MODEL,
        doc_title=doc_title,
        doc_preamble=doc_preamble,
        section_title=section_title,
        raw_text=raw_text,
    )
    fallback = (
        f"This '{section_title}' section is extracted from '{doc_title}'. "
        "Coreferences and analytic confidence qualifiers should be interpreted in the context of the full advisory."
    )
    return _enforce_two_sentences(raw_header, fallback)


def read_raw_advisories_text(input_dir: Path) -> dict[str, str]:
    """Read plain-text representations of all advisories in a directory (for Naive Baseline)."""
    advisories: dict[str, str] = {}
    if not input_dir.exists():
        return advisories

    for path in corpus_files(input_dir):
        title, preamble, sections = parse_any(path)
        body = "\n\n".join(f"## {sec}\n{txt}" for sec, txt in sections)
        advisories[path.stem] = f"# {title}\n{preamble}\n\n{body}"
    return advisories


def ingest_file(file_path: Path, llm: LLMBackend) -> list[ContextualChunk]:
    """Ingest a single TXT, MD, HTML, or PDF advisory into ContextualChunk objects."""
    doc_title, doc_preamble, sections = parse_any(file_path)

    doc_id = file_path.stem
    chunks: list[ContextualChunk] = []
    for idx, (section_title, raw_text) in enumerate(sections, start=1):
        chunk_id = f"{doc_id}__chunk_{idx:02d}"
        header = generate_situating_header(
            doc_title=doc_title,
            doc_preamble=doc_preamble,
            section_title=section_title,
            raw_text=raw_text,
            llm=llm,
        )
        chunks.append(
            ContextualChunk(
                doc_id=doc_id,
                chunk_id=chunk_id,
                section_title=section_title,
                situating_header=header,
                raw_text=raw_text,
            )
        )
    return chunks


def ingest_directory(input_dir: Path, llm: LLMBackend) -> list[ContextualChunk]:
    """Ingest the corpus in input_dir (filtered by its manifest, if any) into ContextualChunks."""
    files = corpus_files(input_dir)
    missing = missing_sources(input_dir)
    if missing:
        print(
            f"[WARN] {len(missing)} included source(s) have no saved file in {input_dir}: "
            + ", ".join(missing)
        )
    if not files:
        raise FileNotFoundError(f"No source files to ingest in {input_dir}.")

    all_chunks: list[ContextualChunk] = []
    for i, path in enumerate(files, start=1):
        print(f"  [Stage 0] ({i}/{len(files)}) {path.name} ...", flush=True)
        file_chunks = ingest_file(path, llm)
        all_chunks.extend(file_chunks)
        print(f"            -> {len(file_chunks)} chunks (total {len(all_chunks)})", flush=True)
    return all_chunks
