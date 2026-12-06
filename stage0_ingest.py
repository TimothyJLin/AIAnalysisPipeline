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


_URL_MARKUP_RE = re.compile(r"\s*<\s*(?:https?://|/)[^<>]*>")
_PAGE_JUNK_RE = re.compile(
    r"^(?:page\s*\d+(?:\s*of\s*\d+)?|\d{1,3}|tlp:\s*\w+|https?://\S+|\d{1,2}/\d{1,2}/\d{2,4},?\s.*)$",
    re.IGNORECASE,
)
_BULLET_RE = re.compile(r"^[\u25aa\u2022\u25cf\u25e6\u2023\u2043\-\*]\s+")


def _join_pdf_lines(lines: list[str]) -> list[str]:
    """Join a PDF block's lines into paragraphs; bullets start a new paragraph.

    A line ending in a hyphen is joined without a space (keeping the hyphen), so compound
    words split across lines stay intact and quotes that cross a line break still match.
    """
    paras: list[str] = []
    cur = ""
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if _BULLET_RE.match(line) and cur:
            paras.append(cur)
            cur = line
        elif not cur:
            cur = line
        elif cur.endswith("-") and not cur.endswith(" -"):
            cur += line
        else:
            cur += " " + line
    if cur:
        paras.append(cur)
    return paras


def parse_pdf_sections(pdf_path: Path) -> tuple[str, str, list[tuple[str, str]]]:
    """Parse a PDF into sections using PyMuPDF text blocks.

    * Paragraphs are rebuilt from blocks (not one line each), so sentences are not cut.
    * A block counts as a heading only if it is short and set in a larger or bold font
      (no capital-letter regex: that matched table cells, bullets and wrapped lines).
    * Lines repeated on many pages (headers, footers, TLP marks, page numbers) and inline
      link markup like <https://...> from printed web pages are removed.
    """
    doc = pymupdf.open(pdf_path)
    try:
        char_size_counts: Counter[float] = Counter()
        page_blocks: list[list[tuple[float, bool, list[str]]]] = []
        line_page_counts: Counter[str] = Counter()

        for page in doc:
            blocks_here: list[tuple[float, bool, list[str]]] = []
            seen_on_page: set[str] = set()
            for block in page.get_text("dict").get("blocks", []):
                if block.get("type", 0) != 0:
                    continue
                lines: list[str] = []
                max_size = 0.0
                bold_chars = 0
                all_chars = 0
                for line in block.get("lines", []):
                    parts = [span.get("text", "") for span in line.get("spans", [])]
                    text = _clean_whitespace("".join(parts))
                    if not text:
                        continue
                    lines.append(text)
                    key = text.lower()
                    if len(key) <= 120 and key not in seen_on_page:
                        seen_on_page.add(key)
                        line_page_counts[key] += 1
                    for span in line.get("spans", []):
                        t = span.get("text", "").strip()
                        if not t:
                            continue
                        sz = round(float(span.get("size", 10.0)), 1)
                        char_size_counts[sz] += len(t)
                        max_size = max(max_size, sz)
                        all_chars += len(t)
                        if (int(span.get("flags", 0)) & 16) or "bold" in str(span.get("font", "")).lower():
                            bold_chars += len(t)
                if lines:
                    blocks_here.append((max_size, all_chars > 0 and bold_chars / all_chars > 0.8, lines))
            page_blocks.append(blocks_here)

        n_pages = max(1, len(page_blocks))
        repeated = {k for k, c in line_page_counts.items() if n_pages >= 4 and c >= max(3, int(0.3 * n_pages))}
        body_size = char_size_counts.most_common(1)[0][0] if char_size_counts else 10.0

        doc_title = pdf_path.stem
        sections: list[tuple[str, list[str]]] = []
        current_title = "Overview"
        current_paras: list[str] = []
        preamble_parts: list[str] = []
        title_set = False

        for blocks_here in page_blocks:
            for max_size, is_bold, lines in blocks_here:
                kept = [ln for ln in lines if ln.lower() not in repeated and not _PAGE_JUNK_RE.match(ln.strip())]
                if not kept:
                    continue
                block_text = _clean_whitespace(" ".join(kept))
                is_heading = (
                    len(kept) <= 2
                    and len(block_text) <= 120
                    and not block_text.endswith((".", ",", ";"))
                    and not _BULLET_RE.match(block_text)
                    and not re.search(r"[\u25aa\u2022\u25cf]", block_text)
                    and not re.search(r"[.!?]\s", block_text)
                    and not block_text[:1].islower()
                    and (max_size >= body_size * 1.15 or (is_bold and len(block_text) <= 80))
                )
                if is_heading:
                    if not title_set and max_size >= body_size * 1.3:
                        doc_title = block_text
                        title_set = True
                        preamble_parts.append(block_text)
                        continue
                    if current_paras:
                        sections.append((current_title, current_paras))
                        current_paras = []
                    current_title = block_text
                    continue
                for para in _join_pdf_lines(kept):
                    para = _clean_whitespace(_URL_MARKUP_RE.sub("", para))
                    if not para:
                        continue
                    if len(preamble_parts) < 3:
                        preamble_parts.append(para)
                    current_paras.append(para)

        if current_paras:
            sections.append((current_title, current_paras))

        doc_preamble = " ".join(preamble_parts) if preamble_parts else doc_title
        chunked: list[tuple[str, str]] = []
        for sec_title, paras in sections:
            chunked.extend(_split_long_section(sec_title, _reflow_pdf_paragraphs(paras)))
        return doc_title, doc_preamble, chunked
    finally:
        doc.close()


def _reflow_pdf_paragraphs(paras: list[str]) -> list[str]:
    """Rejoin lines a PDF wrapped mid-sentence, and strip link markup that spans lines.

    Printed web pages put each visual line in its own block. A line that does not end a
    sentence and is followed by a line starting in lower case (or after a trailing hyphen)
    is the same paragraph. Hyphens are kept ("high-" + "risk" -> "high-risk").
    """
    text = "\n".join(paras)
    text = _URL_MARKUP_RE.sub("", text)
    text = re.sub(r"-\n(?=[A-Za-z0-9])", "-", text)
    out: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if out and not _BULLET_RE.match(line) and (
            line[:1].islower() or line[:1] in "([" or not re.search(r"[.:;!?)\]\"']$", out[-1])
        ):
            out[-1] = f"{out[-1]} {line}"
        else:
            out.append(line)
    return [_clean_whitespace(x) for x in out]


def merge_small_chunks(
    chunks: list[tuple[str, str]],
    min_chars: int = config.MIN_CHUNK_CHARS,
    max_chars: int = config.MAX_CHUNK_CHARS,
) -> list[tuple[str, str]]:
    """Merge consecutive small chunks of one document so each carries enough context.

    A chunk shorter than min_chars absorbs the following chunk(s) while the result stays
    within max_chars. Text is only concatenated, never rewritten, so quotes still match.
    """
    merged: list[tuple[str, str]] = []
    for title, text in chunks:
        if merged:
            prev_title, prev_text = merged[-1]
            if len(prev_text) < min_chars and len(prev_text) + len(text) + 1 <= max_chars:
                new_title = prev_title if title == prev_title else f"{prev_title} / {title}"
                merged[-1] = (new_title[:160], f"{prev_text}\n{text}")
                continue
        merged.append((title, text))
    # a short trailing chunk joins its predecessor if it fits
    if len(merged) >= 2 and len(merged[-1][1]) < min_chars:
        (t1, x1), (t2, x2) = merged[-2], merged[-1]
        if len(x1) + len(x2) + 1 <= max_chars:
            merged[-2:] = [((t1 if t1 == t2 else f"{t1} / {t2}")[:160], f"{x1}\n{x2}")]
    return merged


def parse_any(path: Path) -> tuple[str, str, list[tuple[str, str]]]:
    """Parse any supported format, then merge undersized chunks."""
    title, preamble, sections = _parse_any_raw(path)
    return title, preamble, merge_small_chunks(sections)


def _parse_any_raw(path: Path) -> tuple[str, str, list[tuple[str, str]]]:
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
