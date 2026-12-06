"""Stage 4: Deterministic 6-section capability report assembly and Naive Single-Prompt Baseline."""

from __future__ import annotations

import html
from collections import defaultdict
import re

from rapidfuzz import fuzz

import config
from llm_client import LLMBackend
from schemas import (
    AtomicClaim,
    DeterministicCheckDetail,
    ContextualChunk,
    PipelineRunBundle,
    SourceReceipt,
    ValidationResult,
)


def filter_surviving_claims(
    claims: list[AtomicClaim],
    validations: list[ValidationResult],
    min_prob: float = config.SURVIVAL_PROB_THRESHOLD,
) -> list[tuple[AtomicClaim, ValidationResult]]:
    """Return ONLY (AtomicClaim, ValidationResult) pairs that strictly pass all gates."""
    val_by_id = {v.claim_id: v for v in validations}
    surviving: list[tuple[AtomicClaim, ValidationResult]] = []
    for claim in claims:
        val = val_by_id.get(claim.claim_id)
        if val is None:
            continue
        if val.deterministic_pass and val.verdict == "SUPPORTED" and val.calibrated_prob >= min_prob:
            surviving.append((claim, val))
    return surviving


def vendor_label(
    claim: AtomicClaim,
    det: DeterministicCheckDetail | None,
    doc_meta: dict[str, dict[str, str]] | None = None,
) -> str | None:
    """Attribution label for claims resting only on vendor reporting under a contested name.

    e.g. "Reported by Trend Micro under the name Earth Estries" -- these sources do not
    themselves say Salt Typhoon, so the assessment must not state the claim flatly.
    """
    if det is None or not det.vendor_name_only:
        return None
    doc_meta = doc_meta or {}
    publishers, names = [], []
    for r in claim.all_receipts():
        meta = doc_meta.get(r.doc_id, {})
        pub = meta.get("publisher", "").strip()
        if pub and pub not in publishers:
            publishers.append(pub)
        for n in (meta.get("names_used", "") or "").split(";"):
            n = n.strip()
            if n and n.lower() != claim.actor.lower() and n not in names:
                names.append(n)
    if not names:
        names = [n.title() for n in det.reported_names]
    who = " and ".join(publishers) or "industry reporting"
    as_names = " / ".join(names) or "a vendor-specific name"
    return f"Reported by {who} under the name {as_names}"


def build_receipts_table(
    surviving_pairs: list[tuple[AtomicClaim, ValidationResult]],
    labels: dict[str, str] | None = None,
) -> str:
    """Format an auditable Markdown receipts table listing all corroborating SourceReceipts."""
    labels = labels or {}
    lines = [
        "## Verified Source Receipts",
        "",
        "| Claim ID | Category | Hedging | MITRE ID | Prob | Receipts | Verbatim Quotes |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for claim, val in surviving_pairs:
        receipts = claim.all_receipts()
        refs = ", ".join(f"`{r.doc_id}, {r.chunk_id}`" for r in receipts) or f"`{claim.doc_id}, {claim.chunk_id}`"
        quotes_joined = " ; ".join(
            f"[{r.source_attribution}] \"{re.sub(r'\s+', ' ', r.verbatim_quote).strip()}\""
            for r in receipts
        ).replace("|", "\\|")
        if len(quotes_joined) > 160:
            quotes_joined = quotes_joined[:157] + "..."
        mitre = claim.mitre_id or "-"
        cid = f"`{claim.claim_id}`"
        if claim.claim_id in labels:
            cid += f" ⚠ {labels[claim.claim_id]}"
        lines.append(
            f"| {cid} | {claim.category} | `{claim.source_hedging}` | "
            f"`{mitre}` | {val.calibrated_prob:.2f} | {refs} | {quotes_joined} |"
        )
    return "\n".join(lines) + "\n"


REPORT_SECTIONS: tuple[tuple[str, str], ...] = (
    ("strategic_intent", "## 1. Strategic Intent"),
    ("initial_access_exploitation", "## 2. Initial Access & Exploitation"),
    ("operational_tradecraft_ttps", "## 3. Operational Tradecraft & TTPs"),
    ("infrastructure_resources", "## 4. Infrastructure & Resources"),
    ("victimology_targeting", "## 5. Victimology & Targeting"),
    ("evidence_gaps_constraints", "## 6. Evidence Gaps & Constraints"),
)


def synthesize_grounded_profile(
    actor: str,
    surviving_pairs: list[tuple[AtomicClaim, ValidationResult]],
    llm: LLMBackend | None = None,
    det_details: dict[str, DeterministicCheckDetail] | None = None,
    doc_meta: dict[str, dict[str, str]] | None = None,
) -> str:
    """Deterministically assemble a 6-section capability report from verified claims without LLM rewriting."""
    _ = llm  # Preserved in signature for caller compatibility; zero LLM rewriting is performed.
    if not surviving_pairs:
        return (
            f"# Threat Actor Capability Report: {actor}\n\n"
            "No claims survived deterministic and isolated calibration filtering.\n"
        )

    det_details = det_details or {}
    labels: dict[str, str] = {}
    by_cat: dict[str, list[tuple[AtomicClaim, ValidationResult]]] = defaultdict(list)
    for claim, val in surviving_pairs:
        lab = vendor_label(claim, det_details.get(claim.claim_id), doc_meta)
        if lab:
            labels[claim.claim_id] = lab
        by_cat[claim.category].append((claim, val))

    lines: list[str] = [
        f"# Threat Actor Capability Report: {actor}",
        "",
        f"_Deterministic zero-rewrite report assembled from {len(surviving_pairs)} verified claims "
        "(no post-verification LLM rewriting)._",
        "",
    ]
    for cat_slug, heading in REPORT_SECTIONS:
        lines.append(heading)
        lines.append("")
        cat_pairs = sorted(
            by_cat.get(cat_slug, []),
            key=lambda item: (-item[1].calibrated_prob, item[0].claim_id),
        )
        if not cat_pairs:
            lines.append("_No verified claims met the survival threshold in this category._")
        else:
            for claim, val in cat_pairs:
                claim_text = re.sub(r"\s+", " ", claim.claim_text).strip()
                label_prefix = f"{labels[claim.claim_id]}: " if claim.claim_id in labels else ""
                mitre_tag = f" (`{claim.mitre_id}`)" if claim.mitre_id else ""
                receipts = claim.all_receipts()
                receipt_refs = ", ".join(
                    f"[{r.doc_id}, {r.chunk_id}]" for r in receipts
                ) or f"[{claim.doc_id}, {claim.chunk_id}]"
                lines.append(
                    f"- {label_prefix}{claim_text}{mitre_tag} {receipt_refs} "
                    f"*(hedging={claim.source_hedging}, p={val.calibrated_prob:.2f})*"
                )
        lines.append("")

    profile_body = "\n".join(lines).strip()
    receipts_table = build_receipts_table(surviving_pairs, labels)
    return f"{profile_body}\n\n{receipts_table}"


def _norm_doc_stem(doc_id: str) -> str:
    cleaned = re.sub(r"\.(pdf|html?|txt|md)$", "", (doc_id or "").strip().lower())
    return re.sub(r"[- ]+", "_", cleaned).strip("_")


def _doc_id_matches(claim_doc: str, chunk_doc: str) -> bool:
    """True if claim_doc matches chunk_doc exactly or by normalized stem/advisory code."""
    c_norm = _norm_doc_stem(claim_doc)
    k_norm = _norm_doc_stem(chunk_doc)
    if not c_norm or not k_norm:
        return False
    if c_norm == k_norm:
        return True
    if len(c_norm) >= 4 and (k_norm.startswith(c_norm) or c_norm in k_norm):
        return True
    if len(k_norm) >= 4 and c_norm.startswith(k_norm):
        return True
    return False


def _match_best_chunk(claim: AtomicClaim, chunks: list[ContextualChunk]) -> ContextualChunk | None:
    """Match a baseline claim to a chunk, prioritizing the claim's named doc_id first."""
    if not chunks:
        return None
    for ch in chunks:
        if ch.chunk_id == claim.chunk_id:
            return ch

    probe = claim.primary_quote or claim.claim_text
    first = claim.all_receipts()[0] if claim.all_receipts() else None
    claim_doc = ((first.doc_id if first else "") or claim.doc_id or "").strip()

    def _best_in(pool: list[ContextualChunk]) -> tuple[ContextualChunk, float]:
        best_c = pool[0]
        best_s = -1.0
        for ch in pool:
            score = float(fuzz.partial_ratio(probe.lower(), ch.raw_text.lower()))
            if score > best_s:
                best_s = score
                best_c = ch
        return best_c, best_s

    if claim_doc:
        same_doc = [ch for ch in chunks if _doc_id_matches(claim_doc, ch.doc_id)]
        if same_doc:
            best_same, score_same = _best_in(same_doc)
            if score_same >= 65.0:
                return best_same

    best_any, _ = _best_in(chunks)
    return best_any


def _normalize_doc_id(doc_id: str, chunks: list[ContextualChunk]) -> str:
    """Map trivially different spellings of a real doc id (case, whitespace, '.pdf') onto it."""
    raw = (doc_id or "").strip()
    known = {ch.doc_id for ch in chunks}
    if raw in known:
        return raw
    probe = re.sub(r"\.(pdf|html?|txt|md)$", "", raw.lower()).strip()
    for k in known:
        if k.lower() == probe:
            return k
    return raw


def baseline_citation_report(
    claims: list[AtomicClaim],
    chunks: list[ContextualChunk],
    threshold: float = config.QUOTE_FUZZY_THRESHOLD,
) -> tuple[dict[str, dict], dict[str, int]]:
    """Per claim: did the baseline cite the document its quote actually comes from?

    Outcomes: "correct" (quote found in the cited doc), "wrong_doc" (quote found, but in another
    doc), "unknown_doc" (cited id is not a corpus doc), "quote_not_found" (quote in no doc).
    """
    text_by_doc: dict[str, str] = defaultdict(str)
    for ch in chunks:
        text_by_doc[ch.doc_id] += " " + re.sub(r"\s+", " ", ch.raw_text).lower()

    per_claim: dict[str, dict] = {}
    counts: dict[str, int] = defaultdict(int)
    for c in claims:
        quote = re.sub(r"\s+", " ", c.primary_quote or "").strip().lower()
        cited = c.doc_id
        scores = {d: float(fuzz.partial_ratio(quote, t)) if quote else 0.0 for d, t in text_by_doc.items()}
        best_doc = max(scores, key=scores.get) if scores else ""
        best = scores.get(best_doc, 0.0)
        if cited not in text_by_doc:
            outcome = "unknown_doc"
        elif scores.get(cited, 0.0) >= threshold:
            outcome = "correct"
        elif best >= threshold:
            outcome = "wrong_doc"
        else:
            outcome = "quote_not_found"
        counts[outcome] += 1
        per_claim[c.claim_id] = {
            "cited_doc": cited,
            "outcome": outcome,
            "score_in_cited_doc": round(scores.get(cited, 0.0), 1),
            "best_doc": best_doc,
            "best_score": round(best, 1),
        }
    return per_claim, dict(counts)


def run_naive_baseline(
    raw_advisories: dict[str, str],
    chunks: list[ContextualChunk],
    actor: str,
    llm: LLMBackend,
) -> tuple[str, list[AtomicClaim], dict[str, float]]:
    """Run the 5-section single-prompt Naive Baseline and reconcile decomposed claims."""
    baseline_out = llm.generate_naive_baseline(
        model=config.GENERATOR_MODEL,
        actor=actor,
        raw_advisories=raw_advisories,
        chunks=chunks,
    )

    reconciled_claims: list[AtomicClaim] = []
    naive_probs: dict[str, float] = {}
    for idx, claim in enumerate(baseline_out.claims, start=1):
        cid = claim.claim_id or f"naive_c{idx}"
        # Keep the document the baseline actually cited. Only pick the best chunk INSIDE that
        # document (the baseline sees whole documents, not chunks). A citation to the wrong or a
        # non-existent document is left as-is, so the code check and the checker grade it honestly.
        first = claim.all_receipts()[0] if claim.all_receipts() else None
        cited_doc = _normalize_doc_id((first.doc_id if first else "") or claim.doc_id, chunks)
        matched = _match_best_chunk(claim, [ch for ch in chunks if ch.doc_id == cited_doc])
        doc_id = cited_doc
        chunk_id = matched.chunk_id if matched else ""
        quote = claim.primary_quote
        receipts = [
            SourceReceipt(
                doc_id=doc_id,
                chunk_id=chunk_id,
                verbatim_quote=quote,
                source_attribution=r.source_attribution if (r := (claim.all_receipts()[0] if claim.all_receipts() else None)) else "unspecified",
            )
        ]
        reconciled = claim.model_copy(
            update={
                "claim_id": cid,
                "doc_id": doc_id,
                "chunk_id": chunk_id,
                "verbatim_quote": quote,
                "receipts": receipts,
            }
        )
        reconciled_claims.append(reconciled)
        raw_p = baseline_out.naive_confidences.get(cid, 0.90)
        naive_probs[cid] = max(0.0, min(1.0, float(raw_p)))

    return baseline_out.profile_markdown, reconciled_claims, naive_probs


def _find_quote_span_in_text(
    haystack: str,
    quote_clean: str,
    pattern: str,
) -> tuple[int, int] | None:
    """Locate the character span of ``quote_clean`` inside ``haystack``."""
    if not haystack or not quote_clean:
        return None
    if pattern:
        match = re.search(pattern, haystack, flags=re.IGNORECASE)
        if match:
            return match.span()
    idx = haystack.lower().find(quote_clean.lower())
    if idx != -1:
        return idx, idx + len(quote_clean)
    if len(quote_clean) >= 8:
        alignment = fuzz.partial_ratio_alignment(quote_clean.lower(), haystack.lower())
        if alignment is not None and alignment.score >= 75.0:
            s, e = alignment.dest_start, alignment.dest_end
            if 0 <= s < e <= len(haystack):
                return s, e
    return None


_DOC_TOKEN_MAP = {
    "cisa": "CISA",
    "fbi": "FBI",
    "nsa": "NSA",
    "ofac": "OFAC",
    "eset": "ESET",
    "recordedfuture": "Recorded Future",
    "redmike": "RedMike",
    "ghostemperor": "GhostEmperor",
    "famoussparrow": "FamousSparrow",
    "trend": "Trend Micro",
    "nov2024": "Nov 2024",
}


def pretty_doc_ref(doc_id: str, chunk_id: str | None = None, sep: str = " ") -> str:
    """Format raw doc/chunk IDs into concise human-readable citations (e.g. 'AA25-239A §14')."""
    raw_doc = (doc_id or "").strip()
    if not raw_doc and chunk_id:
        raw_doc = chunk_id.split("__chunk_", 1)[0].strip()

    advisory_match = re.search(r"(?:^|[_-])(aa\d{2})[_-]?(\d{3}[a-z]?)(?:$|[_-])", raw_doc.lower())
    if advisory_match:
        doc_label = f"{advisory_match.group(1).upper()}-{advisory_match.group(2).upper()}"
    else:
        stem = re.sub(r"^s\d+_", "", raw_doc)
        parts = [tok for tok in re.split(r"[_-]+", stem) if tok]
        formatted_parts: list[str] = []
        for tok in parts:
            low = tok.lower()
            if low in _DOC_TOKEN_MAP:
                formatted_parts.append(_DOC_TOKEN_MAP[low])
            elif re.match(r"^[a-z]{2}\d{3,}$", low):
                formatted_parts.append(tok.upper())
            else:
                formatted_parts.append(tok.capitalize())
        doc_label = " ".join(formatted_parts) or "Source"

    chunk_match = re.search(r"__(?:chunk_|c)(\d+)", (chunk_id or "").strip())
    if chunk_match:
        return f"{doc_label}{sep}§{int(chunk_match.group(1))}"
    return doc_label


def _window_around_span(
    full_text: str,
    span: tuple[int, int],
    max_window_chars: int,
) -> str:
    """Extract a readable sentence/word-bounded paragraph window containing ``span``."""
    if len(full_text) <= max_window_chars:
        return full_text

    s, e = span
    sent_spans = [m.span() for m in re.finditer(r"[^.!?]+[.!?]*\s*", full_text) if m.group(0).strip()]
    cover = [i for i, (ss, se) in enumerate(sent_spans) if se > s and ss < e]

    if cover:
        lo, hi = cover[0], cover[-1]
        win_s, win_e = sent_spans[lo][0], sent_spans[hi][1]
        if (win_e - win_s) <= max_window_chars + 250:
            while lo > 0 or hi + 1 < len(sent_spans):
                expanded = False
                if lo > 0:
                    cand_s = sent_spans[lo - 1][0]
                    if len(full_text[cand_s:win_e].strip()) <= max_window_chars:
                        lo -= 1
                        win_s = cand_s
                        expanded = True
                if hi + 1 < len(sent_spans):
                    cand_e = sent_spans[hi + 1][1]
                    if len(full_text[win_s:cand_e].strip()) <= max_window_chars:
                        hi += 1
                        win_e = cand_e
                        expanded = True
                if not expanded:
                    break
            snippet = full_text[win_s:win_e].strip()
            prefix = "… " if win_s > 0 else ""
            suffix = " …" if win_e < len(full_text) else ""
            return f"{prefix}{snippet}{suffix}"

    # Fallback when a table-heavy block forms a single mega-sentence: scale pad with max_window_chars.
    pad = min(180, max(60, max_window_chars // 3))
    raw_start = max(0, s - pad)
    if raw_start > 0:
        space_after = full_text.find(" ", raw_start, s)
        win_s = space_after + 1 if space_after != -1 else raw_start
    else:
        win_s = 0

    raw_end = min(len(full_text), e + pad)
    if raw_end < len(full_text):
        space_before = full_text.rfind(" ", e, raw_end)
        win_e = space_before if space_before != -1 else raw_end
    else:
        win_e = len(full_text)

    snippet = full_text[win_s:win_e].strip()
    prefix = "… " if win_s > 0 else ""
    suffix = " …" if win_e < len(full_text) else ""
    return f"{prefix}{snippet}{suffix}"


def format_paragraph_with_bold_quote(
    raw_text: str,
    verbatim_quote: str,
    max_window_chars: int = 750,
) -> tuple[str, bool]:
    """Return HTML quoting the containing source paragraph with the verbatim quote bolded."""
    quote_clean = re.sub(r"\s+", " ", (verbatim_quote or "")).strip()
    if not raw_text or not raw_text.strip():
        if quote_clean:
            return f"<strong>{html.escape(quote_clean)}</strong>", False
        return "<em>Source paragraph unavailable.</em>", False

    lines = [re.sub(r"\s+", " ", ln).strip() for ln in raw_text.splitlines() if ln.strip()]
    tokens = [re.escape(tok) for tok in quote_clean.split(" ") if tok] if len(quote_clean) >= 8 else []
    pattern = r"\s+".join(tokens)

    candidate_para = ""
    for i, line in enumerate(lines):
        matched_line = bool(pattern and re.search(pattern, line, flags=re.IGNORECASE))
        if not matched_line and len(quote_clean) >= 8 and len(line) >= int(len(quote_clean) * 0.85):
            matched_line = fuzz.partial_ratio(quote_clean.lower(), line.lower()) >= 88.0
        if not matched_line and len(quote_clean) < 8 and quote_clean:
            matched_line = quote_clean.lower() in line.lower()
        if matched_line:
            if len(line) >= len(quote_clean) + 30:
                candidate_para = line
            else:
                parts: list[str] = []
                if i > 0 and len(lines[i - 1]) <= 350:
                    parts.append(lines[i - 1])
                parts.append(line)
                if i + 1 < len(lines) and len(lines[i + 1]) <= 350:
                    parts.append(lines[i + 1])
                candidate_para = " ".join(parts)
            span_in_cand = _find_quote_span_in_text(candidate_para, quote_clean, pattern)
            if span_in_cand is not None and len(candidate_para) > max_window_chars:
                candidate_para = _window_around_span(candidate_para, span_in_cand, max_window_chars)
            break

    if not candidate_para:
        full_text = re.sub(r"\s+", " ", raw_text).strip()
        full_span = _find_quote_span_in_text(full_text, quote_clean, pattern)
        if full_span is None:
            unmatched_limit = min(450, max_window_chars)
            if len(full_text) > unmatched_limit:
                cut = full_text[:unmatched_limit].rsplit(" ", 1)[0].strip() or full_text[:unmatched_limit]
                snippet = f"{cut}…"
            else:
                snippet = full_text
            unmatched_html = (
                f"<div style='color:#8e1b1b; font-size:0.86rem; margin-bottom:4px;'>"
                f"<em>Claimed quote not found verbatim in paragraph:</em> "
                f"<strong>&ldquo;{html.escape(quote_clean)}&rdquo;</strong></div>"
                f"<div>{html.escape(snippet)}</div>"
            )
            return unmatched_html, False
        candidate_para = _window_around_span(full_text, full_span, max_window_chars)

    bold_span = _find_quote_span_in_text(candidate_para, quote_clean, pattern)
    if bold_span is not None:
        ms, me = bold_span
        rendered = (
            f"{html.escape(candidate_para[:ms])}"
            f"<strong style='background:#fef3c7; color:#102a43; border:1px solid #fde68a; padding:1px 4px; "
            f"border-radius:3px; font-weight:700;'>{html.escape(candidate_para[ms:me])}</strong>"
            f"{html.escape(candidate_para[me:])}"
        )
        return rendered, True

    fallback_html = (
        f"<div><strong>&ldquo;{html.escape(quote_clean)}&rdquo;</strong></div>"
        f"<div>{html.escape(candidate_para)}</div>"
    )
    return fallback_html, False


def build_comparison_table_html(
    bundle: PipelineRunBundle,
    only_surviving: bool,
    category_filter: str | None = None,
    max_rows: int | None = None,
) -> tuple[str, int]:
    """Render a wrapped, zero-indent HTML comparison table quoting source paragraphs."""
    val_map = {v.claim_id: v for v in bundle.validations}
    chunks_by_id = {ch.chunk_id: ch for ch in bundle.chunks}

    filtered_claims: list[AtomicClaim] = []
    for claim in bundle.claims:
        val = val_map.get(claim.claim_id)
        if only_surviving:
            if (
                val is None
                or not val.deterministic_pass
                or val.verdict != "SUPPORTED"
                or val.calibrated_prob < config.SURVIVAL_PROB_THRESHOLD
            ):
                continue
        if category_filter and category_filter not in ("all", "All Categories"):
            if claim.category != category_filter:
                continue
        filtered_claims.append(claim)

    filtered_claims.sort(
        key=lambda c: (
            -len({r.doc_id for r in c.all_receipts() if r.doc_id}),
            -len(c.all_receipts()),
            -(val_map[c.claim_id].calibrated_prob if c.claim_id in val_map else 0.0),
        )
    )
    if max_rows is not None and max_rows > 0:
        filtered_claims = filtered_claims[:max_rows]

    rows_html: list[str] = []
    for claim in filtered_claims:
        val = val_map.get(claim.claim_id)
        receipts = claim.all_receipts()
        if not receipts:
            receipts = [
                SourceReceipt(
                    doc_id=claim.doc_id,
                    chunk_id=claim.chunk_id,
                    verbatim_quote=claim.verbatim_quote,
                )
            ]

        para_blocks: list[str] = []
        seen_blocks: set[str] = set()
        for receipt in receipts:
            chunk = chunks_by_id.get(receipt.chunk_id) or chunks_by_id.get(claim.chunk_id)
            raw_text = chunk.raw_text if chunk is not None else ""
            para_html, _ = format_paragraph_with_bold_quote(
                raw_text, receipt.verbatim_quote, max_window_chars=260
            )
            src_tag = pretty_doc_ref(
                receipt.doc_id or claim.doc_id,
                receipt.chunk_id or claim.chunk_id,
                sep=" · ",
            )
            block_html = (
                f"<div style='font-size:0.78rem; color:#486581; margin-bottom:3px;'>{html.escape(src_tag)}</div>"
                f"<div>{para_html}</div>"
            )
            if para_html not in seen_blocks:
                seen_blocks.add(para_html)
                para_blocks.append(block_html)

        source_cell_html = "<hr style='border:none; border-top:1px dashed #bfdbfe; margin:10px 0;'/>".join(para_blocks)
        claim_clean = html.escape(re.sub(r"\s+", " ", claim.claim_text).strip())

        pct = int(round((val.calibrated_prob if val is not None else 0.0) * 100))
        if pct >= 70:
            text_color, bar_color = "#0f5132", "#15803d"
        elif pct >= 40:
            text_color, bar_color = "#8a4b08", "#c27803"
        else:
            text_color, bar_color = "#8e1b1b", "#c53030"

        prob_cell_html = (
            f"<div style='font-weight:700; color:{text_color}; margin-bottom:6px;'>{pct}%</div>"
            f"<div style='width:100%; height:8px; background:#dcecff; border-radius:999px; overflow:hidden;'>"
            f"<div style='width:{pct}%; height:100%; background:{bar_color};'></div>"
            f"</div>"
        )
        td_base_style = (
            "vertical-align:top; padding:14px 16px; border-bottom:1px solid #dcecff; "
            "white-space:normal; overflow-wrap:break-word; word-break:break-word;"
        )
        td_claim_style = f"{td_base_style} font-size:0.98rem; line-height:1.55; font-weight:500; color:#102a43;"
        td_source_style = f"{td_base_style} font-size:0.82rem; line-height:1.45; color:#243b53;"
        td_prob_style = f"{td_base_style} font-size:0.95rem; line-height:1.5;"
        rows_html.append(
            f"<tr>"
            f"<td style='{td_claim_style}'>{claim_clean}</td>"
            f"<td style='{td_source_style}'>{source_cell_html}</td>"
            f"<td style='{td_prob_style}'>{prob_cell_html}</td>"
            f"</tr>"
        )

    if not rows_html:
        empty_html = "<p style='color:#486581; font-style:italic; padding:12px;'>No claims available for comparison.</p>"
        return empty_html, 0

    th_style = (
        "position:sticky; top:0; background:#e3f0ff; color:#102a43; font-weight:700; "
        "text-align:left; padding:12px 16px; border-bottom:2px solid #93c5fd; z-index:1; white-space:nowrap;"
    )
    table_parts = [
        "<div style='max-height:640px; overflow-y:auto; overflow-x:hidden; border:1px solid #c7ddf7; border-radius:10px; background:#ffffff; margin-bottom:10px;'>",
        "<table style='width:100%; table-layout:fixed; border-collapse:collapse; font-size:0.95rem; line-height:1.6; color:#243b53; background:#ffffff;'>",
        "<colgroup><col style='width:38%;'/><col style='width:49%;'/><col style='width:13%;'/></colgroup>",
        f"<thead><tr><th style='{th_style}'>Claim</th><th style='{th_style}'>Source Receipt</th><th style='{th_style}'>Confidence</th></tr></thead>",
        "<tbody>",
        *rows_html,
        "</tbody>",
        "</table>",
        "</div>",
    ]
    return "\n".join(table_parts), len(rows_html)
