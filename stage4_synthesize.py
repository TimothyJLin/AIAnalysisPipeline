"""Stage 4: Grounded 5-section capability profile synthesizer and Naive Single-Prompt Baseline."""

from __future__ import annotations

import html
import re

from rapidfuzz import fuzz

import config
from llm_client import LLMBackend
from schemas import (
    AtomicClaim,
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


def build_receipts_table(
    surviving_pairs: list[tuple[AtomicClaim, ValidationResult]],
) -> str:
    """Format an auditable Markdown receipts table listing all corroborating SourceReceipts."""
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
            f"[{r.source_attribution}] \"{re.sub(r'\\s+', ' ', r.verbatim_quote).strip()}\""
            for r in receipts
        ).replace("|", "\\|")
        if len(quotes_joined) > 160:
            quotes_joined = quotes_joined[:157] + "..."
        mitre = claim.mitre_id or "-"
        lines.append(
            f"| `{claim.claim_id}` | {claim.category} | `{claim.source_hedging}` | "
            f"`{mitre}` | {val.calibrated_prob:.2f} | {refs} | {quotes_joined} |"
        )
    return "\n".join(lines) + "\n"


def synthesize_grounded_profile(
    actor: str,
    surviving_pairs: list[tuple[AtomicClaim, ValidationResult]],
    llm: LLMBackend,
) -> str:
    """Synthesize a 5-section executive capability assessment ONLY from surviving claims."""
    if not surviving_pairs:
        return (
            f"# Threat Actor Capability Assessment: {actor}\n\n"
            "No claims survived deterministic and isolated calibration filtering.\n"
        )

    payload = [
        {
            "claim_id": claim.claim_id,
            "category": claim.category,
            "claim_text": claim.claim_text,
            "source_hedging": claim.source_hedging,
            "mitre_id": claim.mitre_id,
            "doc_id": claim.doc_id,
            "chunk_id": claim.chunk_id,
            "calibrated_prob": val.calibrated_prob,
            "verbatim_quote": claim.primary_quote,
            "receipts": [r.model_dump() for r in claim.all_receipts()],
        }
        for claim, val in surviving_pairs
    ]
    profile_body = llm.synthesize_grounded_profile(
        model=config.GENERATOR_MODEL,
        actor=actor,
        claims_payload=payload,
    ).strip()
    receipts_table = build_receipts_table(surviving_pairs)
    return f"{profile_body}\n\n{receipts_table}"


def _match_best_chunk(claim: AtomicClaim, chunks: list[ContextualChunk]) -> ContextualChunk | None:
    """Match a baseline claim to the closest ContextualChunk for uniform Stage 2/3 grading."""
    if not chunks:
        return None
    for ch in chunks:
        if ch.chunk_id == claim.chunk_id:
            return ch
    probe = claim.primary_quote or claim.claim_text
    best_chunk = chunks[0]
    best_score = -1.0
    for ch in chunks:
        score = float(fuzz.partial_ratio(probe.lower(), ch.raw_text.lower()))
        if score > best_score:
            best_score = score
            best_chunk = ch
    return best_chunk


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
        matched = _match_best_chunk(claim, chunks)
        doc_id = matched.doc_id if matched else claim.doc_id
        chunk_id = matched.chunk_id if matched else claim.chunk_id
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

    # Fallback when a table-heavy block forms a single mega-sentence: keep 180 word-aligned chars around [s, e].
    pad = 180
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
            if len(full_text) > 450:
                cut = full_text[:450].rsplit(" ", 1)[0].strip() or full_text[:450]
                snippet = f"{cut}…"
            else:
                snippet = full_text
            unmatched_html = (
                f"<div style='color:#991b1b; font-size:0.86rem; margin-bottom:4px;'>"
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
            f"<strong style='background:#fef08a; color:#0f172a; padding:1px 4px; "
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
) -> tuple[str, int]:
    """Render a wrapped, zero-indent HTML comparison table quoting source paragraphs."""
    val_map = {v.claim_id: v for v in bundle.validations}
    chunks_by_id = {ch.chunk_id: ch for ch in bundle.chunks}
    rows_html: list[str] = []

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
            para_html, _ = format_paragraph_with_bold_quote(raw_text, receipt.verbatim_quote)
            if para_html not in seen_blocks:
                seen_blocks.add(para_html)
                para_blocks.append(para_html)

        source_cell_html = "<hr style='border:none; border-top:1px dashed #cbd5e1; margin:10px 0;'/>".join(para_blocks)
        claim_clean = html.escape(re.sub(r"\s+", " ", claim.claim_text).strip())

        pct = int(round((val.calibrated_prob if val is not None else 0.0) * 100))
        if pct >= 70:
            text_color, bar_color = "#166534", "#16a34a"
        elif pct >= 40:
            text_color, bar_color = "#92400e", "#d97706"
        else:
            text_color, bar_color = "#991b1b", "#dc2626"

        prob_cell_html = (
            f"<div style='font-weight:700; color:{text_color}; margin-bottom:6px;'>{pct}%</div>"
            f"<div style='width:100%; height:8px; background:#e2e8f0; border-radius:999px; overflow:hidden;'>"
            f"<div style='width:{pct}%; height:100%; background:{bar_color};'></div>"
            f"</div>"
        )
        td_base_style = (
            "vertical-align:top; padding:14px 16px; border-bottom:1px solid #e2e8f0; "
            "white-space:normal; overflow-wrap:break-word; word-break:break-word;"
        )
        td_claim_style = f"{td_base_style} font-size:0.98rem; line-height:1.55; font-weight:500; color:#0f172a;"
        td_source_style = f"{td_base_style} font-size:0.82rem; line-height:1.45; color:#334155;"
        td_prob_style = f"{td_base_style} font-size:0.95rem; line-height:1.5;"
        rows_html.append(
            f"<tr>"
            f"<td style='{td_claim_style}'>{claim_clean}</td>"
            f"<td style='{td_source_style}'>{source_cell_html}</td>"
            f"<td style='{td_prob_style}'>{prob_cell_html}</td>"
            f"</tr>"
        )

    if not rows_html:
        empty_html = "<p style='color:#475569; font-style:italic; padding:12px;'>No claims available for comparison.</p>"
        return empty_html, 0

    th_style = (
        "position:sticky; top:0; background:#f1f5f9; color:#0f172a; font-weight:700; "
        "text-align:left; padding:12px 16px; border-bottom:2px solid #cbd5e1; z-index:1;"
    )
    table_parts = [
        "<div style='max-height:640px; overflow-y:auto; overflow-x:hidden; border:1px solid #cbd5e1; border-radius:8px; background:#ffffff; margin-bottom:10px;'>",
        "<table style='width:100%; table-layout:fixed; border-collapse:collapse; font-size:0.95rem; line-height:1.6; color:#1e293b; background:#ffffff;'>",
        "<colgroup><col style='width:36%;'/><col style='width:50%;'/><col style='width:14%;'/></colgroup>",
        f"<thead><tr><th style='{th_style}'>Claim</th><th style='{th_style}'>Source / Quote</th><th style='{th_style}'>Probability True</th></tr></thead>",
        "<tbody>",
        *rows_html,
        "</tbody>",
        "</table>",
        "</div>",
    ]
    return "\n".join(table_parts), len(rows_html)
