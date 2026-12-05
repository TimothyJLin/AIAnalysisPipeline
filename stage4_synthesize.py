"""Stage 4: Grounded 5-section capability profile synthesizer and Naive Single-Prompt Baseline."""

from __future__ import annotations

import re

from rapidfuzz import fuzz

import config
from llm_client import LLMBackend
from schemas import AtomicClaim, ContextualChunk, SourceReceipt, ValidationResult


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
