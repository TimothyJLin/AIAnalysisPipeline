"""Stage 4: Grounded capability profile synthesizer and Naive Single-Prompt Baseline."""

from __future__ import annotations

import re

from rapidfuzz import fuzz

import config
from llm_client import LLMBackend
from schemas import AtomicClaim, ContextualChunk, ValidationResult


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
    """Format an auditable Markdown receipts table for surviving claims."""
    lines = [
        "## Verified Source Receipts",
        "",
        "| Claim ID | Category | Hedging | MITRE ID | Prob | Doc / Chunk | Verbatim Receipt |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for claim, val in surviving_pairs:
        quote_short = re.sub(r"\s+", " ", claim.verbatim_quote).strip().replace("|", "\\|")
        if len(quote_short) > 120:
            quote_short = quote_short[:117] + "..."
        mitre = claim.mitre_id or "-"
        lines.append(
            f"| `{claim.claim_id}` | {claim.category} | `{claim.source_hedging}` | "
            f"`{mitre}` | {val.calibrated_prob:.2f} | `{claim.doc_id}` / `{claim.chunk_id}` | "
            f"\"{quote_short}\" |"
        )
    return "\n".join(lines) + "\n"


def synthesize_grounded_profile(
    actor: str,
    surviving_pairs: list[tuple[AtomicClaim, ValidationResult]],
    llm: LLMBackend,
) -> str:
    """Synthesize a capability profile ONLY from surviving verified claims + receipts table."""
    if not surviving_pairs:
        return (
            f"# Grounded Capability Profile: {actor}\n\n"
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
            "verbatim_quote": claim.verbatim_quote,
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
    probe = claim.verbatim_quote or claim.claim_text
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
    """Stuff all raw advisories into one prompt and decompose output into AtomicClaims."""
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
        reconciled = claim.model_copy(
            update={"claim_id": cid, "doc_id": doc_id, "chunk_id": chunk_id}
        )
        reconciled_claims.append(reconciled)
        raw_p = baseline_out.naive_confidences.get(cid, 0.90)
        naive_probs[cid] = max(0.0, min(1.0, float(raw_p)))

    return baseline_out.profile_markdown, reconciled_claims, naive_probs
