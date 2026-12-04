"""Stage 1: Structured Pydantic atomic claim extractor preserving ICD 203 hedging."""

from __future__ import annotations

import re

import config
from llm_client import LLMBackend
from schemas import AtomicClaim, ContextualChunk

_MITRE_PATTERN = re.compile(r"\b(T\d{4}(?:\.\d{3})?)\b", re.IGNORECASE)


def normalize_mitre_id(mitre_id: str | None) -> str | None:
    """Normalize valid-looking MITRE technique IDs to uppercase or return None."""
    if not mitre_id:
        return None
    match = _MITRE_PATTERN.search(mitre_id.strip())
    if not match:
        return None
    return match.group(1).upper()


def extract_claims_from_chunk(
    chunk: ContextualChunk,
    actor: str,
    llm: LLMBackend,
) -> list[AtomicClaim]:
    """Extract atomic claims from a single ContextualChunk using GENERATOR_MODEL."""
    raw_claims = llm.extract_claims(
        model=config.GENERATOR_MODEL,
        actor=actor,
        chunk=chunk,
    )

    normalized: list[AtomicClaim] = []
    for idx, claim in enumerate(raw_claims, start=1):
        claim_id = claim.claim_id.strip() or f"{chunk.chunk_id}_c{idx:02d}"
        normalized.append(
            AtomicClaim(
                claim_id=claim_id,
                actor=claim.actor.strip() or actor,
                category=claim.category,
                claim_text=claim.claim_text.strip(),
                source_hedging=claim.source_hedging,
                mitre_id=normalize_mitre_id(claim.mitre_id),
                doc_id=chunk.doc_id,
                chunk_id=chunk.chunk_id,
                verbatim_quote=claim.verbatim_quote.strip(),
            )
        )
    return normalized


def extract_all_claims(
    chunks: list[ContextualChunk],
    actor: str,
    llm: LLMBackend,
) -> list[AtomicClaim]:
    """Run atomic claim extraction across all ingested ContextualChunks."""
    all_claims: list[AtomicClaim] = []
    seen_ids: set[str] = set()

    for chunk in chunks:
        chunk_claims = extract_claims_from_chunk(chunk=chunk, actor=actor, llm=llm)
        for claim in chunk_claims:
            unique_id = claim.claim_id
            suffix = 2
            while unique_id in seen_ids:
                unique_id = f"{claim.claim_id}_{suffix}"
                suffix += 1
            seen_ids.add(unique_id)
            if unique_id != claim.claim_id:
                claim = claim.model_copy(update={"claim_id": unique_id})
            all_claims.append(claim)
    return all_claims
