"""MITRE remapping, checker document context, and parallel checking keep results correct."""

from __future__ import annotations

import llm_client
from schemas import AtomicClaim, ContextualChunk, DeterministicCheckDetail, SourceReceipt, ValidationResult
from stage2_deterministic import MitreStixIndex, normalize_mitre_ids
from stage3_validate import BaseValidator


def _claim(cid: str, mitre: str | None) -> AtomicClaim:
    r = SourceReceipt(doc_id="s01", chunk_id="s01__chunk_01", verbatim_quote="quote text long enough")
    return AtomicClaim(claim_id=cid, actor="Salt Typhoon", category="operational_tradecraft_ttps",
                       claim_text="t", source_hedging="unspecified", mitre_id=mitre, receipts=[r],
                       doc_id="s01", chunk_id=r.chunk_id, verbatim_quote=r.verbatim_quote)


def test_normalize_mitre_ids_remaps_strips_and_keeps() -> None:
    idx = MitreStixIndex(allow_seed=True)
    active = next(iter(idx.active_techniques))
    idx.replacement["T9999.001"] = active  # pretend a revoked ID with a successor
    claims = [_claim("a", active), _claim("b", "T9999.001"), _claim("c", "T0000.999"), _claim("d", None)]
    out, actions, counts = normalize_mitre_ids(claims, idx)
    assert [c.mitre_id for c in out] == [active, active, None, None]
    assert actions == {"b": f"remapped:T9999.001->{active}", "c": "stripped:T0000.999"}
    assert counts["remapped"] == 1 and counts["stripped"] == 1 and len(out) == 4


def test_document_context_lines() -> None:
    llm_client.set_document_context({
        "s06": {"publisher": "Cisco Talos", "names_used": "Salt Typhoon", "attribution": "explicit"},
        "s08": {"publisher": "Trend Micro", "names_used": "Earth Estries", "attribution": "contested"},
    })
    assert "about the group it names: Salt Typhoon" in llm_client._DOC_CONTEXT["s06"]
    assert "disputed" in llm_client._DOC_CONTEXT["s08"]
    llm_client.set_document_context({})


def test_parallel_validation_keeps_claim_order() -> None:
    import time

    class _V(BaseValidator):
        max_workers = 4

        def validate_claim(self, chunk, claim, det_detail):
            time.sleep(0.01 * (5 - int(claim.claim_id[1:]) % 5))  # finish out of order
            return ValidationResult(claim_id=claim.claim_id, deterministic_pass=True, verdict="SUPPORTED",
                                    calibrated_prob=0.9, rationale="")

    claims = [_claim(f"c{i}", None) for i in range(12)]
    chunks = {"s01__chunk_01": ContextualChunk(chunk_id="s01__chunk_01", doc_id="s01", doc_title="d",
                                               section_title="s", situating_header="", raw_text="x")}
    det = {c.claim_id: DeterministicCheckDetail(claim_id=c.claim_id, quote_partial_ratio=100, quote_pass=True,
                                                mitre_valid=True, actor_alias_pass=True, deterministic_pass=True)
           for c in claims}
    res = _V().validate_claims(claims, chunks, det)
    assert [r.claim_id for r in res] == [c.claim_id for c in claims]
