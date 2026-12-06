"""Core Pydantic data schemas for the CTI Receipts pipeline."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator

HedgingLiteral = Literal[
    "confirmed_observed",
    "almost_certain",
    "likely",
    "roughly_even",
    "unlikely",
    "unspecified",
]

ClaimCategory = Literal[
    "strategic_intent",
    "initial_access_exploitation",
    "operational_tradecraft_ttps",
    "infrastructure_resources",
    "victimology_targeting",
    "evidence_gaps_constraints",
]

LEGACY_CATEGORY_MAP: dict[str, str] = {
    "goals_intent": "strategic_intent",
    "capabilities_ttps": "operational_tradecraft_ttps",
    "resources_infrastructure": "infrastructure_resources",
    "victimology": "victimology_targeting",
}

# Near-miss labels a model sometimes returns instead of the official ones (seen in the first live
# baseline run). Mapped rather than crashing; anything else still fails validation.
NEAR_MISS_CATEGORY_MAP: dict[str, str] = {
    "intent": "strategic_intent",
    "strategic": "strategic_intent",
    "initial_access": "initial_access_exploitation",
    "exploitation": "initial_access_exploitation",
    "tradecraft": "operational_tradecraft_ttps",
    "ttps": "operational_tradecraft_ttps",
    "infrastructure": "infrastructure_resources",
    "capacity_tier": "infrastructure_resources",
    "operational_capacity": "infrastructure_resources",
    "targeting": "victimology_targeting",
    "victimology": "victimology_targeting",
    "evidence_gap": "evidence_gaps_constraints",
    "evidence_gaps": "evidence_gaps_constraints",
    "gaps": "evidence_gaps_constraints",
}
NEAR_MISS_HEDGING_MAP: dict[str, str] = {
    "none": "unspecified",
    "media_relayed": "unspecified",
    "hedged": "likely",
    "speculative": "roughly_even",
    "possible": "roughly_even",
    "confirmed": "confirmed_observed",
    "observed": "confirmed_observed",
    "high_confidence": "almost_certain",
    "probable": "likely",
}
SourceAttribution = Literal[
    "authoring_agency_confirmed",
    "industry_partner_reported",
    "analytic_judgment",
    "unspecified",
]

VerdictLiteral = Literal["SUPPORTED", "DISTORTED", "UNSUPPORTED"]


class ContextualChunk(BaseModel):
    """A section-aware advisory chunk enriched with a 2-sentence situating header."""

    doc_id: str
    chunk_id: str
    section_title: str
    situating_header: str
    raw_text: str


class SourceReceipt(BaseModel):
    """Verbatim source receipt backing an analytical capability claim."""

    doc_id: str
    chunk_id: str
    verbatim_quote: str
    source_attribution: SourceAttribution = "unspecified"


class AtomicClaim(BaseModel):
    """Analytical capability claim backed by one or more verbatim source receipts."""

    claim_id: str
    actor: str
    category: ClaimCategory
    claim_text: str
    source_hedging: HedgingLiteral
    mitre_id: Optional[str] = None
    receipts: list[SourceReceipt] = Field(default_factory=list)
    # Backward-compatible primary receipt fields synced automatically
    doc_id: str = ""
    chunk_id: str = ""
    verbatim_quote: str = ""

    @model_validator(mode="before")
    @classmethod
    def _coerce_legacy_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        payload = dict(data)
        raw_cat = payload.get("category")
        if isinstance(raw_cat, str):
            key = raw_cat.strip().lower()
            if key in LEGACY_CATEGORY_MAP:
                payload["category"] = LEGACY_CATEGORY_MAP[key]
            elif key in NEAR_MISS_CATEGORY_MAP:
                payload["category"] = NEAR_MISS_CATEGORY_MAP[key]
        raw_hedge = payload.get("source_hedging")
        if isinstance(raw_hedge, str):
            hkey = raw_hedge.strip().lower()
            if hkey in NEAR_MISS_HEDGING_MAP:
                payload["source_hedging"] = NEAR_MISS_HEDGING_MAP[hkey]

        receipts = payload.get("receipts")
        doc_id = str(payload.get("doc_id") or "")
        chunk_id = str(payload.get("chunk_id") or "")
        quote = str(payload.get("verbatim_quote") or "")

        if not receipts and (quote or doc_id or chunk_id):
            payload["receipts"] = [
                {
                    "doc_id": doc_id,
                    "chunk_id": chunk_id,
                    "verbatim_quote": quote,
                    "source_attribution": "unspecified",
                }
            ]
        elif receipts and isinstance(receipts, list) and len(receipts) > 0:
            first = receipts[0]
            first_doc = first.get("doc_id", "") if isinstance(first, dict) else getattr(first, "doc_id", "")
            first_chunk = first.get("chunk_id", "") if isinstance(first, dict) else getattr(first, "chunk_id", "")
            first_quote = first.get("verbatim_quote", "") if isinstance(first, dict) else getattr(first, "verbatim_quote", "")
            if not doc_id:
                payload["doc_id"] = first_doc
            if not chunk_id:
                payload["chunk_id"] = first_chunk
            if not quote:
                payload["verbatim_quote"] = first_quote
        return payload

    @property
    def primary_quote(self) -> str:
        """Return the primary verbatim quote backing this claim."""
        if self.verbatim_quote:
            return self.verbatim_quote
        if self.receipts:
            return self.receipts[0].verbatim_quote
        return ""

    def all_receipts(self) -> list[SourceReceipt]:
        """Return all SourceReceipts, respecting model_copy updates on legacy primary fields."""
        if len(self.receipts) == 1:
            r0 = self.receipts[0]
            if (
                (self.verbatim_quote and self.verbatim_quote != r0.verbatim_quote)
                or (self.doc_id and self.doc_id != r0.doc_id)
                or (self.chunk_id and self.chunk_id != r0.chunk_id)
            ):
                return [
                    SourceReceipt(
                        doc_id=self.doc_id or r0.doc_id,
                        chunk_id=self.chunk_id or r0.chunk_id,
                        verbatim_quote=self.verbatim_quote or r0.verbatim_quote,
                        source_attribution=r0.source_attribution,
                    )
                ]
        if self.receipts:
            return list(self.receipts)
        if self.verbatim_quote or self.doc_id or self.chunk_id:
            return [
                SourceReceipt(
                    doc_id=self.doc_id,
                    chunk_id=self.chunk_id,
                    verbatim_quote=self.verbatim_quote,
                )
            ]
        return []


class ExtractedClaimList(BaseModel):
    """Structured wrapper returned by Stage 1 LLM extraction."""

    claims: list[AtomicClaim] = Field(default_factory=list)


class ConsolidatedClaimPayload(BaseModel):
    """Structured output returned by Stage 2.5 cross-chunk consolidation."""

    claim_text: str
    source_hedging: HedgingLiteral


class DeterministicCheckDetail(BaseModel):
    """Detailed Stage 2 deterministic audit metrics for a single AtomicClaim."""

    claim_id: str
    quote_partial_ratio: float
    quote_pass: bool
    mitre_valid: bool
    actor_alias_pass: bool
    deterministic_pass: bool
    notes: str = ""
    # True when the normalized quote is an exact substring of the chunk (fuzzy pass may hide edits).
    quote_exact: bool = False
    # How the actor check passed: "chunk_named" | "doc_explicit" | "doc_contextual" | "failed".
    actor_check_mode: str = ""
    # True when the only actor evidence is an alias whose link to the target actor is disputed.
    contested_alias: bool = False
    valid_receipt_count: int = 0
    total_receipt_count: int = 0
    # Hedge check: is the claim stated more certainly than its source?
    #   "ok" | "flag" (only the surrounding sentence hedges) | "fail" (the quote itself hedges)
    hedge_check: str = ""
    source_hedge_level: str = ""
    claim_hedge_level: str = ""
    # Vendor-name check: every valid receipt comes from reporting that uses a contested vendor name
    # (e.g. Trend Micro's "Earth Estries"), never from a source that says Salt Typhoon.
    vendor_name_only: bool = False
    reported_names: list[str] = Field(default_factory=list)


class ValidationResult(BaseModel):
    """Stage 3 isolated validator verdict and calibrated support probability."""

    claim_id: str
    deterministic_pass: bool
    verdict: VerdictLiteral
    calibrated_prob: float = Field(ge=0.0, le=1.0)
    rationale: str


class NaiveBaselineOutput(BaseModel):
    """Structured output for the single-prompt Naive Baseline generator."""

    profile_markdown: str
    claims: list[AtomicClaim] = Field(default_factory=list)
    naive_confidences: dict[str, float] = Field(default_factory=dict)


class PipelineRunBundle(BaseModel):
    """Serializable bundle of artifacts produced by a grounded or baseline run."""

    mode: Literal["grounded", "baseline"]
    actor: str
    # "mock" | "live". Results from a mock backend are smoke tests and must never be reported.
    backend: str = "unknown"
    generator_model: str = ""
    validator_model: str = ""
    corpus_dir: str = ""
    merge_mode: str = ""
    # Baseline only: did each claim cite the document its quote comes from? (stage4.baseline_citation_report)
    citation_checks: dict[str, dict[str, Any]] = Field(default_factory=dict)
    citation_summary: dict[str, int] = Field(default_factory=dict)
    # Grounded only: Stage 4.5 sentence-by-sentence final check of the written assessment.
    final_check: list[dict[str, Any]] = Field(default_factory=list)
    final_check_summary: dict[str, int] = Field(default_factory=dict)
    # MITRE IDs fixed before Stage 2: {claim_id: "remapped:OLD->NEW" | "stripped:OLD"} + counts.
    mitre_actions: dict[str, str] = Field(default_factory=dict)
    mitre_summary: dict[str, int] = Field(default_factory=dict)
    total_chunks: int = 0
    skipped_chunks: int = 0
    raw_claims_count: int = 0
    post_stage2_claims_count: int = 0
    consolidated_claims_count: int = 0
    chunks: list[ContextualChunk] = Field(default_factory=list)
    claims: list[AtomicClaim] = Field(default_factory=list)
    deterministic_details: dict[str, DeterministicCheckDetail] = Field(default_factory=dict)
    validations: list[ValidationResult] = Field(default_factory=list)
    naive_probs: dict[str, float] = Field(default_factory=dict)
    reference_labels: dict[str, VerdictLiteral] = Field(default_factory=dict)
    profile_markdown: str = ""
