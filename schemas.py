"""Core Pydantic data schemas for the CTI Receipts pipeline."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

HedgingLiteral = Literal[
    "confirmed_observed",
    "almost_certain",
    "likely",
    "roughly_even",
    "unlikely",
    "unspecified",
]

ClaimCategory = Literal[
    "goals_intent",
    "capabilities_ttps",
    "resources_infrastructure",
    "victimology",
]

VerdictLiteral = Literal["SUPPORTED", "DISTORTED", "UNSUPPORTED"]


class ContextualChunk(BaseModel):
    """A section-aware advisory chunk enriched with a 2-sentence situating header."""

    doc_id: str
    chunk_id: str
    section_title: str
    situating_header: str
    raw_text: str


class AtomicClaim(BaseModel):
    """Single atomic capability claim backed by a verbatim source quote."""

    claim_id: str
    actor: str
    category: ClaimCategory
    claim_text: str
    source_hedging: HedgingLiteral
    mitre_id: Optional[str] = None
    doc_id: str
    chunk_id: str
    verbatim_quote: str


class ExtractedClaimList(BaseModel):
    """Structured wrapper returned by Stage 1 LLM extraction."""

    claims: list[AtomicClaim] = Field(default_factory=list)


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
    chunks: list[ContextualChunk] = Field(default_factory=list)
    claims: list[AtomicClaim] = Field(default_factory=list)
    deterministic_details: dict[str, DeterministicCheckDetail] = Field(default_factory=dict)
    validations: list[ValidationResult] = Field(default_factory=list)
    naive_probs: dict[str, float] = Field(default_factory=dict)
    reference_labels: dict[str, VerdictLiteral] = Field(default_factory=dict)
    profile_markdown: str = ""
