"""Stage 3: Pluggable, strictly isolated claim validators (ZeroShotAPIValidator, OpenWeightValidator)."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections import Counter
from typing import Optional

import httpx

import config
from llm_client import LLMBackend, ValidatorVote
from schemas import (
    AtomicClaim,
    ContextualChunk,
    DeterministicCheckDetail,
    ValidationResult,
    VerdictLiteral,
)

_RLCR_VERDICT_RE = re.compile(
    r"<verdict>\s*(SUPPORTED|DISTORTED|UNSUPPORTED)\s*</verdict>",
    re.IGNORECASE,
)
_RLCR_PROB_RE = re.compile(
    r"<prob>\s*([01](?:\.\d+)?|\.\d+)\s*</prob>",
    re.IGNORECASE,
)
_RLCR_THINK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.IGNORECASE)


def parse_rlcr_output(text: str) -> tuple[VerdictLiteral, float, str]:
    """Parse <think>...</think><verdict>...</verdict><prob>0.XX</prob> completions."""
    v_match = _RLCR_VERDICT_RE.search(text)
    p_match = _RLCR_PROB_RE.search(text)
    t_match = _RLCR_THINK_RE.search(text)

    raw_verdict = v_match.group(1).upper() if v_match else "UNSUPPORTED"
    verdict: VerdictLiteral = (
        raw_verdict
        if raw_verdict in ("SUPPORTED", "DISTORTED", "UNSUPPORTED")
        else "UNSUPPORTED"
    )
    prob = float(p_match.group(1)) if p_match else (0.75 if verdict == "SUPPORTED" else 0.15)
    prob = max(0.0, min(1.0, prob))
    rationale = (
        re.sub(r"\s+", " ", t_match.group(1)).strip()[:300]
        if t_match
        else "Parsed from OpenWeight RLCR completion."
    )
    return verdict, prob, rationale


def build_isolated_validator_prompt(
    chunk: ContextualChunk | list[ContextualChunk],
    claim: AtomicClaim,
) -> str:
    """Format strictly isolated (cited ContextualChunk(s), AtomicClaim) context for validation."""
    chunk_list = chunk if isinstance(chunk, list) else [chunk]
    chunks_text = "\n\n".join(
        f"[ContextualChunk {idx}]\n"
        f"doc_id: {ch.doc_id}\n"
        f"chunk_id: {ch.chunk_id}\n"
        f"section_title: {ch.section_title}\n"
        f"situating_header: {ch.situating_header}\n"
        f"raw_text: {ch.raw_text}"
        for idx, ch in enumerate(chunk_list, start=1)
    )
    receipts_json = json.dumps([r.model_dump() for r in claim.all_receipts()], indent=2)
    return (
        "Evaluate whether the consolidated AtomicClaim is strictly entailed by the cited ContextualChunk(s), "
        "and verify consolidation did not exaggerate scope or upgrade epistemic hedging.\n"
        "Output format:\n"
        "<think>Brief verification of entailment, scope, actor attribution, and ICD 203 hedging.</think>\n"
        "<verdict>SUPPORTED|DISTORTED|UNSUPPORTED</verdict>\n"
        "<prob>0.XX</prob>\n\n"
        f"{chunks_text}\n\n"
        f"[AtomicClaim]\n"
        f"actor: {claim.actor}\n"
        f"category: {claim.category}\n"
        f"source_hedging: {claim.source_hedging}\n"
        f"mitre_id: {claim.mitre_id}\n"
        f"claim_text: {claim.claim_text}\n"
        f"receipts: {receipts_json}\n"
    )


class BaseValidator(ABC):
    """Abstract interface for Stage 3 claim validators with strict single-claim isolation."""

    @abstractmethod
    def validate_claim(
        self,
        chunk: ContextualChunk,
        claim: AtomicClaim,
        det_detail: DeterministicCheckDetail,
    ) -> ValidationResult:
        """Validate one (ContextualChunk, AtomicClaim) pair in complete isolation."""

    def validate_consolidated_claim(
        self,
        chunks: list[ContextualChunk],
        claim: AtomicClaim,
        det_detail: DeterministicCheckDetail,
    ) -> ValidationResult:
        """Validate one consolidated AtomicClaim against the list of chunks cited by its receipts."""
        if not chunks:
            return ValidationResult(
                claim_id=claim.claim_id,
                deterministic_pass=False,
                verdict="UNSUPPORTED",
                calibrated_prob=0.0,
                rationale="No cited chunks available; cannot verify consolidated claim.",
            )
        return self.validate_claim(chunk=chunks[0], claim=claim, det_detail=det_detail)

    def validate_claims(
        self,
        claims: list[AtomicClaim],
        chunks_by_id: dict[str, ContextualChunk],
        det_details: dict[str, DeterministicCheckDetail],
    ) -> list[ValidationResult]:
        """Validate each claim independently against only the chunks cited by its receipts."""
        results: list[ValidationResult] = []
        for claim in claims:
            det = det_details[claim.claim_id]
            cited_chunks: list[ContextualChunk] = []
            seen_cids: set[str] = set()
            for r in claim.all_receipts():
                if r.chunk_id not in seen_cids and r.chunk_id in chunks_by_id:
                    seen_cids.add(r.chunk_id)
                    cited_chunks.append(chunks_by_id[r.chunk_id])

            if not cited_chunks:
                results.append(
                    ValidationResult(
                        claim_id=claim.claim_id,
                        deterministic_pass=False,
                        verdict="UNSUPPORTED",
                        calibrated_prob=0.0,
                        rationale=f"Cited chunk(s) missing; cannot verify claim '{claim.claim_id}'.",
                    )
                )
                continue

            if len(cited_chunks) == 1:
                results.append(
                    self.validate_claim(chunk=cited_chunks[0], claim=claim, det_detail=det)
                )
            else:
                results.append(
                    self.validate_consolidated_claim(chunks=cited_chunks, claim=claim, det_detail=det)
                )
        return results


def _aggregate_votes(votes: list[ValidatorVote]) -> tuple[VerdictLiteral, float, str]:
    """Aggregate K validator samples into majority verdict and calibrated support prob."""
    if not votes:
        return "UNSUPPORTED", 0.0, "No validator samples collected."

    counts = Counter(v.verdict for v in votes)
    # Conservative tie-breaking: UNSUPPORTED > DISTORTED > SUPPORTED
    priority = {"UNSUPPORTED": 3, "DISTORTED": 2, "SUPPORTED": 1}
    majority_verdict: VerdictLiteral = max(
        counts.keys(),
        key=lambda v: (counts[v], priority[v]),
    )

    empirical_support_rate = counts.get("SUPPORTED", 0) / len(votes)
    mean_sample_prob = sum(v.support_prob for v in votes) / len(votes)
    calibrated_prob = max(0.0, min(1.0, 0.7 * empirical_support_rate + 0.3 * mean_sample_prob))

    majority_rationales = [v.rationale for v in votes if v.verdict == majority_verdict and v.rationale]
    rationale = (
        majority_rationales[0]
        if majority_rationales
        else f"Consensus {majority_verdict} across {len(votes)} samples."
    )
    return majority_verdict, round(calibrated_prob, 4), rationale


class ZeroShotAPIValidator(BaseValidator):
    """Cross-family API validator using K-sample self-consistency (and token logprobs if available)."""

    def __init__(
        self,
        llm: LLMBackend,
        validator_model: str = config.VALIDATOR_MODEL,
        generator_model: str = config.GENERATOR_MODEL,
        k_samples: int = config.VALIDATOR_K_SAMPLES,
    ) -> None:
        config.enforce_model_separation(
            generator_model=generator_model,
            validator_model=validator_model,
        )
        self.llm = llm
        self.validator_model = validator_model
        self.k_samples = k_samples

    def _validate_against_chunks(
        self,
        chunks: ContextualChunk | list[ContextualChunk],
        claim: AtomicClaim,
        det_detail: DeterministicCheckDetail,
    ) -> ValidationResult:
        votes = self.llm.sample_validator_votes(
            model=self.validator_model,
            chunks=chunks,
            claim=claim,
            k=self.k_samples,
        )
        verdict, prob, rationale = _aggregate_votes(votes)

        if not det_detail.deterministic_pass:
            verdict = "UNSUPPORTED"
            prob = min(prob, 0.04)
            rationale = f"Deterministic verification failed ({det_detail.notes}). {rationale}"

        return ValidationResult(
            claim_id=claim.claim_id,
            deterministic_pass=det_detail.deterministic_pass,
            verdict=verdict,
            calibrated_prob=round(prob, 4),
            rationale=rationale.strip(),
        )

    def validate_claim(
        self,
        chunk: ContextualChunk,
        claim: AtomicClaim,
        det_detail: DeterministicCheckDetail,
    ) -> ValidationResult:
        return self._validate_against_chunks(chunk, claim, det_detail)

    def validate_consolidated_claim(
        self,
        chunks: list[ContextualChunk],
        claim: AtomicClaim,
        det_detail: DeterministicCheckDetail,
    ) -> ValidationResult:
        if not chunks:
            return super().validate_consolidated_claim(chunks, claim, det_detail)
        return self._validate_against_chunks(chunks, claim, det_detail)


class OpenWeightValidator(BaseValidator):
    """Pluggable open-weight RLCR validator (local vLLM endpoint, Unsloth model, or mock fallback)."""

    def __init__(
        self,
        model_path_or_id: str = config.OPENWEIGHT_MODEL,
        endpoint_url: str = config.OPENWEIGHT_ENDPOINT,
        llm_fallback: Optional[LLMBackend] = None,
    ) -> None:
        self.model_path_or_id = model_path_or_id
        self.endpoint_url = endpoint_url.strip()
        self.llm_fallback = llm_fallback
        self._hf_model = None
        self._hf_tokenizer = None

    def _infer_via_endpoint(self, prompt: str) -> str:
        resp = httpx.post(
            f"{self.endpoint_url.rstrip('/')}/v1/chat/completions",
            json={
                "model": self.model_path_or_id,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 384,
            },
            timeout=45.0,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    def _infer_via_local_unsloth(self, prompt: str) -> str:
        if self._hf_model is None or self._hf_tokenizer is None:
            from unsloth import FastLanguageModel

            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=self.model_path_or_id,
                max_seq_length=2048,
                load_in_4bit=True,
            )
            FastLanguageModel.for_inference(model)
            self._hf_model = model
            self._hf_tokenizer = tokenizer

        inputs = self._hf_tokenizer([prompt], return_tensors="pt").to(self._hf_model.device)
        outputs = self._hf_model.generate(**inputs, max_new_tokens=384, temperature=0.1)
        return self._hf_tokenizer.decode(outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)

    def _validate_against_chunks(
        self,
        chunks: ContextualChunk | list[ContextualChunk],
        claim: AtomicClaim,
        det_detail: DeterministicCheckDetail,
    ) -> ValidationResult:
        prompt = build_isolated_validator_prompt(chunk=chunks, claim=claim)
        completion: str | None = None

        if self.endpoint_url:
            completion = self._infer_via_endpoint(prompt)
        elif self.llm_fallback is None:
            completion = self._infer_via_local_unsloth(prompt)
        else:
            votes = self.llm_fallback.sample_validator_votes(
                model=self.model_path_or_id,
                chunks=chunks,
                claim=claim,
                k=1,
            )
            v = votes[0]
            completion = (
                f"<think>{v.rationale}</think>"
                f"<verdict>{v.verdict}</verdict>"
                f"<prob>{v.support_prob:.2f}</prob>"
            )

        verdict, prob, rationale = parse_rlcr_output(completion)
        if not det_detail.deterministic_pass:
            verdict = "UNSUPPORTED"
            prob = min(prob, 0.04)
            rationale = f"Deterministic check failed ({det_detail.notes}). {rationale}"

        return ValidationResult(
            claim_id=claim.claim_id,
            deterministic_pass=det_detail.deterministic_pass,
            verdict=verdict,
            calibrated_prob=round(prob, 4),
            rationale=rationale,
        )

    def validate_claim(
        self,
        chunk: ContextualChunk,
        claim: AtomicClaim,
        det_detail: DeterministicCheckDetail,
    ) -> ValidationResult:
        return self._validate_against_chunks(chunk, claim, det_detail)

    def validate_consolidated_claim(
        self,
        chunks: list[ContextualChunk],
        claim: AtomicClaim,
        det_detail: DeterministicCheckDetail,
    ) -> ValidationResult:
        if not chunks:
            return super().validate_consolidated_claim(chunks, claim, det_detail)
        return self._validate_against_chunks(chunks, claim, det_detail)
