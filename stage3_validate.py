"""Stage 3: Pluggable, strictly isolated claim validators (ZeroShotAPIValidator, OpenWeightValidator)."""

from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
import re
from abc import ABC, abstractmethod
from collections import Counter
from typing import Any, Callable, Optional

import httpx
import numpy as np
from rapidfuzz import fuzz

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

    # Claims checked at once. API validators raise this (CTI_CHECKER_WORKERS); local models stay at 1.
    max_workers: int = 1

    def _validate_one(
        self,
        claim: AtomicClaim,
        chunks_by_id: dict[str, ContextualChunk],
        det_details: dict[str, DeterministicCheckDetail],
    ) -> ValidationResult:
        det = det_details[claim.claim_id]
        cited_chunks: list[ContextualChunk] = []
        seen_cids: set[str] = set()
        for r in claim.all_receipts():
            if r.chunk_id not in seen_cids and r.chunk_id in chunks_by_id:
                seen_cids.add(r.chunk_id)
                cited_chunks.append(chunks_by_id[r.chunk_id])

        if not cited_chunks:
            return ValidationResult(
                claim_id=claim.claim_id,
                deterministic_pass=False,
                verdict="UNSUPPORTED",
                calibrated_prob=0.0,
                rationale=f"Cited chunk(s) missing; cannot verify claim '{claim.claim_id}'.",
            )
        if len(cited_chunks) == 1:
            return self.validate_claim(chunk=cited_chunks[0], claim=claim, det_detail=det)
        return self.validate_consolidated_claim(chunks=cited_chunks, claim=claim, det_detail=det)

    def validate_claims(
        self,
        claims: list[AtomicClaim],
        chunks_by_id: dict[str, ContextualChunk],
        det_details: dict[str, DeterministicCheckDetail],
    ) -> list[ValidationResult]:
        """Validate each claim independently against only the chunks cited by its receipts.

        Claims are independent, so API validators check several at once (results keep claim order).
        """
        total = len(claims)
        done = 0
        lock = threading.Lock()

        def run(claim: AtomicClaim) -> ValidationResult:
            nonlocal done
            res = self._validate_one(claim, chunks_by_id, det_details)
            with lock:
                done += 1
                if done % 5 == 0 or done == total:
                    print(f"  [Stage 3] claim {done}/{total}", flush=True)
            return res

        workers = max(1, int(self.max_workers))
        if workers == 1 or total <= 1:
            return [run(c) for c in claims]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(run, claims))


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
        self.max_workers = 1 if getattr(llm, "is_mock", False) else config.CHECKER_WORKERS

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
        capped_chunks = _cap_chunks_for_validator(chunks, claim, max_total_chars=6000)
        return self._validate_against_chunks(capped_chunks, claim, det_detail)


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
        capped_chunks = _cap_chunks_for_validator(chunks, claim, max_total_chars=6000)
        return self._validate_against_chunks(capped_chunks, claim, det_detail)


# ---------------------------------------------------------------------------
# Frozen NLI Cross-Encoder + Calibration Feature Extractor (Zero API Keys)
# ---------------------------------------------------------------------------

NLI_CROSS_ENCODER_MODEL_ID = "cross-encoder/nli-deberta-v3-small"
CALIBRATION_FEATURE_NAMES: tuple[str, ...] = (
    "nli_entailment",
    "nli_contradiction",
    "nli_neutral",
    "raw_llm_prob",
    "quote_fuzzy_score",
    "hedging_mismatch",
    "corroborating_doc_count",
)

_NLI_MODEL_SINGLETON: dict[str, Any] = {}

_HEDGE_CUE_RE = re.compile(
    r"\b("
    r"likely|probably|possibly|possible|suspected|suspect|suggest|suggests|suggested|"
    r"may|might|could|assess|assessed|assesses|believe|believed|"
    r"moderate confidence|low confidence|roughly even|unlikely|"
    r"industry reporting|industry partner|private sector|unconfirmed|reportedly|"
    r"not independently confirmed"
    r")\b",
    re.IGNORECASE,
)

_UNHEDGED_CONFIRMED_RE = re.compile(
    r"\b(confirmed|verified|definitively|certainly|routinely|always|across all|universally|undeniably|proven)\b",
    re.IGNORECASE,
)

_HEDGING_PRIOR_PROB: dict[str, float] = {
    "confirmed_observed": 0.92,
    "almost_certain": 0.88,
    "likely": 0.76,
    "roughly_even": 0.58,
    "unlikely": 0.30,
    "unspecified": 0.85,
}

_TECH_ID_RE = re.compile(r"\b(?:CVE-\d{4}-\d+|T\d{4}(?:\.\d{3})?)\b", re.IGNORECASE)


def _softmax_3way(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable 3-way softmax probabilities."""
    arr = np.asarray(logits, dtype=float).reshape(3)
    shifted = arr - np.max(arr)
    exps = np.exp(shifted)
    denom = float(np.sum(exps))
    if denom <= 0.0 or not np.isfinite(denom):
        return np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=float)
    return exps / denom


_NLI_LOAD_ERRORS: dict[str, str] = {}

NLI_FIX_HINT = (
    "Fix: run  .venv\\Scripts\\python.exe -m pip install sentencepiece protobuf sentence-transformers  "
    "and make sure the first run can reach huggingface.co to download the model. "
    "To deliberately use the word-overlap stand-in instead, set CTI_OFFLINE_NLI=1."
)


def nli_offline_requested() -> bool:
    return os.getenv("CTI_OFFLINE_NLI", "0") == "1"


def get_nli_cross_encoder(model_id: str = NLI_CROSS_ENCODER_MODEL_ID) -> Any | None:
    """Lazily load and cache a frozen sentence-transformers CrossEncoder singleton.

    Returns None when CTI_OFFLINE_NLI=1 or loading failed. A failure is printed once with the
    real error and remembered in _NLI_LOAD_ERRORS (see nli_scorer_status / require_nli_model).
    """
    if nli_offline_requested():
        return None
    if model_id in _NLI_MODEL_SINGLETON:
        return _NLI_MODEL_SINGLETON[model_id]

    try:
        from sentence_transformers import CrossEncoder

        encoder = CrossEncoder(model_id)
    except Exception as exc:  # noqa: BLE001 - report every failure, then fall back
        msg = f"{type(exc).__name__}: {exc}".strip()
        _NLI_LOAD_ERRORS[model_id] = msg[:500]
        _NLI_MODEL_SINGLETON[model_id] = None
        print(
            f"[NLI WARNING] Could not load {model_id} -> scores will come from the word-overlap "
            f"stand-in, NOT the real model.\n  Error: {msg[:300]}\n  {NLI_FIX_HINT}",
            flush=True,
        )
        return None

    _NLI_LOAD_ERRORS.pop(model_id, None)
    _NLI_MODEL_SINGLETON[model_id] = encoder
    return encoder


def nli_scorer_status(model_id: str = NLI_CROSS_ENCODER_MODEL_ID) -> str:
    """Which scorer produced NLI numbers: 'cross_encoder:<id>', 'offline_stand_in (...)'."""
    if nli_offline_requested():
        return "offline_stand_in (CTI_OFFLINE_NLI=1)"
    encoder = get_nli_cross_encoder(model_id)
    if encoder is not None:
        return f"cross_encoder:{model_id}"
    return f"offline_stand_in (load failed: {_NLI_LOAD_ERRORS.get(model_id, 'unknown error')})"


def require_nli_model(model_id: str = NLI_CROSS_ENCODER_MODEL_ID) -> str:
    """Stop with a clear error if the real NLI model cannot load (unless CTI_OFFLINE_NLI=1)."""
    status = nli_scorer_status(model_id)
    if status.startswith("offline_stand_in (load failed"):
        raise RuntimeError(
            f"The NLI model {model_id} did not load, so NLI scores would silently come from a "
            f"word-overlap stand-in.\n  Error: {_NLI_LOAD_ERRORS.get(model_id)}\n  {NLI_FIX_HINT}"
        )
    return status


def _offline_nli_probs(premise: str, hypothesis: str) -> tuple[float, float, float]:
    """Deterministic local NLI fallback when sentence-transformers/HF weights are offline."""
    prem_low = re.sub(r"\s+", " ", (premise or "").strip()).lower()
    hyp_low = re.sub(r"\s+", " ", (hypothesis or "").strip()).lower()
    if not prem_low or not hyp_low:
        return 0.15, 0.25, 0.60

    tok_set = float(fuzz.token_set_ratio(hyp_low, prem_low)) / 100.0
    partial = float(fuzz.partial_ratio(hyp_low, prem_low)) / 100.0
    overlap = 0.6 * tok_set + 0.4 * partial

    # Penalize contradictions from swapped IDs, hedging distortion, or negation polarity mismatch
    contra_boost = 0.0
    hyp_ids = {m.upper() for m in _TECH_ID_RE.findall(hyp_low)}
    prem_ids = {m.upper() for m in _TECH_ID_RE.findall(prem_low)}
    if hyp_ids and not hyp_ids.issubset(prem_ids):
        contra_boost += 2.2

    prem_neg = "not observed" in prem_low or "not been observed" in prem_low or "no evidence" in prem_low
    hyp_neg = "not observed" in hyp_low or "not been observed" in hyp_low or "no evidence" in hyp_low
    if prem_neg != hyp_neg:
        contra_boost += 2.0

    if detect_hedging_mismatch(prem_low, hyp_low) >= 0.5 and _UNHEDGED_CONFIRMED_RE.search(hyp_low):
        contra_boost += 1.4

    logit_entail = 3.2 * overlap - 1.2 - 0.8 * contra_boost
    logit_contra = 2.4 * (1.0 - overlap) - 1.1 + contra_boost
    logit_neutral = 1.4 - 2.0 * abs(overlap - 0.5) - 0.5 * contra_boost

    probs = _softmax_3way(np.array([logit_contra, logit_entail, logit_neutral], dtype=float))
    return float(probs[1]), float(probs[0]), float(probs[2])


def score_nli_cross_encoder(
    premise: str,
    hypothesis: str,
    model_id: str = NLI_CROSS_ENCODER_MODEL_ID,
    nli_scorer: Callable[[str, str], tuple[float, float, float]] | None = None,
) -> tuple[float, float, float]:
    """Return (nli_entailment, nli_contradiction, nli_neutral) summing to 1.0."""
    if nli_scorer is not None:
        ent, con, neu = nli_scorer(premise, hypothesis)
        vec = np.clip(np.array([ent, con, neu], dtype=float), 0.0, None)
        total = float(np.sum(vec))
        if total > 0.0 and abs(total - 1.0) > 1e-3:
            vec = vec / total
        elif total == 0.0:
            vec = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=float)
        return float(vec[0]), float(vec[1]), float(vec[2])

    encoder = get_nli_cross_encoder(model_id)
    if encoder is None:
        return _offline_nli_probs(premise, hypothesis)

    used_apply_softmax = True
    try:
        preds = encoder.predict([(premise, hypothesis)], apply_softmax=False)
    except TypeError:
        used_apply_softmax = False
        preds = encoder.predict([(premise, hypothesis)])

    raw = np.asarray(preds, dtype=float)
    if raw.ndim == 2:
        raw = raw[0]
    raw = raw.reshape(3)

    if used_apply_softmax or not (
        np.all(raw >= 0.0) and np.all(raw <= 1.0) and abs(float(np.sum(raw)) - 1.0) < 1e-2
    ):
        probs = _softmax_3way(raw)
    else:
        probs = raw / float(np.sum(raw))

    # Canonical cross-encoder/nli-deberta-v3-small id2label: {0: contradiction, 1: entailment, 2: neutral}
    idx_contra, idx_entail, idx_neutral = 0, 1, 2
    config_obj = getattr(getattr(encoder, "model", None), "config", None)
    id2label = getattr(config_obj, "id2label", None)
    if isinstance(id2label, dict):
        for k, v in id2label.items():
            lbl = str(v).lower()
            idx_k = int(k)
            if "contrad" in lbl:
                idx_contra = idx_k
            elif "entail" in lbl:
                idx_entail = idx_k
            elif "neut" in lbl:
                idx_neutral = idx_k

    return float(probs[idx_entail]), float(probs[idx_contra]), float(probs[idx_neutral])


def detect_hedging_mismatch(chunk_text: str, claim_text: str) -> float:
    """Return 1.0 when chunk_text carries epistemic hedges dropped into unhedged claim_text."""
    if not chunk_text or not claim_text:
        return 0.0
    chunk_has_hedge = bool(_HEDGE_CUE_RE.search(chunk_text))
    if not chunk_has_hedge:
        return 0.0
    claim_has_hedge = bool(_HEDGE_CUE_RE.search(claim_text))
    if not claim_has_hedge:
        return 1.0
    if _UNHEDGED_CONFIRMED_RE.search(claim_text) and not _UNHEDGED_CONFIRMED_RE.search(chunk_text):
        return 1.0
    return 0.0


def _normalize_chunk_entries(
    chunk_text: str | ContextualChunk | list[ContextualChunk],
) -> list[tuple[str, str, str]]:
    """Normalize string / ContextualChunk / list[ContextualChunk] into (doc_id, chunk_id, text) entries."""
    if isinstance(chunk_text, str):
        return [("", "", chunk_text)]
    if isinstance(chunk_text, ContextualChunk):
        return [(chunk_text.doc_id, chunk_text.chunk_id, f"{chunk_text.situating_header}\n{chunk_text.raw_text}".strip())]
    entries = [
        (ch.doc_id, ch.chunk_id, f"{ch.situating_header}\n{ch.raw_text}".strip())
        for ch in chunk_text
    ]
    return entries or [("", "", "")]


def _cap_chunks_for_validator(
    chunks: list[ContextualChunk],
    claim: AtomicClaim,
    max_total_chars: int = 6000,
) -> list[ContextualChunk]:
    """Keep multi-chunk validator context bounded around receipt quotes if total raw_text exceeds limit."""
    if not chunks or sum(len(ch.raw_text or "") for ch in chunks) <= max_total_chars:
        return chunks
    from stage4_synthesize import _find_quote_span_in_text, _window_around_span

    quote_by_cid = {
        r.chunk_id: r.verbatim_quote
        for r in claim.all_receipts()
        if r.chunk_id and r.verbatim_quote
    }
    per_chunk_budget = max(400, max_total_chars // len(chunks))
    capped: list[ContextualChunk] = []
    for ch in chunks:
        raw = ch.raw_text or ""
        if len(raw) <= per_chunk_budget:
            capped.append(ch)
            continue
        q = re.sub(r"\s+", " ", (quote_by_cid.get(ch.chunk_id) or claim.primary_quote or "")).strip()
        tokens = [re.escape(t) for t in q.split(" ") if t] if len(q) >= 8 else []
        pattern = r"\s+".join(tokens)
        span = _find_quote_span_in_text(raw, q, pattern) if q else None
        if span is not None:
            excerpt = _window_around_span(raw, span, per_chunk_budget)
        else:
            cut = raw[:per_chunk_budget].rsplit(" ", 1)[0].strip() or raw[:per_chunk_budget]
            excerpt = f"{cut} …"
        capped.append(ch.model_copy(update={"raw_text": excerpt}))
    return capped


def extract_calibration_features(
    claim: AtomicClaim | dict[str, Any] | str,
    chunk_text: str | ContextualChunk | list[ContextualChunk],
    raw_llm_prob: float | None = None,
    nli_scorer: Callable[[str, str], tuple[float, float, float]] | None = None,
) -> np.ndarray:
    """Extract 7 offline calibration features with per-receipt NLI pooling and corroboration."""
    entries = _normalize_chunk_entries(chunk_text)
    receipt_quotes: dict[str, str] = {}

    if isinstance(claim, AtomicClaim):
        claim_text = claim.claim_text
        quote = claim.primary_quote or claim.claim_text
        hedging = claim.source_hedging
        default_prob = _HEDGING_PRIOR_PROB.get(hedging, 0.85)
        receipt_quotes = {
            r.chunk_id: r.verbatim_quote
            for r in claim.all_receipts()
            if r.chunk_id and r.verbatim_quote
        }
    elif isinstance(claim, dict):
        claim_text = str(claim.get("claim_text", ""))
        quote = str(claim.get("verbatim_quote") or claim_text)
        hedging = str(claim.get("source_hedging", "unspecified"))
        candidate_raw = claim.get("raw_llm_prob", claim.get("predicted_prob"))
        default_prob = (
            float(candidate_raw)
            if candidate_raw not in (None, "")
            else _HEDGING_PRIOR_PROB.get(hedging, 0.85)
        )
    else:
        claim_text = str(claim)
        quote = claim_text
        default_prob = 0.85

    resolved_raw_prob = float(np.clip(default_prob if raw_llm_prob is None else raw_llm_prob, 0.0, 1.0))
    hyp_norm = re.sub(r"\s+", " ", claim_text).strip()

    nli_scores: list[tuple[float, float, float]] = []
    fuzzy_scores: list[float] = []
    hedge_mismatches: list[float] = []

    for doc_i, cid_i, raw_i in entries:
        premise_norm = re.sub(r"\s+", " ", raw_i).strip()
        nli_scores.append(
            score_nli_cross_encoder(
                premise=premise_norm,
                hypothesis=hyp_norm,
                nli_scorer=nli_scorer,
            )
        )
        q_target = receipt_quotes.get(cid_i, quote)
        q_norm = re.sub(r"\s+", " ", q_target).strip()
        if premise_norm and q_norm:
            fuzzy_scores.append(float(fuzz.partial_ratio(q_norm.lower(), premise_norm.lower())) / 100.0)
        else:
            fuzzy_scores.append(0.0)
        hedge_mismatches.append(detect_hedging_mismatch(raw_i, claim_text))

    best_idx = int(np.argmax([ent for ent, _, _ in nli_scores]))
    nli_entailment = max(ent for ent, _, _ in nli_scores)
    nli_contradiction = max(con for _, con, _ in nli_scores)
    nli_neutral = nli_scores[best_idx][2]
    quote_fuzzy_score = max(fuzzy_scores) if fuzzy_scores else 0.0
    hedging_mismatch = max(hedge_mismatches) if hedge_mismatches else 0.0

    if isinstance(chunk_text, list) and len(entries) >= 2:
        supporting_docs = {
            doc_i or cid_i or f"chunk_{idx}"
            for idx, ((doc_i, cid_i, _), (ent_i, _, _)) in enumerate(zip(entries, nli_scores))
            if ent_i >= 0.60
        }
        corroborating_doc_norm = min(len(supporting_docs), 3) / 3.0
    else:
        corroborating_doc_norm = (1.0 / 3.0) if (nli_entailment >= 0.60 or quote_fuzzy_score >= 0.85) else 0.0

    return np.array(
        [
            float(np.clip(nli_entailment, 0.0, 1.0)),
            float(np.clip(nli_contradiction, 0.0, 1.0)),
            float(np.clip(nli_neutral, 0.0, 1.0)),
            resolved_raw_prob,
            float(np.clip(quote_fuzzy_score, 0.0, 1.0)),
            float(hedging_mismatch),
            float(np.clip(corroborating_doc_norm, 0.0, 1.0)),
        ],
        dtype=float,
    )


def score_zero_shot_nli_and_deterministic(
    features: np.ndarray,
    det_detail: DeterministicCheckDetail | None = None,
) -> tuple[VerdictLiteral, float, str]:
    """Sensible zero-shot default score combining NLI entailment, deterministic checks, and corroboration."""
    feat = np.asarray(features, dtype=float).ravel()
    if feat.size < 6:
        raise ValueError(f"Expected at least 6 calibration features, got {feat.size}.")
    entail, contra, _neutral, _raw_p, fuzzy_q, hedge_mis = feat[:6]
    corrob_norm = float(feat[6]) if feat.size >= 7 else (1.0 / 3.0)
    corrob_docs = int(round(float(np.clip(corrob_norm, 0.0, 1.0)) * 3.0))

    if det_detail is not None and not det_detail.deterministic_pass:
        capped = round(min(0.04, 0.1 * entail), 4)
        return "UNSUPPORTED", capped, f"Deterministic verification failed ({det_detail.notes})."

    corrob_boost = 0.05 * (corrob_docs - 1) if (corrob_docs >= 2 and hedge_mis < 0.5) else 0.0
    combined = float(
        np.clip(0.75 * entail + 0.25 * fuzzy_q - 0.35 * contra - 0.35 * hedge_mis + corrob_boost, 0.01, 0.99)
    )

    if hedge_mis >= 0.5:
        score = round(min(combined, 0.35), 4)
        return (
            "DISTORTED",
            score,
            f"Epistemic hedging mismatch detected (NLI entailment={entail:.2f}, fuzzy quote={fuzzy_q:.2f}).",
        )

    if combined < 0.50:
        verdict: VerdictLiteral = "DISTORTED" if contra > entail else "UNSUPPORTED"
        return (
            verdict,
            round(combined, 4),
            f"Insufficient zero-shot NLI/deterministic support (entail={entail:.2f}, contra={contra:.2f}, fuzzy={fuzzy_q:.2f}).",
        )

    corrob_note = f", corroborated across {corrob_docs} docs" if corrob_docs >= 2 else ""
    return (
        "SUPPORTED",
        round(combined, 4),
        f"Zero-shot NLI entailment ({entail:.2f}) and deterministic quote score ({fuzzy_q:.2f}{corrob_note}) support the claim.",
    )


class FrozenNLICrossEncoderValidator(BaseValidator):
    """Offline Stage 3 validator using frozen NLI Cross-Encoder + deterministic features."""

    def __init__(
        self,
        model_id: str = NLI_CROSS_ENCODER_MODEL_ID,
        nli_scorer: Callable[[str, str], tuple[float, float, float]] | None = None,
    ) -> None:
        self.model_id = model_id
        self.nli_scorer = nli_scorer
        # Refuse to run on the silent word-overlap stand-in unless it was asked for.
        self.nli_status = (
            "custom_scorer" if nli_scorer is not None else require_nli_model(model_id)
        )

    def _validate_against_chunks(
        self,
        chunks: ContextualChunk | list[ContextualChunk],
        claim: AtomicClaim,
        det_detail: DeterministicCheckDetail,
    ) -> ValidationResult:
        scorer = self.nli_scorer
        if scorer is None:
            scorer = lambda p, h: score_nli_cross_encoder(p, h, model_id=self.model_id)
        feats = extract_calibration_features(
            claim=claim,
            chunk_text=chunks,
            nli_scorer=scorer,
        )
        verdict, prob, rationale = score_zero_shot_nli_and_deterministic(
            features=feats,
            det_detail=det_detail,
        )
        return ValidationResult(
            claim_id=claim.claim_id,
            deterministic_pass=det_detail.deterministic_pass,
            verdict=verdict,
            calibrated_prob=prob,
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
        capped_chunks = _cap_chunks_for_validator(chunks, claim, max_total_chars=6000)
        return self._validate_against_chunks(capped_chunks, claim, det_detail)
