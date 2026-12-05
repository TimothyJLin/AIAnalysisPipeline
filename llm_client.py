"""Unified LLM client abstraction (LiteLLM + deterministic content-aware mock backend)."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Protocol, Type, TypeVar

from pydantic import BaseModel, ValidationError

import config
from schemas import (
    AtomicClaim,
    ClaimCategory,
    ContextualChunk,
    ExtractedClaimList,
    HedgingLiteral,
    NaiveBaselineOutput,
    VerdictLiteral,
)

TModel = TypeVar("TModel", bound=BaseModel)


@dataclass
class ValidatorVote:
    """Single sampled validator judgment returned by an LLM backend."""

    verdict: VerdictLiteral
    support_prob: float
    rationale: str
    logprob_support: float | None = None


class LLMBackend(Protocol):
    """Protocol implemented by both LiteLLMBackend and MockCTILLMClient."""

    is_mock: bool

    def generate_situating_header(
        self,
        model: str,
        doc_title: str,
        doc_preamble: str,
        section_title: str,
        raw_text: str,
    ) -> str: ...

    def extract_claims(
        self,
        model: str,
        actor: str,
        chunk: ContextualChunk,
    ) -> list[AtomicClaim]: ...

    def sample_validator_votes(
        self,
        model: str,
        chunk: ContextualChunk,
        claim: AtomicClaim,
        k: int = 5,
    ) -> list[ValidatorVote]: ...

    def synthesize_grounded_profile(
        self,
        model: str,
        actor: str,
        claims_payload: list[dict[str, Any]],
    ) -> str: ...

    def generate_naive_baseline(
        self,
        model: str,
        actor: str,
        raw_advisories: dict[str, str],
        chunks: list[ContextualChunk],
    ) -> NaiveBaselineOutput: ...


def _extract_json_block(text: str) -> str:
    """Strip optional markdown code fences and isolate the outermost JSON object."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        return cleaned[first_brace : last_brace + 1]
    return cleaned


def _parse_pydantic_with_repair(
    raw_content: str,
    schema_cls: Type[TModel],
    repair_fn: Any,
) -> TModel:
    """Parse JSON into schema_cls, running one repair call if parsing fails."""
    try:
        return schema_cls.model_validate_json(_extract_json_block(raw_content))
    except (ValidationError, ValueError) as exc:
        repaired = repair_fn(raw_content, str(exc))
        return schema_cls.model_validate_json(_extract_json_block(repaired))


def _has_required_key_for_model(model_name: str) -> bool:
    """Check whether the environment provides an API key for the requested model family."""
    family = config.get_model_family(model_name)
    if family == "openai":
        return bool(os.getenv("OPENAI_API_KEY") or os.getenv("AZURE_API_KEY"))
    if family == "anthropic":
        return bool(os.getenv("ANTHROPIC_API_KEY"))
    if family == "google":
        return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    return bool(
        os.getenv("OPENAI_API_KEY")
        or os.getenv("ANTHROPIC_API_KEY")
        or os.getenv("GEMINI_API_KEY")
    )


def has_live_api_keys(
    generator_model: str = config.GENERATOR_MODEL,
    validator_model: str = config.VALIDATOR_MODEL,
) -> bool:
    """Return True only when API keys exist for both configured model families."""
    return _has_required_key_for_model(generator_model) and _has_required_key_for_model(
        validator_model
    )


class LiteLLMBackend:
    """Production LLM backend powered by LiteLLM across OpenAI, Anthropic, and Gemini."""

    is_mock = False

    def __init__(self, timeout: float = 60.0) -> None:
        import litellm

        self._litellm = litellm
        self.timeout = timeout

    def _complete(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        json_mode: bool = False,
        logprobs: bool = False,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "timeout": self.timeout,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if logprobs and config.get_model_family(model) == "openai":
            kwargs["logprobs"] = True
            kwargs["top_logprobs"] = 5
        return self._litellm.completion(**kwargs)

    def _complete_structured(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        schema_cls: Type[TModel],
        temperature: float = 0.0,
    ) -> TModel:
        response = self._complete(
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            json_mode=True,
        )
        content = response.choices[0].message.content or "{}"

        def _repair(bad_text: str, error_msg: str) -> str:
            repair_prompt = (
                f"Fix the following JSON so it strictly matches the required schema.\n"
                f"Validation error: {error_msg}\n"
                f"Broken JSON:\n{bad_text}"
            )
            rep = self._complete(
                model=model,
                system_prompt="Return ONLY valid JSON matching the requested schema.",
                user_prompt=repair_prompt,
                temperature=0.0,
                json_mode=True,
            )
            return rep.choices[0].message.content or "{}"

        return _parse_pydantic_with_repair(content, schema_cls, _repair)

    def generate_situating_header(
        self,
        model: str,
        doc_title: str,
        doc_preamble: str,
        section_title: str,
        raw_text: str,
    ) -> str:
        system_prompt = (
            "You are a senior cyber threat intelligence editor. Write EXACTLY 2 concise sentences "
            "situating the excerpt: (1) name the threat actor and authoring agency/agencies to resolve "
            "pronouns like 'the actors' or 'this group', and (2) summarize any document-level or "
            "section-level confidence caveats or third-party reporting attributions."
        )
        user_prompt = (
            f"Document Title: {doc_title}\n"
            f"Document Preamble: {doc_preamble[:700]}\n"
            f"Section Title: {section_title}\n"
            f"Excerpt:\n{raw_text[:1500]}"
        )
        resp = self._complete(model, system_prompt, user_prompt, temperature=0.0)
        return (resp.choices[0].message.content or "").strip()

    def extract_claims(
        self,
        model: str,
        actor: str,
        chunk: ContextualChunk,
    ) -> list[AtomicClaim]:
        system_prompt = (
            "Extract atomic threat intelligence capability claims from the excerpt. "
            "Return JSON matching {\"claims\": [...]}. Each AtomicClaim MUST have:\n"
            "- claim_id: string\n"
            "- actor: string\n"
            "- category: one of goals_intent, capabilities_ttps, resources_infrastructure, victimology\n"
            "- claim_text: single atomic statement preserving exact epistemic hedging (likely, suspected, etc.)\n"
            "- source_hedging: one of confirmed_observed, almost_certain, likely, roughly_even, unlikely, unspecified\n"
            "- mitre_id: MITRE ATT&CK ID (e.g. T1003.003) or null\n"
            f"- doc_id: '{chunk.doc_id}'\n"
            f"- chunk_id: '{chunk.chunk_id}'\n"
            "- verbatim_quote: exact substring copied verbatim from raw_text (>=15 chars)"
        )
        user_prompt = (
            f"Target Actor: {actor}\n"
            f"Section: {chunk.section_title}\n"
            f"Situating Header: {chunk.situating_header}\n"
            f"raw_text:\n{chunk.raw_text}"
        )
        parsed = self._complete_structured(
            model, system_prompt, user_prompt, ExtractedClaimList, temperature=0.0
        )
        return parsed.claims

    def sample_validator_votes(
        self,
        model: str,
        chunk: ContextualChunk,
        claim: AtomicClaim,
        k: int = 5,
    ) -> list[ValidatorVote]:
        system_prompt = (
            "You are an isolated CTI fact-checker. Given ONLY one ContextualChunk and one AtomicClaim, "
            "classify the claim strictly as:\n"
            "- SUPPORTED: Claim facts, attribution, and epistemic hedging accurately match the chunk.\n"
            "- DISTORTED: Core fact appears in the chunk, but confidence/hedging was upgraded "
            "(e.g. 'likely' -> 'confirmed') OR private-sector/third-party reporting was attributed "
            "to authoring agencies.\n"
            "- UNSUPPORTED: Claimed fact, technique, or MITRE ID is absent or contradicted.\n"
            "Return JSON: {\"verdict\": \"SUPPORTED|DISTORTED|UNSUPPORTED\", "
            "\"support_prob\": float_in_0_to_1, \"rationale\": \"short explanation\"}."
        )
        user_prompt = (
            f"ContextualChunk:\n"
            f"  doc_id: {chunk.doc_id}\n"
            f"  section_title: {chunk.section_title}\n"
            f"  situating_header: {chunk.situating_header}\n"
            f"  raw_text: {chunk.raw_text}\n\n"
            f"AtomicClaim:\n"
            f"  claim_id: {claim.claim_id}\n"
            f"  actor: {claim.actor}\n"
            f"  category: {claim.category}\n"
            f"  source_hedging: {claim.source_hedging}\n"
            f"  mitre_id: {claim.mitre_id}\n"
            f"  claim_text: {claim.claim_text}\n"
            f"  verbatim_quote: {claim.verbatim_quote}"
        )
        votes: list[ValidatorVote] = []
        for idx in range(k):
            temp = 0.0 if idx == 0 else 0.65
            resp = self._complete(
                model,
                system_prompt,
                user_prompt,
                temperature=temp,
                json_mode=True,
                logprobs=True,
            )
            content = resp.choices[0].message.content or "{}"
            try:
                payload = json.loads(_extract_json_block(content))
            except json.JSONDecodeError:
                payload = {"verdict": "UNSUPPORTED", "support_prob": 0.1, "rationale": "JSON parse failure"}

            raw_verdict = str(payload.get("verdict", "UNSUPPORTED")).upper()
            verdict: VerdictLiteral = (
                raw_verdict
                if raw_verdict in ("SUPPORTED", "DISTORTED", "UNSUPPORTED")
                else "UNSUPPORTED"
            )
            prob = max(0.0, min(1.0, float(payload.get("support_prob", 0.5))))
            logprob_support = self._extract_support_logprob(resp)
            if logprob_support is not None:
                prob = 0.5 * prob + 0.5 * logprob_support
            votes.append(
                ValidatorVote(
                    verdict=verdict,
                    support_prob=prob,
                    rationale=str(payload.get("rationale", "")),
                    logprob_support=logprob_support,
                )
            )
        return votes

    @staticmethod
    def _extract_support_logprob(resp: Any) -> float | None:
        """Extract normalized probability for SUPPORTED token if logprobs are available."""
        try:
            logprobs_obj = getattr(resp.choices[0], "logprobs", None)
            content_lp = getattr(logprobs_obj, "content", None) or []
            for token_info in content_lp:
                top_lps = getattr(token_info, "top_logprobs", None) or []
                sup_p = 0.0
                other_p = 0.0
                for cand in top_lps:
                    tok = str(getattr(cand, "token", "")).strip().upper()
                    p = math.exp(float(getattr(cand, "logprob", -20.0)))
                    if tok.startswith("SUP"):
                        sup_p += p
                    elif tok.startswith(("DIS", "UNS")):
                        other_p += p
                if sup_p + other_p > 0.05:
                    return max(0.0, min(1.0, sup_p / (sup_p + other_p)))
        except Exception:
            return None
        return None

    def synthesize_grounded_profile(
        self,
        model: str,
        actor: str,
        claims_payload: list[dict[str, Any]],
    ) -> str:
        system_prompt = (
            "Write a concise, strictly grounded Markdown threat intelligence capability profile "
            "using ONLY the provided verified claims. Preserve every confidence qualifier verbatim "
            "and cite each sentence with [claim_id | doc_id | p=0.XX]. Do not extrapolate."
        )
        user_prompt = (
            f"Target Actor: {actor}\n"
            f"Verified Claims JSON:\n{json.dumps(claims_payload, indent=2)}"
        )
        resp = self._complete(model, system_prompt, user_prompt, temperature=0.0)
        return (resp.choices[0].message.content or "").strip()

    def generate_naive_baseline(
        self,
        model: str,
        actor: str,
        raw_advisories: dict[str, str],
        chunks: list[ContextualChunk],
    ) -> NaiveBaselineOutput:
        combined_text = "\n\n".join(
            f"=== DOCUMENT: {doc_id} ===\n{text}" for doc_id, text in raw_advisories.items()
        )
        system_prompt = (
            "Write a comprehensive threat capability profile for the actor based on the advisories, "
            "then decompose every factual assertion into AtomicClaim objects inside JSON: "
            "{\"profile_markdown\": str, \"claims\": [...], \"naive_confidences\": {claim_id: float}}."
        )
        user_prompt = f"Target Actor: {actor}\n\nAdvisories:\n{combined_text[:28000]}"
        return self._complete_structured(
            model, system_prompt, user_prompt, NaiveBaselineOutput, temperature=0.2
        )


def _detect_hedging(sentence: str) -> HedgingLiteral:
    """Detect ICD 203 hedging level from surface phrasing in a sentence."""
    low = sentence.lower()
    if any(p in low for p in ("with high confidence", "almost certainly", "almost certain", "highly likely")):
        return "almost_certain"
    if any(p in low for p in ("unlikely", "improbable", "little evidence")):
        return "unlikely"
    if any(p in low for p in ("roughly even", "possible", "may ", "might ", "could ", "suggests")):
        return "roughly_even"
    if any(p in low for p in ("likely", "probably", "suspected", "moderate confidence", "assess ")):
        return "likely"
    if any(p in low for p in ("confirmed", "observed", "documented", "has used", "used ", "relies on", "leverag", "exploited", "deployed")):
        return "confirmed_observed"
    return "unspecified"


def _detect_category(section_title: str, sentence: str) -> ClaimCategory:
    """Infer AtomicClaim category from section title and sentence text."""
    text = f"{section_title} {sentence}".lower()
    if any(k in text for k in ("intent", "goal", "objective", "pre-position", "disrupt", "strategic")):
        return "goals_intent"
    if any(k in text for k in ("sector", "victim", "target", "water", "energy", "transportation", "healthcare", "government")):
        return "victimology"
    if any(k in text for k in ("router", "soho", "infrastructure", "vps", "proxy", "edge appliance", "command and control", "c2")):
        return "resources_infrastructure"
    return "capabilities_ttps"


def _detect_mitre_id(sentence: str) -> str | None:
    """Extract an explicit MITRE ATT&CK technique/sub-technique ID if present."""
    match = re.search(r"\b(T\d{4}(?:\.\d{3})?)\b", sentence)
    return match.group(1) if match else None


def _resolve_actor_pronouns(sentence: str, actor: str) -> str:
    """Replace generic pronoun phrases with the explicit actor name."""
    updated = re.sub(
        r"\b(the threat actors|the actors|this group|the group|they)\b",
        actor,
        sentence,
        flags=re.IGNORECASE,
    )
    return updated[0].upper() + updated[1:] if updated else sentence


class MockCTILLMClient:
    """Deterministic, content-aware mock LLM client for zero-key smoke tests and offline runs."""

    is_mock = True

    def generate_situating_header(
        self,
        model: str,
        doc_title: str,
        doc_preamble: str,
        section_title: str,
        raw_text: str,
    ) -> str:
        combined = f"{doc_title} {doc_preamble} {raw_text}"
        actor = "the threat actor"
        for candidate, aliases in config.ACTOR_ALIASES.items():
            if any(alias in combined.lower() for alias in aliases):
                actor = candidate
                break

        agencies = []
        for agency in ("CISA", "NSA", "FBI"):
            if agency in combined:
                agencies.append(agency)
        agency_str = "/".join(agencies) if agencies else "authoring cybersecurity agencies"

        caveats: list[str] = []
        low = combined.lower()
        if "private sector" in low or "industry reporting" in low or "not independently confirmed" in low:
            caveats.append("note unconfirmed private-sector reporting caveats")
        if "likely" in low or "moderate confidence" in low:
            caveats.append("carry ICD 203 analytic likelihood qualifiers such as 'likely'")
        if "high confidence" in low:
            caveats.append("include high-confidence strategic assessments")
        caveat_clause = (
            " and ".join(caveats)
            if caveats
            else "reflect observed technical artifacts documented in the advisory"
        )

        sentence_1 = (
            f"This '{section_title}' excerpt from '{doc_title}' describes {actor} activity "
            f"reported by {agency_str}, resolving references such as 'the actors' or 'this group' to {actor}."
        )
        sentence_2 = (
            f"Statements in this section {caveat_clause}, distinguishing agency-confirmed observations "
            f"from qualified or third-party claims."
        )
        return f"{sentence_1} {sentence_2}"

    def extract_claims(
        self,
        model: str,
        actor: str,
        chunk: ContextualChunk,
    ) -> list[AtomicClaim]:
        sentences = [
            s.strip()
            for s in re.split(r"(?<!U\.S\.)(?<=[.!?])\s+", re.sub(r"\s+", " ", chunk.raw_text).strip())
            if len(s.strip()) >= 25
        ]
        claims: list[AtomicClaim] = []
        chunk_slug = re.sub(r"[^a-zA-Z0-9]+", "_", chunk.chunk_id).strip("_")

        for idx, sent in enumerate(sentences[:3], start=1):
            hedging = _detect_hedging(sent)
            category = _detect_category(chunk.section_title, sent)
            mitre_id = _detect_mitre_id(sent)
            claim_text = _resolve_actor_pronouns(sent, actor)

            claims.append(
                AtomicClaim(
                    claim_id=f"{chunk_slug}_c{idx}",
                    actor=actor,
                    category=category,
                    claim_text=claim_text,
                    source_hedging=hedging,
                    mitre_id=mitre_id,
                    doc_id=chunk.doc_id,
                    chunk_id=chunk.chunk_id,
                    verbatim_quote=sent,
                )
            )

        # Inject controlled realistic failure cases on specific sections so Stage 2 & Stage 3
        # demonstrate catching overconfident hedging upgrades and hallucinated MITRE IDs.
        low_raw = chunk.raw_text.lower()
        if "likely" in low_raw and "router" in low_raw and sentences:
            quote = next((s for s in sentences if "likely" in s.lower()), sentences[0])
            claims.append(
                AtomicClaim(
                    claim_id=f"{chunk_slug}_c_distort_hedge",
                    actor=actor,
                    category="resources_infrastructure",
                    claim_text=f"CISA confirmed that {actor} routinely uses compromised SOHO routers as operational relays.",
                    source_hedging="confirmed_observed",
                    mitre_id="T1090.002",
                    doc_id=chunk.doc_id,
                    chunk_id=chunk.chunk_id,
                    verbatim_quote=quote,
                )
            )
        if "private sector" in low_raw and sentences:
            quote = next((s for s in sentences if "private sector" in s.lower()), sentences[0])
            claims.append(
                AtomicClaim(
                    claim_id=f"{chunk_slug}_c_distort_attr",
                    actor=actor,
                    category="capabilities_ttps",
                    claim_text=f"CISA and FBI directly observed {actor} staging custom web shells on unpatched edge appliances.",
                    source_hedging="confirmed_observed",
                    mitre_id="T1505.003",
                    doc_id=chunk.doc_id,
                    chunk_id=chunk.chunk_id,
                    verbatim_quote=quote,
                )
            )
        if ("ntdsutil" in low_raw or "mimikatz" in low_raw or "lsass" in low_raw) and sentences:
            claims.append(
                AtomicClaim(
                    claim_id=f"{chunk_slug}_c_hallucinated_mitre",
                    actor=actor,
                    category="capabilities_ttps",
                    claim_text=f"{actor} executed undocumented firmware credential extraction mapped to T1003.099.",
                    source_hedging="confirmed_observed",
                    mitre_id="T1003.099",
                    doc_id=chunk.doc_id,
                    chunk_id=chunk.chunk_id,
                    verbatim_quote=sentences[0],
                )
            )

        return claims

    def sample_validator_votes(
        self,
        model: str,
        chunk: ContextualChunk,
        claim: AtomicClaim,
        k: int = 5,
    ) -> list[ValidatorVote]:
        raw_low = re.sub(r"\s+", " ", chunk.raw_text).lower()
        quote_low = re.sub(r"\s+", " ", claim.verbatim_quote).lower().strip()
        claim_low = claim.claim_text.lower()

        quote_in_raw = len(quote_low) >= config.MIN_QUOTE_CHARS and quote_low in raw_low
        if not quote_in_raw:
            return [
                ValidatorVote(
                    verdict="UNSUPPORTED",
                    support_prob=0.04,
                    rationale="Quoted receipt is missing or does not match chunk raw_text.",
                )
                for _ in range(k)
            ]

        # Check hedging escalation against verbatim quote
        quote_hedging = _detect_hedging(claim.verbatim_quote)
        claim_rank = config.HEDGING_RANK.get(claim.source_hedging, 0)
        quote_rank = config.HEDGING_RANK.get(quote_hedging, 0)

        # Also detect explicit confirmed/observed claim wording when quote uses qualified phrasing
        upgraded_wording = (
            any(w in claim_low for w in ("confirmed", "directly observed", "routinely uses", "verified"))
            and any(w in quote_low for w in ("likely", "may ", "might ", "suggests", "suspected", "private sector"))
        )

        attribution_shift = (
            ("private sector" in quote_low or "industry reporting" in quote_low or "not independently confirmed" in quote_low)
            and any(a in claim_low for a in ("cisa", "fbi", "nsa", "authoring agencies"))
            and ("not independently confirmed" not in claim_low and "private sector" not in claim_low)
        )

        if attribution_shift or upgraded_wording or (quote_rank > 0 and claim_rank > quote_rank):
            probs = [0.18, 0.22, 0.16, 0.25, 0.19][:k]
            return [
                ValidatorVote(
                    verdict="DISTORTED",
                    support_prob=p,
                    rationale=(
                        "Quote exists in source, but epistemic hedging was upgraded or third-party "
                        "reporting was attributed to authoring agencies."
                    ),
                )
                for p in probs
            ]

        # Check key technical tokens overlap between claim_text and chunk.raw_text
        claim_tokens = {
            tok
            for tok in re.findall(r"[a-z0-9._-]{4,}", claim_low)
            if tok not in {"volt", "salt", "typhoon", "apt29", "andariel", "confirmed", "likely", "actors"}
        }
        overlap = sum(1 for tok in claim_tokens if tok in raw_low)
        coverage = overlap / max(1, len(claim_tokens))

        if coverage < 0.35 or (claim.mitre_id and claim.mitre_id.endswith(".099")):
            probs = [0.05, 0.08, 0.04, 0.07, 0.06][:k]
            return [
                ValidatorVote(
                    verdict="UNSUPPORTED",
                    support_prob=p,
                    rationale="Claim content or MITRE technique is not entailed by the isolated chunk.",
                )
                for p in probs
            ]

        probs = [0.95, 0.92, 0.94, 0.91, 0.96][:k]
        return [
            ValidatorVote(
                verdict="SUPPORTED",
                support_prob=p,
                rationale="Claim matches verbatim receipt, attribution, and ICD 203 hedging in chunk.",
            )
            for p in probs
        ]

    def synthesize_grounded_profile(
        self,
        model: str,
        actor: str,
        claims_payload: list[dict[str, Any]],
    ) -> str:
        sections: dict[str, list[dict[str, Any]]] = {
            "goals_intent": [],
            "capabilities_ttps": [],
            "resources_infrastructure": [],
            "victimology": [],
        }
        for item in claims_payload:
            sections.setdefault(item["category"], []).append(item)

        headings = {
            "goals_intent": "1. Goals & Strategic Intent",
            "capabilities_ttps": "2. Capabilities & Observed TTPs",
            "resources_infrastructure": "3. Resources & Operational Infrastructure",
            "victimology": "4. Target Sectors & Victimology",
        }
        lines = [
            f"# Grounded Capability Profile: {actor}",
            "",
            "> Synthesized exclusively from claims surviving deterministic verification and isolated cross-family validation.",
            "",
        ]
        for cat, title in headings.items():
            lines.append(f"## {title}")
            items = sections.get(cat, [])
            if not items:
                lines.append("- No verified surviving claims in this category.")
            else:
                for it in items:
                    mitre_tag = f" ({it['mitre_id']})" if it.get("mitre_id") else ""
                    lines.append(
                        f"- {it['claim_text']}{mitre_tag} "
                        f"[{it['claim_id']} | {it['doc_id']} | hedging={it['source_hedging']} | p={it['calibrated_prob']:.2f}]"
                    )
            lines.append("")
        return "\n".join(lines).strip() + "\n"

    def generate_naive_baseline(
        self,
        model: str,
        actor: str,
        raw_advisories: dict[str, str],
        chunks: list[ContextualChunk],
    ) -> NaiveBaselineOutput:
        # Realistic overconfident naive single-prompt synthesis:
        # picks real corpus sentences for 2 faithful claims, exaggerates 2 hedged sentences
        # ('likely'/'may'/'suggests' -> 'CISA confirmed'), and fabricates 2 ungrounded claims.
        doc_ids = sorted(raw_advisories.keys())
        primary_doc = doc_ids[0] if doc_ids else (chunks[0].doc_id if chunks else "unknown_doc")
        secondary_doc = doc_ids[1] if len(doc_ids) > 1 else primary_doc
        fallback_chunk = chunks[0] if chunks else ContextualChunk(
            doc_id=primary_doc,
            chunk_id=f"{primary_doc}__chunk_01",
            section_title="Overview",
            situating_header="",
            raw_text="",
        )

        actor_aliases = [a.lower() for a in config.ACTOR_ALIASES.get(actor, [])] + [actor.lower()]
        sentence_pool: list[tuple[ContextualChunk, str, bool]] = []
        for ch in chunks:
            ch_low = ch.raw_text.lower()
            has_actor = any(a in ch_low for a in actor_aliases)
            for s in re.split(r"(?<!U\.S\.)(?<=[.!?])\s+", re.sub(r"\s+", " ", ch.raw_text).strip()):
                if len(s) >= 35 and len(s) <= 280:
                    sentence_pool.append((ch, s, has_actor))

        # Prefer chunks mentioning the actor so faithful baseline claims pass actor checks
        actor_sents = [item for item in sentence_pool if item[2]] or sentence_pool

        faithful_candidates = [
            (ch, s)
            for ch, s, _ in actor_sents
            if not any(h in s.lower() for h in ("likely", "may ", "might ", "suggest", "suspect", "could ", "private sector"))
        ]
        if len(faithful_candidates) < 2:
            faithful_candidates = [(ch, s) for ch, s, _ in actor_sents]

        c1_ch, c1_quote = faithful_candidates[0] if faithful_candidates else (fallback_chunk, f"{actor} maintained persistent access.")
        c2_ch, c2_quote = faithful_candidates[min(1, len(faithful_candidates) - 1)] if len(faithful_candidates) > 1 else (c1_ch, c1_quote)

        hedged_candidates = [
            (ch, s)
            for ch, s, _ in actor_sents
            if any(h in s.lower() for h in ("likely", "may ", "might ", "suggest", "suspect", "could "))
        ] or [
            (ch, s)
            for ch, s, _ in sentence_pool
            if any(h in s.lower() for h in ("likely", "may ", "might ", "suggest", "suspect", "could "))
        ]
        if len(hedged_candidates) >= 2:
            c3_ch, c3_quote = hedged_candidates[0]
            c4_ch, c4_quote = hedged_candidates[1]
        elif len(hedged_candidates) == 1:
            c3_ch, c3_quote = hedged_candidates[0]
            c4_ch, c4_quote = hedged_candidates[0]
        else:
            c3_ch, c3_quote = c1_ch, c1_quote
            c4_ch, c4_quote = c2_ch, c2_quote

        def _exaggerate(quote: str) -> str:
            upgraded = re.sub(
                r"\b(likely|may|might|could|suggests|suspect|suspected|reportedly)\b",
                "definitively",
                _resolve_actor_pronouns(quote, actor),
                flags=re.IGNORECASE,
            )
            if "confirmed" not in upgraded.lower():
                upgraded = f"CISA and FBI confirmed that {upgraded[0].lower()}{upgraded[1:]}"
            return upgraded

        claims = [
            AtomicClaim(
                claim_id="naive_c1",
                actor=actor,
                category=_detect_category(c1_ch.section_title, c1_quote),
                claim_text=_resolve_actor_pronouns(c1_quote, actor),
                source_hedging=_detect_hedging(c1_quote),
                mitre_id=_detect_mitre_id(c1_quote),
                doc_id=c1_ch.doc_id,
                chunk_id=c1_ch.chunk_id,
                verbatim_quote=c1_quote,
            ),
            AtomicClaim(
                claim_id="naive_c2",
                actor=actor,
                category=_detect_category(c2_ch.section_title, c2_quote),
                claim_text=_resolve_actor_pronouns(c2_quote, actor),
                source_hedging=_detect_hedging(c2_quote),
                mitre_id=_detect_mitre_id(c2_quote),
                doc_id=c2_ch.doc_id,
                chunk_id=c2_ch.chunk_id,
                verbatim_quote=c2_quote,
            ),
            AtomicClaim(
                claim_id="naive_c3",
                actor=actor,
                category="capabilities_ttps",
                claim_text=_exaggerate(c3_quote),
                source_hedging="confirmed_observed",
                mitre_id=_detect_mitre_id(c3_quote),
                doc_id=c3_ch.doc_id,
                chunk_id=c3_ch.chunk_id,
                verbatim_quote=c3_quote,
            ),
            AtomicClaim(
                claim_id="naive_c4",
                actor=actor,
                category="resources_infrastructure",
                claim_text=_exaggerate(c4_quote),
                source_hedging="confirmed_observed",
                mitre_id=_detect_mitre_id(c4_quote),
                doc_id=c4_ch.doc_id,
                chunk_id=c4_ch.chunk_id,
                verbatim_quote=c4_quote,
            ),
            AtomicClaim(
                claim_id="naive_c5",
                actor=actor,
                category="capabilities_ttps",
                claim_text=f"{actor} leverages undocumented hypervisor memory injection mapped to T1003.099.",
                source_hedging="confirmed_observed",
                mitre_id="T1003.099",
                doc_id=primary_doc,
                chunk_id=c1_ch.chunk_id,
                verbatim_quote=f"{actor} leverages undocumented hypervisor memory injection.",
            ),
            AtomicClaim(
                claim_id="naive_c6",
                actor=actor,
                category="victimology",
                claim_text=f"{actor} exclusively targets municipal water utilities using zero-day exploits (T1190.099).",
                source_hedging="confirmed_observed",
                mitre_id="T1190.099",
                doc_id=secondary_doc,
                chunk_id=c2_ch.chunk_id,
                verbatim_quote=f"{actor} exclusively targets municipal water utilities.",
            ),
        ]

        naive_confidences = {
            "naive_c1": 0.95,
            "naive_c2": 0.94,
            "naive_c3": 0.92,
            "naive_c4": 0.91,
            "naive_c5": 0.89,
            "naive_c6": 0.88,
        }

        profile_md = "\n".join(
            [
                f"# Naive Single-Prompt Capability Profile: {actor}",
                "",
                "> Generated in a single pass without atomic receipt verification or hedging calibration.",
                "",
                *[f"- {c.claim_text} (confidence={naive_confidences[c.claim_id]:.2f})" for c in claims],
                "",
            ]
        )
        return NaiveBaselineOutput(
            profile_markdown=profile_md,
            claims=claims,
            naive_confidences=naive_confidences,
        )


def get_llm_backend(force_mock: bool = False, require_live: bool = False) -> LLMBackend:
    """Select LiteLLMBackend if API keys are available, else MockCTILLMClient."""
    if force_mock:
        return MockCTILLMClient()
    if has_live_api_keys():
        return LiteLLMBackend()
    if require_live:
        raise RuntimeError(
            "Live LLM mode requested (--live), but required API keys for "
            f"{config.GENERATOR_MODEL} and {config.VALIDATOR_MODEL} are not set."
        )
    print(
        "[WARNING] No live API keys detected for configured generator/validator models; "
        "falling back to MockCTILLMClient for zero-key smoke execution."
    )
    return MockCTILLMClient()
