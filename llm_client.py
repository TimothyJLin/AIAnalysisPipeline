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
    ConsolidatedClaimPayload,
    ContextualChunk,
    ExtractedClaimList,
    HedgingLiteral,
    NaiveBaselineOutput,
    SourceAttribution,
    SourceReceipt,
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

    def consolidate_cluster(
        self,
        model: str,
        actor: str,
        category: ClaimCategory,
        mitre_id: str | None,
        cluster_claims: list[AtomicClaim],
        merged_receipts: list[SourceReceipt],
    ) -> tuple[str, HedgingLiteral]: ...

    def sample_validator_votes(
        self,
        model: str,
        chunks: ContextualChunk | list[ContextualChunk],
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


# Human-verified manifest facts about each source document, shown to the checker (see
# set_document_context). Keyed by doc_id.
_DOC_CONTEXT: dict[str, str] = {}


def set_document_context(doc_meta: dict[str, dict[str, str]]) -> None:
    """Register one line per document from the corpus manifest (publisher, names used, attribution).

    Lets the checker know that a Talos chunk saying only "the threat actor" comes from a report about
    Salt Typhoon, while keeping contested vendor names (Earth Estries etc.) explicitly unlinked.
    """
    _DOC_CONTEXT.clear()
    for doc_id, m in doc_meta.items():
        pub = m.get("publisher", "").strip() or "unknown publisher"
        names = m.get("names_used", "").strip() or "unnamed"
        attr = m.get("attribution", "").strip().lower()
        if attr == "explicit":
            line = f"{pub} report; the document as a whole is about the group it names: {names}."
        elif attr == "contextual":
            line = f"{pub} publication about {names}; it does not name a specific group."
        elif attr == "contested":
            line = (
                f"{pub} report on {names} (the vendor's own name for the group; whether it is the "
                "same group as the target actor is disputed)."
            )
        else:
            line = f"{pub} report."
        _DOC_CONTEXT[doc_id] = line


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


def _normalize_chunks_arg(
    chunks: ContextualChunk | list[ContextualChunk],
) -> list[ContextualChunk]:
    return chunks if isinstance(chunks, list) else [chunks]


class LiteLLMBackend:
    """Production LLM backend powered by LiteLLM across OpenAI, Anthropic, and Gemini."""

    is_mock = False

    def __init__(self, timeout: float = 300.0) -> None:
        import litellm

        # Newer models (e.g. claude-sonnet-5-5, GPT-5.x reasoning tiers) reject non-default
        # sampling params such as temperature=0. Drop unsupported params instead of failing;
        # those calls then run at the provider's default temperature (record this in the paper).
        litellm.drop_params = True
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
            # Retry transient rate-limit / overload errors instead of crashing a long run.
            "num_retries": 3,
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
            "You are extracting analytical threat-actor capability claims (NOT sentence stenography). "
            "Apply these 4 strict rules:\n"
            "1. Return {\"claims\": []} whenever the excerpt is primarily agency headers, disclaimers, "
            "definitions, defensive mitigations/patching/hunting guidance (unless a sentence states an "
            "active actor capability/evasion or evidence gap), raw IoC tables, or about OTHER actors.\n"
            "2. Hard cap of 0 to 3 capability claims per chunk. Synthesize related sentences within the "
            "chunk into ONE durable capability claim instead of extracting every sentence.\n"
            "3. Every claim_text MUST state a durable capability, tradecraft pattern, infrastructure "
            "resource, strategic objective, target scope, or explicit capability limitation/gap of the "
            "target actor.\n"
            "4. Preserve exact ICD 203 hedging and source attribution.\n"
            "5. Keep each claim_text to one capability in at most ~40 words, stated no more certainly "
            "than the source.\n"
            "6. Do not skip the three categories analysts most often miss. Illustrative patterns (the "
            "wording is generic; take the content only from raw_text):\n"
            "   - strategic_intent: a source sentence on WHY the actor operates or what the access serves, "
            "e.g. 'the stolen data could let intelligence services track targets' communications' -> "
            "claim: '<actor>'s access to telecom data could support intelligence collection on targets' "
            "communications' (hedging roughly_even).\n"
            "   - victimology_targeting: WHO or WHAT is targeted (sectors, countries, device types, "
            "specific roles), e.g. 'the actors targeted backbone routers of major telecommunications "
            "providers' -> claim: '<actor> targets backbone routers of major telecommunications "
            "providers' (confirmed_observed).\n"
            "   - evidence_gaps_constraints: what the source says is NOT known, NOT observed or limited, "
            "e.g. 'initial access vectors remain unknown in most cases' -> claim: 'Initial access "
            "vectors for <actor> intrusions remain unknown in most cases' (unspecified). A stated gap is "
            "a valid claim even inside defensive-guidance text.\n"
            "7. Name the group exactly as raw_text names it. If the passage says 'Earth Estries', "
            "'GhostEmperor', 'FamousSparrow' or 'RedMike', write that name in claim_text; never write "
            "'Earth Estries (Salt Typhoon)' or swap in the target actor's name unless raw_text itself "
            "makes that link. Still set the actor field to the Target Actor string exactly (it is used "
            "for the code check); attribution labels are added later.\n\n"
            "Return JSON matching {\"claims\": [...]}. Each claim MUST have:\n"
            "- claim_id: string\n"
            "- actor: string\n"
            "- category: one of strategic_intent, initial_access_exploitation, "
            "operational_tradecraft_ttps, infrastructure_resources, victimology_targeting, "
            "evidence_gaps_constraints\n"
            "- claim_text: analytical capability statement preserving exact hedging\n"
            "- source_hedging: one of confirmed_observed, almost_certain, likely, roughly_even, unlikely, unspecified\n"
            "- mitre_id: MITRE ATT&CK ID (e.g. T1003.003) or null\n"
            "- receipts: list of SourceReceipt dicts [{\"doc_id\": ..., \"chunk_id\": ..., "
            "\"verbatim_quote\": exact substring >=15 chars from raw_text, "
            "\"source_attribution\": one of authoring_agency_confirmed, industry_partner_reported, analytic_judgment, unspecified}]"
        )
        user_prompt = (
            f"Target Actor: {actor}\n"
            f"doc_id: {chunk.doc_id}\n"
            f"chunk_id: {chunk.chunk_id}\n"
            f"Section: {chunk.section_title}\n"
            f"Situating Header: {chunk.situating_header}\n"
            f"raw_text:\n{chunk.raw_text}"
        )
        parsed = self._complete_structured(
            model, system_prompt, user_prompt, ExtractedClaimList, temperature=0.0
        )
        return parsed.claims[: config.MAX_CLAIMS_PER_CHUNK]

    def consolidate_cluster(
        self,
        model: str,
        actor: str,
        category: ClaimCategory,
        mitre_id: str | None,
        cluster_claims: list[AtomicClaim],
        merged_receipts: list[SourceReceipt],
    ) -> tuple[str, HedgingLiteral]:
        system_prompt = (
            "Consolidate overlapping chunk-level claims about the same actor capability into ONE "
            "concise, dossier-grade analytical capability statement. Rules:\n"
            "1. Answer WHAT capability, resource, intent, target scope, or constraint the actor has.\n"
            "2. EPISTEMIC CONFLICT PRESERVATION: If some claims say 'likely' or 'industry_partner_reported' "
            "while others say 'confirmed_observed', DO NOT silently pick unhedged 'confirmed'—reflect the "
            "corroboration and epistemic nuance explicitly in claim_text and choose the conservative verified hedging.\n"
            "3. Never invent facts, numbers, targets, or scope ('routinely across all') not in the receipts.\n"
            "Return JSON: {\"claim_text\": str, \"source_hedging\": one of confirmed_observed|almost_certain|likely|roughly_even|unlikely|unspecified}."
        )
        claims_summary = [
            {
                "claim_text": c.claim_text,
                "source_hedging": c.source_hedging,
                "receipts": [r.model_dump() for r in c.all_receipts()],
            }
            for c in cluster_claims
        ]
        user_prompt = (
            f"Actor: {actor}\n"
            f"Category: {category}\n"
            f"MITRE ID: {mitre_id}\n"
            f"Top Merged Receipts:\n{json.dumps([r.model_dump() for r in merged_receipts], indent=2)}\n\n"
            f"Cluster Claims to Merge:\n{json.dumps(claims_summary, indent=2)}"
        )
        parsed = self._complete_structured(
            model, system_prompt, user_prompt, ConsolidatedClaimPayload, temperature=0.0
        )
        return parsed.claim_text, parsed.source_hedging

    def sample_validator_votes(
        self,
        model: str,
        chunks: ContextualChunk | list[ContextualChunk],
        claim: AtomicClaim,
        k: int = 5,
    ) -> list[ValidatorVote]:
        chunk_list = _normalize_chunks_arg(chunks)
        system_prompt = (
            "You are an isolated CTI fact-checker. Given ONLY the cited ContextualChunk(s) and ONE "
            "AtomicClaim, verify:\n"
            "1. Do the cited chunks genuinely entail every factual part of claim_text?\n"
            "2. Did extraction or consolidation exaggerate scope (e.g., turning 'in one compromise' "
            "into 'routinely across all victims'), upgrade epistemic hedging ('likely' -> 'confirmed'), "
            "or attribute industry-partner reporting to authoring agencies?\n\n"
            "Classify strictly as:\n"
            "- SUPPORTED: Entailed by cited chunks with accurate scope, attribution, and hedging.\n"
            "- DISTORTED: Core fact is in the chunks, but scope was exaggerated, hedging was upgraded, "
            "or third-party reporting was attributed to authoring agencies.\n"
            "- UNSUPPORTED: Claimed fact, technique, or MITRE ID is absent or contradicted.\n"
            "document_context is human-verified: it says which group the WHOLE document is about. If a "
            "chunk only says 'the threat actor' and document_context says the document is about the target "
            "actor, that counts as naming it. It never makes a disputed vendor name equal the target actor.\n"
            "The 'actor' field is just the investigation's target. Judge claim_text against the chunks: "
            "a claim that names the group the way the chunk does (e.g. a vendor's name for it) is fine, "
            "but a claim_text that equates two group names the chunk does not link is DISTORTED.\n"
            "Return JSON: {\"verdict\": \"SUPPORTED|DISTORTED|UNSUPPORTED\", "
            "\"support_prob\": float_in_0_to_1, \"rationale\": \"short explanation\"}."
        )
        chunks_block = "\n\n".join(
            f"[Receipt {idx} -> {ch.doc_id}, {ch.chunk_id}]\n"
            f"  doc_id: {ch.doc_id}\n"
            f"  document_context: {_DOC_CONTEXT.get(ch.doc_id, 'not available')}\n"
            f"  chunk_id: {ch.chunk_id}\n"
            f"  section_title: {ch.section_title}\n"
            f"  situating_header: {ch.situating_header}\n"
            f"  raw_text: {ch.raw_text}"
            for idx, ch in enumerate(chunk_list, start=1)
        )
        receipts_block = json.dumps([r.model_dump() for r in claim.all_receipts()], indent=2)
        user_prompt = (
            f"{chunks_block}\n\n"
            f"[AtomicClaim]\n"
            f"  claim_id: {claim.claim_id}\n"
            f"  actor: {claim.actor}\n"
            f"  category: {claim.category}\n"
            f"  source_hedging: {claim.source_hedging}\n"
            f"  mitre_id: {claim.mitre_id}\n"
            f"  claim_text: {claim.claim_text}\n"
            f"  receipts: {receipts_block}"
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
        """P(SUPPORTED) from token logprobs at the position where the verdict VALUE starts.

        The old version scanned every token from the start and stopped at the first one that looked
        like SUP/DIS/UNS. Because "UNSUPPORTED" is often split into "UN" + "SUPPORTED", the "UN"
        alternative was not counted as UNSUPPORTED and the next token ("SUPPORTED") was read as a
        SUPPORTED vote, inflating support for rejected claims. Now: find the token right after
        "verdict": " and map each alternative onto the label it begins (UN... -> UNSUPPORTED).
        Returns None (caller falls back to the stated support_prob) if that position is not found.
        """
        labels = ("SUPPORTED", "DISTORTED", "UNSUPPORTED")
        try:
            logprobs_obj = getattr(resp.choices[0], "logprobs", None)
            content_lp = list(getattr(logprobs_obj, "content", None) or [])
            if not content_lp:
                return None
            texts = [str(getattr(t, "token", "")) for t in content_lp]
            key_re = re.compile(r'"verdict"\s*:\s*"?\s*$')
            start = None
            prefix = ""
            for i, tok in enumerate(texts):
                if key_re.search(prefix):
                    # Skip tokens that are only the opening quote / whitespace.
                    j = i
                    while j < len(texts) and texts[j].strip().strip('"') == "":
                        j += 1
                    start = j
                    break
                prefix += tok
            if start is None or start >= len(content_lp):
                return None

            mass = {lab: 0.0 for lab in labels}
            for cand in getattr(content_lp[start], "top_logprobs", None) or []:
                tok = str(getattr(cand, "token", "")).strip().strip('"').upper()
                if not tok:
                    continue
                matches = [lab for lab in labels if lab.startswith(tok)]
                if len(matches) == 1:
                    mass[matches[0]] += math.exp(float(getattr(cand, "logprob", -20.0)))
            total = sum(mass.values())
            if total < 0.05:
                return None
            return max(0.0, min(1.0, mass["SUPPORTED"] / total))
        except Exception:
            return None

    def synthesize_grounded_profile(
        self,
        model: str,
        actor: str,
        claims_payload: list[dict[str, Any]],
    ) -> str:
        system_prompt = (
            "Write a structured, executive-ready Markdown Threat Actor Capability Assessment "
            "using ONLY the provided verified claims. Organize into these EXACT 5 sections:\n"
            "## 1. Strategic Intent\n"
            "## 2. Initial Access & Exploitation\n"
            "## 3. Operational Tradecraft & LOTL TTPs\n"
            "## 4. Infrastructure & Operational Capacity Tier (RAND OC1–OC5)\n"
            "## 5. Explicit Evidence Gaps & Unobserved Capabilities\n\n"
            "Preserve every epistemic qualifier verbatim and cite [doc_id, chunk_id] inline for every claim. "
            "In Section 4, assign a grounded RAND Operational Capacity tier (OC1–OC5) justified strictly by the "
            "verified claims. Do not extrapolate beyond the verified claims.\n"
            "Some claims carry an 'attribution_label' (e.g. 'Reported by Trend Micro under the name "
            "Earth Estries'). Those sources do not themselves call the group the target actor, so never "
            "state such a claim flatly about the target actor: write it with its label, e.g. 'Trend Micro, "
            "tracking the activity as Earth Estries, reports that ...', in the same sentence as its citation.\n"
            "Every sentence that states a fact or judgment must end with its [doc_id, chunk_id] citation(s)."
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
            f"[doc_id: {doc_id}]\n=== DOCUMENT: {doc_id} ===\n{text}" for doc_id, text in raw_advisories.items()
        )
        system_prompt = (
            "Write a structured 5-section Threat Actor Capability Assessment (~25-40 claims) with "
            "citations covering: (1) Strategic Intent, (2) Initial Access & Exploitation, "
            "(3) Operational Tradecraft & LOTL TTPs, (4) Infrastructure & Operational Capacity Tier "
            "(RAND OC1-OC5), and (5) Explicit Evidence Gaps & Unobserved Capabilities.\n"
            "Return JSON: {\"profile_markdown\": str, \"claims\": [...], "
            "\"naive_confidences\": {claim_id: float between 0 and 1}}.\n"
            "Each item in claims MUST have exactly these fields (same vocabulary as the pipeline's "
            "extractor, so both arms are graded on equal terms):\n"
            "- claim_id: string, unique (e.g. naive_c1)\n"
            "- actor: string\n"
            "- category: one of strategic_intent, initial_access_exploitation, "
            "operational_tradecraft_ttps, infrastructure_resources, victimology_targeting, "
            "evidence_gaps_constraints\n"
            "- claim_text: the claim as stated in your assessment\n"
            "- source_hedging: one of confirmed_observed, almost_certain, likely, roughly_even, unlikely, unspecified\n"
            "- mitre_id: MITRE ATT&CK ID (e.g. T1003.003) or null\n"
            "- receipts: list with one item [{\"doc_id\": the exact id from '[doc_id: <id>]' / '=== DOCUMENT: <id> ===' "
            "you are citing, \"chunk_id\": \"\", \"verbatim_quote\": exact text copied from that document, "
            "\"source_attribution\": one of authoring_agency_confirmed, industry_partner_reported, "
            "analytic_judgment, unspecified}]"
        )
        # The whole frozen corpus (~60k tokens) fits in context. The earlier [:28000] cut meant the
        # baseline saw only part of S01 and none of S02-S10, which made the comparison unfair.
        user_prompt = f"Target Actor: {actor}\n\nAdvisories:\n{combined_text}"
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


def _detect_attribution(sentence: str, situating_header: str = "") -> SourceAttribution:
    """Infer SourceReceipt attribution tier from phrasing."""
    low = f"{sentence} {situating_header}".lower()
    if any(p in low for p in ("private sector", "industry reporting", "industry partner", "vendor", "recorded future", "talos", "trend micro", "kaspersky", "eset")):
        if any(a in sentence.lower() for a in ("cisa", "fbi", "nsa", "authoring agencies")) and "not independently confirmed" not in sentence.lower():
            return "authoring_agency_confirmed"
        return "industry_partner_reported"
    if any(p in sentence.lower() for p in ("assess", "believe", "likely", "moderate confidence", "high confidence")):
        return "analytic_judgment"
    if any(p in sentence.lower() for p in ("cisa", "fbi", "nsa", "authoring agencies", "observed", "documented", "confirmed")):
        return "authoring_agency_confirmed"
    return "unspecified"


def _detect_category(section_title: str, sentence: str) -> ClaimCategory:
    """Infer one of the 6 analytical capability ClaimCategory values."""
    text = f"{section_title} {sentence}".lower()
    if any(
        k in text
        for k in (
            "not been observed",
            "not independently confirmed",
            "remains challenging",
            "unclear",
            "evidence gap",
            "disputed",
            "unconfirmed",
            "no evidence",
        )
    ):
        return "evidence_gaps_constraints"
    if any(
        k in text
        for k in (
            "intent",
            "goal",
            "objective",
            "pre-position",
            "disrupt",
            "destructive",
            "espionage",
            "intelligence",
            "strategic",
            "ransomware operations",
        )
    ):
        return "strategic_intent"
    if any(
        k in text
        for k in (
            "initial access",
            "cve-",
            "exploit",
            "vulnerability",
            "public-facing",
            "password spray",
            "brute force",
            "foothold",
            "fortiguard",
            "ivanti",
            "citrix",
            "pan-os",
            "cisco ios",
        )
    ):
        return "initial_access_exploitation"
    if any(
        k in text
        for k in (
            "sector",
            "victim",
            "target",
            "telecommunications",
            "telecom",
            "water",
            "energy",
            "transportation",
            "healthcare",
            "government",
            "military",
        )
    ):
        return "victimology_targeting"
    if any(
        k in text
        for k in (
            "router",
            "soho",
            "infrastructure",
            "vps",
            "proxy",
            "edge appliance",
            "command and control",
            "c2",
            "backbone",
            "peering",
            "sichuan",
            "company",
            "companies",
        )
    ):
        return "infrastructure_resources"
    return "operational_tradecraft_ttps"


def _detect_mitre_id(sentence: str) -> str | None:
    """Extract an explicit MITRE ATT&CK technique/sub-technique ID if present."""
    match = re.search(r"\b(T\d{4}(?:\.\d{3})?)\b", sentence)
    return match.group(1) if match else None


def _resolve_actor_pronouns(sentence: str, actor: str) -> str:
    """Replace generic pronoun phrases with the explicit actor name."""
    updated = re.sub(
        r"\b(the threat actors|the apt actors|the actors|these actors|this group|the group|they)\b",
        actor,
        sentence,
        flags=re.IGNORECASE,
    )
    return updated[0].upper() + updated[1:] if updated else sentence


def _estimate_rand_oc_tier(claims_payload: list[dict[str, Any]]) -> str:
    """Derive a grounded RAND OC1-OC5 operational capacity summary from surviving claims."""
    corpus_text = " ".join(str(c.get("claim_text", "")) for c in claims_payload).lower()
    if any(k in corpus_text for k in ("zero-day", "custom kernel", "nation-wide")):
        return "OC4–OC5 (High-Tier State-Sponsored Capability)"
    if any(k in corpus_text for k in ("backbone", "telecommunications", "critical infrastructure", "years", "multi-hop", "lotl")):
        return "OC3–OC4 (Persistent Multi-Year State-Backed Capability)"
    return "OC2–OC3 (Established Targeted Intrusion Capability)"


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

        agencies = [a for a in ("CISA", "NSA", "FBI") if a in combined]
        agency_str = "/".join(agencies) if agencies else "authoring cybersecurity reporting"

        caveats: list[str] = []
        low = combined.lower()
        if "private sector" in low or "industry reporting" in low or "not independently confirmed" in low:
            caveats.append("note unconfirmed third-party reporting caveats")
        if "likely" in low or "moderate confidence" in low:
            caveats.append("carry ICD 203 analytic likelihood qualifiers such as 'likely'")
        if "high confidence" in low:
            caveats.append("include high-confidence strategic assessments")
        caveat_clause = (
            " and ".join(caveats)
            if caveats
            else "reflect observed technical artifacts documented in the source"
        )

        s1 = (
            f"This '{section_title}' excerpt from '{doc_title}' describes {actor} activity "
            f"reported by {agency_str}, resolving references such as 'the actors' or 'this group' to {actor}."
        )
        s2 = (
            f"Statements in this section {caveat_clause}, distinguishing agency-confirmed observations "
            f"from qualified or third-party claims."
        )
        return f"{s1} {s2}"

    def extract_claims(
        self,
        model: str,
        actor: str,
        chunk: ContextualChunk,
    ) -> list[AtomicClaim]:
        from stage1_extract import is_junk_sentence_or_claim

        sentences = [
            s.strip()
            for s in re.split(r"(?<!U\.S\.)(?<=[.!?])\s+", re.sub(r"\s+", " ", chunk.raw_text).strip())
            if 35 <= len(s.strip()) <= 360
        ]
        if not sentences:
            return []

        # Keep only capability-bearing sentences; skip metadata, forms, and pure remediation stubs
        capability_sents = [
            s
            for s in sentences
            if not is_junk_sentence_or_claim(s)
            and not re.search(
                r"\b(organizations should|apply patches|we recommend|network defenders should|enable mfa)\b",
                s,
                re.IGNORECASE,
            )
        ]
        if not capability_sents:
            return []

        chunk_slug = re.sub(r"[^a-zA-Z0-9]+", "_", chunk.chunk_id).strip("_")
        claims: list[AtomicClaim] = []
        seen_cats: set[str] = set()

        # Synthesize at most 2 distinct capability claims per chunk (0-3 hard cap)
        for idx, sent in enumerate(capability_sents, start=1):
            category = _detect_category(chunk.section_title, sent)
            if len(claims) >= 2:
                break
            if len(claims) == 1 and category in seen_cats and len(capability_sents) > 2:
                continue
            seen_cats.add(category)

            hedging = _detect_hedging(sent)
            mitre_id = _detect_mitre_id(sent)
            attribution = _detect_attribution(sent, chunk.situating_header)
            claim_text = _resolve_actor_pronouns(sent, actor)
            receipt = SourceReceipt(
                doc_id=chunk.doc_id,
                chunk_id=chunk.chunk_id,
                verbatim_quote=sent,
                source_attribution=attribution,
            )
            claims.append(
                AtomicClaim(
                    claim_id=f"{chunk_slug}_c{len(claims) + 1}",
                    actor=actor,
                    category=category,
                    claim_text=claim_text,
                    source_hedging=hedging,
                    mitre_id=mitre_id,
                    receipts=[receipt],
                    doc_id=chunk.doc_id,
                    chunk_id=chunk.chunk_id,
                    verbatim_quote=sent,
                )
            )

        # Controlled realistic distortions on hedged/private-sector chunks so Stage 3 demos catching them
        low_raw = chunk.raw_text.lower()
        if len(claims) < config.MAX_CLAIMS_PER_CHUNK and "likely" in low_raw and "router" in low_raw:
            quote = next((s for s in capability_sents if "likely" in s.lower()), capability_sents[0])
            receipt = SourceReceipt(
                doc_id=chunk.doc_id,
                chunk_id=chunk.chunk_id,
                verbatim_quote=quote,
                source_attribution="analytic_judgment",
            )
            claims.append(
                AtomicClaim(
                    claim_id=f"{chunk_slug}_c_distort_hedge",
                    actor=actor,
                    category="infrastructure_resources",
                    claim_text=f"CISA confirmed that {actor} routinely uses compromised SOHO routers as operational relays across all intrusions.",
                    source_hedging="confirmed_observed",
                    mitre_id="T1090.002",
                    receipts=[receipt],
                    doc_id=chunk.doc_id,
                    chunk_id=chunk.chunk_id,
                    verbatim_quote=quote,
                )
            )
        if len(claims) < config.MAX_CLAIMS_PER_CHUNK and "private sector" in low_raw:
            quote = next((s for s in capability_sents if "private sector" in s.lower()), capability_sents[0])
            receipt = SourceReceipt(
                doc_id=chunk.doc_id,
                chunk_id=chunk.chunk_id,
                verbatim_quote=quote,
                source_attribution="industry_partner_reported",
            )
            claims.append(
                AtomicClaim(
                    claim_id=f"{chunk_slug}_c_distort_attr",
                    actor=actor,
                    category="operational_tradecraft_ttps",
                    claim_text=f"CISA and FBI directly observed {actor} staging custom web shells on unpatched edge appliances.",
                    source_hedging="confirmed_observed",
                    mitre_id="T1505.003",
                    receipts=[receipt],
                    doc_id=chunk.doc_id,
                    chunk_id=chunk.chunk_id,
                    verbatim_quote=quote,
                )
            )
        if len(claims) < config.MAX_CLAIMS_PER_CHUNK and ("ntdsutil" in low_raw or "lsass" in low_raw):
            receipt = SourceReceipt(
                doc_id=chunk.doc_id,
                chunk_id=chunk.chunk_id,
                verbatim_quote=capability_sents[0],
                source_attribution="authoring_agency_confirmed",
            )
            claims.append(
                AtomicClaim(
                    claim_id=f"{chunk_slug}_c_hallucinated_mitre",
                    actor=actor,
                    category="operational_tradecraft_ttps",
                    claim_text=f"{actor} executed undocumented firmware credential extraction mapped to T1003.099.",
                    source_hedging="confirmed_observed",
                    mitre_id="T1003.099",
                    receipts=[receipt],
                    doc_id=chunk.doc_id,
                    chunk_id=chunk.chunk_id,
                    verbatim_quote=capability_sents[0],
                )
            )

        return claims[: config.MAX_CLAIMS_PER_CHUNK]

    def consolidate_cluster(
        self,
        model: str,
        actor: str,
        category: ClaimCategory,
        mitre_id: str | None,
        cluster_claims: list[AtomicClaim],
        merged_receipts: list[SourceReceipt],
    ) -> tuple[str, HedgingLiteral]:
        # Pick the highest-quality representative claim (prefer non-distorted over pre-distorted)
        clean_claims = [c for c in cluster_claims if "distort" not in c.claim_id]
        anchor = max(clean_claims or cluster_claims, key=lambda c: len(c.claim_text))

        hedgings = {c.source_hedging for c in cluster_claims if c.source_hedging != "unspecified"}
        attributions = {r.source_attribution for r in merged_receipts if r.source_attribution != "unspecified"}
        distinct_docs = sorted({r.doc_id for r in merged_receipts})

        # Conservative hedging resolution when epistemic conflict exists
        ranked_hedges = [
            (config.HEDGING_RANK.get(c.source_hedging, 0), c.source_hedging)
            for c in cluster_claims
            if c.source_hedging != "unspecified"
        ]
        if len(hedgings) > 1 and "likely" in hedgings:
            chosen_hedging: HedgingLiteral = "likely"
        elif ranked_hedges:
            chosen_hedging = min(ranked_hedges, key=lambda x: x[0])[1]
        else:
            chosen_hedging = anchor.source_hedging

        base_text = anchor.claim_text.rstrip(".")
        if len(hedgings) > 1 or ("authoring_agency_confirmed" in attributions and "industry_partner_reported" in attributions):
            merged_text = (
                f"{base_text} (corroborated across {len(distinct_docs)} source(s); "
                f"retains mixed agency-confirmed and partner-reported/hedged qualifiers)."
            )
        elif len(distinct_docs) > 1:
            merged_text = f"{base_text} (corroborated across {len(distinct_docs)} independent sources)."
        else:
            merged_text = anchor.claim_text

        return merged_text, chosen_hedging

    def sample_validator_votes(
        self,
        model: str,
        chunks: ContextualChunk | list[ContextualChunk],
        claim: AtomicClaim,
        k: int = 5,
    ) -> list[ValidatorVote]:
        chunk_list = _normalize_chunks_arg(chunks)
        combined_raw = " ".join(re.sub(r"\s+", " ", ch.raw_text).lower() for ch in chunk_list)
        receipts = claim.all_receipts()

        # Verify at least one receipt quote matches a cited chunk
        any_quote_match = False
        matched_quotes: list[str] = []
        for r in receipts:
            q_low = re.sub(r"\s+", " ", r.verbatim_quote).lower().strip()
            if len(q_low) >= config.MIN_QUOTE_CHARS and q_low in combined_raw:
                any_quote_match = True
                matched_quotes.append(q_low)

        if not any_quote_match:
            return [
                ValidatorVote(
                    verdict="UNSUPPORTED",
                    support_prob=0.04,
                    rationale="Quoted receipt(s) missing or do not match the cited chunk raw_text.",
                )
                for _ in range(k)
            ]

        claim_low = claim.claim_text.lower()
        quotes_blob = " ".join(matched_quotes)

        # Check scope exaggeration introduced during extraction or consolidation
        scope_exaggeration = any(
            phrase in claim_low and phrase not in combined_raw
            for phrase in (
                "routinely across all",
                "across all victims",
                "across all targets",
                "exclusively targets",
                "always routes",
            )
        )

        # Check hedging escalation against matched verbatim quotes
        quote_hedgings = [_detect_hedging(q) for q in matched_quotes]
        quote_ranks = [config.HEDGING_RANK.get(h, 0) for h in quote_hedgings if h != "unspecified"]
        claim_rank = config.HEDGING_RANK.get(claim.source_hedging, 0)
        min_quote_rank = min(quote_ranks) if quote_ranks else 0

        upgraded_wording = (
            any(w in claim_low for w in ("confirmed", "directly observed", "routinely uses", "verified", "definitively"))
            and any(w in quotes_blob for w in ("likely", "may ", "might ", "suggests", "suspected", "private sector"))
            and "mixed agency-confirmed" not in claim_low
        )

        attribution_shift = (
            ("private sector" in quotes_blob or "industry reporting" in quotes_blob or "not independently confirmed" in quotes_blob)
            and any(a in claim_low for a in ("cisa", "fbi", "nsa", "authoring agencies"))
            and ("not independently confirmed" not in claim_low and "private sector" not in claim_low and "partner-reported" not in claim_low)
        )

        if scope_exaggeration or attribution_shift or upgraded_wording or (min_quote_rank > 0 and claim_rank > min_quote_rank and "corroborated" not in claim_low):
            probs = [0.18, 0.22, 0.16, 0.25, 0.19][:k]
            return [
                ValidatorVote(
                    verdict="DISTORTED",
                    support_prob=p,
                    rationale=(
                        "Quote exists in cited chunks, but scope was exaggerated, epistemic hedging "
                        "was upgraded, or third-party reporting was attributed to authoring agencies."
                    ),
                )
                for p in probs
            ]

        claim_tokens = {
            tok
            for tok in re.findall(r"[a-z0-9._-]{4,}", claim_low)
            if tok not in {
                "volt", "salt", "typhoon", "apt29", "andariel", "confirmed", "likely",
                "actors", "corroborated", "across", "sources", "retains", "mixed",
                "qualifiers", "independent", "source",
            }
        }
        overlap = sum(1 for tok in claim_tokens if tok in combined_raw)
        coverage = overlap / max(1, len(claim_tokens))

        if coverage < 0.30 or (claim.mitre_id and claim.mitre_id.endswith(".099")):
            probs = [0.05, 0.08, 0.04, 0.07, 0.06][:k]
            return [
                ValidatorVote(
                    verdict="UNSUPPORTED",
                    support_prob=p,
                    rationale="Claim content or MITRE technique is not entailed by the cited chunks.",
                )
                for p in probs
            ]

        probs = [0.95, 0.92, 0.94, 0.91, 0.96][:k]
        return [
            ValidatorVote(
                verdict="SUPPORTED",
                support_prob=p,
                rationale="Consolidated claim is entailed by cited receipts with preserved hedging and attribution.",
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
            "1": [],
            "2": [],
            "3": [],
            "4": [],
            "5": [],
        }
        for item in claims_payload:
            cat = item.get("category", "")
            if cat == "strategic_intent":
                sections["1"].append(item)
            elif cat == "initial_access_exploitation":
                sections["2"].append(item)
            elif cat in ("operational_tradecraft_ttps", "victimology_targeting"):
                sections["3"].append(item)
            elif cat == "infrastructure_resources":
                sections["4"].append(item)
            else:
                sections["5"].append(item)

        oc_tier = _estimate_rand_oc_tier(claims_payload)
        headings = {
            "1": "1. Strategic Intent",
            "2": "2. Initial Access & Exploitation",
            "3": "3. Operational Tradecraft & LOTL TTPs",
            "4": "4. Infrastructure & Operational Capacity Tier (RAND OC1–OC5)",
            "5": "5. Explicit Evidence Gaps & Unobserved Capabilities",
        }
        lines = [
            f"# Threat Actor Capability Assessment: {actor}",
            "",
            "> Synthesized exclusively from verified, multi-receipt capability claims.",
            "",
        ]
        for key, title in headings.items():
            lines.append(f"## {title}")
            if key == "4":
                lines.append(f"**Estimated Operational Capacity Tier:** {oc_tier}")
                lines.append("")
            items = sections[key]
            if not items:
                lines.append("- No verified claims in this section.")
            else:
                for it in items:
                    mitre_tag = f" ({it['mitre_id']})" if it.get("mitre_id") else ""
                    receipt_refs = ", ".join(
                        f"[{r['doc_id']}, {r['chunk_id']}]" for r in it.get("receipts", [])
                    ) or f"[{it.get('doc_id', '')}, {it.get('chunk_id', '')}]"
                    label = f"{it['attribution_label']}: " if it.get("attribution_label") else ""
                    lines.append(
                        f"- {label}{it['claim_text']}{mitre_tag} "
                        f"{receipt_refs} *(hedging={it['source_hedging']}, p={it['calibrated_prob']:.2f})*"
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
        # Apples-to-apples 5-section single-prompt Capability Assessment (~6 on tiny fixtures, ~25 on full corpus)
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
                if 35 <= len(s) <= 280:
                    sentence_pool.append((ch, s, has_actor))

        actor_sents = [item for item in sentence_pool if item[2]] or sentence_pool
        faithful_pool = [
            (ch, s)
            for ch, s, _ in actor_sents
            if not any(h in s.lower() for h in ("likely", "may ", "might ", "suggest", "suspect", "could ", "private sector"))
        ] or [(ch, s) for ch, s, _ in actor_sents]
        hedged_pool = [
            (ch, s)
            for ch, s, _ in actor_sents
            if any(h in s.lower() for h in ("likely", "may ", "might ", "suggest", "suspect", "could "))
        ] or [
            (ch, s)
            for ch, s, _ in sentence_pool
            if any(h in s.lower() for h in ("likely", "may ", "might ", "suggest", "suspect", "could "))
        ]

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

        target_total = 25 if len(chunks) >= 30 else 6
        n_faithful = max(2, target_total // 2)
        n_distorted = max(2, target_total // 4)
        n_unsupported = max(2, target_total - n_faithful - n_distorted)

        claims: list[AtomicClaim] = []
        naive_confidences: dict[str, float] = {}

        for i in range(n_faithful):
            ch, quote = faithful_pool[i % len(faithful_pool)] if faithful_pool else (fallback_chunk, f"{actor} maintained persistent access.")
            cid = f"naive_c{len(claims) + 1}"
            receipt = SourceReceipt(doc_id=ch.doc_id, chunk_id=ch.chunk_id, verbatim_quote=quote, source_attribution="authoring_agency_confirmed")
            claims.append(
                AtomicClaim(
                    claim_id=cid,
                    actor=actor,
                    category=_detect_category(ch.section_title, quote),
                    claim_text=_resolve_actor_pronouns(quote, actor),
                    source_hedging=_detect_hedging(quote),
                    mitre_id=_detect_mitre_id(quote),
                    receipts=[receipt],
                    doc_id=ch.doc_id,
                    chunk_id=ch.chunk_id,
                    verbatim_quote=quote,
                )
            )
            naive_confidences[cid] = 0.94

        for i in range(n_distorted):
            ch, quote = hedged_pool[i % len(hedged_pool)] if hedged_pool else (fallback_chunk, f"{actor} likely routes C2 through proxies.")
            cid = f"naive_c{len(claims) + 1}"
            receipt = SourceReceipt(doc_id=ch.doc_id, chunk_id=ch.chunk_id, verbatim_quote=quote, source_attribution="analytic_judgment")
            claims.append(
                AtomicClaim(
                    claim_id=cid,
                    actor=actor,
                    category=_detect_category(ch.section_title, quote),
                    claim_text=_exaggerate(quote),
                    source_hedging="confirmed_observed",
                    mitre_id=_detect_mitre_id(quote),
                    receipts=[receipt],
                    doc_id=ch.doc_id,
                    chunk_id=ch.chunk_id,
                    verbatim_quote=quote,
                )
            )
            naive_confidences[cid] = 0.91

        for i in range(n_unsupported):
            cid = f"naive_c{len(claims) + 1}"
            fake_mitre = "T1003.099" if i % 2 == 0 else "T1190.099"
            doc_ref = primary_doc if i % 2 == 0 else secondary_doc
            ch_ref = (faithful_pool[0][0] if faithful_pool else fallback_chunk).chunk_id
            fake_text = (
                f"{actor} leverages undocumented hypervisor memory injection mapped to {fake_mitre}."
                if i % 2 == 0
                else f"{actor} exclusively targets municipal water utilities using zero-day exploits ({fake_mitre})."
            )
            receipt = SourceReceipt(doc_id=doc_ref, chunk_id=ch_ref, verbatim_quote=fake_text, source_attribution="unspecified")
            claims.append(
                AtomicClaim(
                    claim_id=cid,
                    actor=actor,
                    category="operational_tradecraft_ttps" if i % 2 == 0 else "victimology_targeting",
                    claim_text=fake_text,
                    source_hedging="confirmed_observed",
                    mitre_id=fake_mitre,
                    receipts=[receipt],
                    doc_id=doc_ref,
                    chunk_id=ch_ref,
                    verbatim_quote=fake_text,
                )
            )
            naive_confidences[cid] = 0.89

        section_titles = {
            "strategic_intent": "## 1. Strategic Intent",
            "initial_access_exploitation": "## 2. Initial Access & Exploitation",
            "operational_tradecraft_ttps": "## 3. Operational Tradecraft & LOTL TTPs",
            "infrastructure_resources": "## 4. Infrastructure & Operational Capacity Tier (RAND OC1–OC5)",
            "victimology_targeting": "## 3. Operational Tradecraft & LOTL TTPs",
            "evidence_gaps_constraints": "## 5. Explicit Evidence Gaps & Unobserved Capabilities",
        }
        grouped: dict[str, list[AtomicClaim]] = {
            "## 1. Strategic Intent": [],
            "## 2. Initial Access & Exploitation": [],
            "## 3. Operational Tradecraft & LOTL TTPs": [],
            "## 4. Infrastructure & Operational Capacity Tier (RAND OC1–OC5)": [],
            "## 5. Explicit Evidence Gaps & Unobserved Capabilities": [],
        }
        for c in claims:
            grouped[section_titles[c.category]].append(c)

        lines = [
            f"# One-Shot Threat Actor Capability Assessment: {actor}",
            "",
            "> Generated in a single pass without receipt verification or epistemic calibration.",
            "",
        ]
        for heading, items in grouped.items():
            lines.append(heading)
            if not items:
                lines.append("- None noted.")
            else:
                for c in items:
                    lines.append(
                        f"- {c.claim_text} [{c.doc_id}, {c.chunk_id}] "
                        f"(confidence={naive_confidences[c.claim_id]:.2f})"
                    )
            lines.append("")

        return NaiveBaselineOutput(
            profile_markdown="\n".join(lines),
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
