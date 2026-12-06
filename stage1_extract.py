"""Stage 1: Analytical capability claim extractor with strict 'So-What?' filtering and 0-3 cap."""

from __future__ import annotations

import re

import config
from llm_client import LLMBackend
from schemas import AtomicClaim, ContextualChunk, SourceReceipt

_MITRE_PATTERN = re.compile(r"\b(T\d{4}(?:\.\d{3})?)\b", re.IGNORECASE)

_BOILERPLATE_TITLES = (
    "disclaimer",
    "acknowledgement",
    "acknowledgment",
    "reference",
    "bibliography",
    "revision history",
    "table of contents",
    "contact",
    "legal",
    "tlp:",
    "about cisa",
    "about this",
    "glossary",
    "appendix",
    "further reading",
)

_IOC_TITLES = (
    "indicators of compromise",
    "ioc",
    "file hash",
    "network indicator",
    "sha256",
    "sha-256",
    "md5",
)

_MITIGATION_TITLES = (
    "mitigation",
    "remediation",
    "recommendation",
    "hardening",
    "hunting",
    "detection",
    "configuration guidance",
    "best practice",
    "patch",
    "incident response",
    "defensive",
    "validating",
    "what you can do",
    "protecting",
)

_DEFENDER_DIRECTIVE_RE = re.compile(
    r"\b("
    r"organizations should|network defenders should|administrators should|"
    r"apply patches|apply updates|disable unused|enforce multifactor|enable mfa|"
    r"implement network segmentation|audit logs|configure firewall|block traffic|"
    r"we recommend|cisa recommends|nsa recommends|fbi recommends|hunt for|"
    r"monitor for|review logs|rotate passwords"
    r")\b",
    re.IGNORECASE,
)

_ACTOR_CAPABILITY_CUE_RE = re.compile(
    r"\b("
    r"observed|exploited|leveraged|compromised|modified|disabled logging|"
    r"created tunnels|exfiltrat|deployed|collected|evaded|zero-day|"
    r"not been observed|have not independently confirmed|capable of|"
    r"persist|lateral movement|credential|backdoor|web shell|router|implant"
    r")\b",
    re.IGNORECASE,
)

_HASH_OR_IP_RE = re.compile(
    r"(?:\b[a-f0-9]{32,64}\b|\b\d{1,3}(?:\.\d{1,3}){3}\b|\[?\.\]|\bhxxp)",
    re.IGNORECASE,
)


def normalize_mitre_id(mitre_id: str | None) -> str | None:
    """Normalize valid-looking MITRE technique IDs to uppercase or return None."""
    if not mitre_id:
        return None
    match = _MITRE_PATTERN.search(mitre_id.strip())
    if not match:
        return None
    return match.group(1).upper()


def is_non_capability_chunk(chunk: ContextualChunk, actor: str) -> tuple[bool, str]:
    """Return (True, reason) when a chunk is boilerplate, mitigations, IoCs, or another actor."""
    title_low = chunk.section_title.strip().lower()
    raw_clean = re.sub(r"\s+", " ", chunk.raw_text).strip()
    raw_low = raw_clean.lower()

    if len(raw_clean) < 70:
        return True, "short_or_empty_chunk"

    if any(tok in title_low for tok in _BOILERPLATE_TITLES):
        return True, "agency_boilerplate_or_references"

    # Raw IoC hash/IP/domain tables without behavioral capability context
    ioc_matches = len(_HASH_OR_IP_RE.findall(raw_clean))
    if any(tok in title_low for tok in _IOC_TITLES) and ioc_matches >= 2:
        return True, "raw_ioc_table"
    if ioc_matches >= 5 and len(_ACTOR_CAPABILITY_CUE_RE.findall(raw_clean)) == 0:
        return True, "raw_ioc_table"

    # Defensive mitigations / patching / hunting unless explicit actor capability/evasion is stated
    is_mitigation_section = any(tok in title_low for tok in _MITIGATION_TITLES)
    defender_hits = len(_DEFENDER_DIRECTIVE_RE.findall(raw_clean))
    capability_hits = len(_ACTOR_CAPABILITY_CUE_RE.findall(raw_clean))
    if is_mitigation_section and capability_hits < 2:
        return True, "defensive_mitigation_or_hunting"
    if defender_hits >= 2 and capability_hits == 0:
        return True, "defensive_mitigation_or_hunting"

    # Check if chunk focuses exclusively on a DIFFERENT named actor
    target_aliases = [a.lower() for a in config.ACTOR_ALIASES.get(actor, [])] + [actor.lower()]
    mentions_target_or_apt = any(a in raw_low for a in target_aliases) or any(
        g in raw_low for g in ("apt actor", "threat actor", "the actors", "this group", "prc-affiliated", "chinese state-sponsored")
    )
    if not mentions_target_or_apt:
        for other_actor, other_aliases in config.ACTOR_ALIASES.items():
            if other_actor == actor:
                continue
            if any(a.lower() in raw_low for a in other_aliases + [other_actor]):
                return True, f"other_actor_only:{other_actor}"

    return False, ""


def _is_defender_directive(claim_text: str) -> bool:
    """Reject claims phrased as remediation advice rather than actor capability."""
    low = claim_text.strip().lower()
    if re.match(
        r"^(organizations|defenders|network defenders|administrators|operators|agencies)\s+(should|must|can|are advised)\b",
        low,
    ):
        return True
    if _DEFENDER_DIRECTIVE_RE.search(low) and not _ACTOR_CAPABILITY_CUE_RE.search(low):
        return True
    return False


def extract_claims_from_chunk(
    chunk: ContextualChunk,
    actor: str,
    llm: LLMBackend,
) -> list[AtomicClaim]:
    """Extract 0-3 analytical capability claims from a single ContextualChunk."""
    skip, _ = is_non_capability_chunk(chunk, actor)
    if skip:
        return []

    raw_claims = llm.extract_claims(
        model=config.GENERATOR_MODEL,
        actor=actor,
        chunk=chunk,
    )

    normalized: list[AtomicClaim] = []
    for idx, claim in enumerate(raw_claims, start=1):
        claim_text = claim.claim_text.strip()
        if not claim_text or _is_defender_directive(claim_text):
            continue

        claim_id = claim.claim_id.strip() or f"{chunk.chunk_id}_c{idx:02d}"
        receipts = claim.all_receipts()
        if not receipts:
            receipts = [
                SourceReceipt(
                    doc_id=chunk.doc_id,
                    chunk_id=chunk.chunk_id,
                    verbatim_quote=claim.verbatim_quote.strip(),
                )
            ]
        # Pin chunk-level extracted receipts to this chunk
        pinned_receipts = [
            SourceReceipt(
                doc_id=chunk.doc_id,
                chunk_id=chunk.chunk_id,
                verbatim_quote=r.verbatim_quote.strip(),
                source_attribution=r.source_attribution,
            )
            for r in receipts
            if r.verbatim_quote.strip()
        ]
        if not pinned_receipts:
            continue

        primary = pinned_receipts[0]
        normalized.append(
            AtomicClaim(
                claim_id=claim_id,
                actor=claim.actor.strip() or actor,
                category=claim.category,
                claim_text=claim_text,
                source_hedging=claim.source_hedging,
                mitre_id=normalize_mitre_id(claim.mitre_id),
                receipts=pinned_receipts,
                doc_id=primary.doc_id,
                chunk_id=primary.chunk_id,
                verbatim_quote=primary.verbatim_quote,
            )
        )
        if len(normalized) >= config.MAX_CLAIMS_PER_CHUNK:
            break
    return normalized


def extract_all_claims_with_stats(
    chunks: list[ContextualChunk],
    actor: str,
    llm: LLMBackend,
) -> tuple[list[AtomicClaim], dict[str, int]]:
    """Run capability extraction across all chunks, tracking skipped non-capability chunks."""
    all_claims: list[AtomicClaim] = []
    seen_ids: set[str] = set()
    skipped_chunks = 0

    for n, chunk in enumerate(chunks, start=1):
        if n % 25 == 0 or n == len(chunks):
            print(f"  [Stage 1] chunk {n}/{len(chunks)} | claims so far: {len(all_claims)}", flush=True)
        skip, _ = is_non_capability_chunk(chunk, actor)
        if skip:
            skipped_chunks += 1
            continue
        chunk_claims = extract_claims_from_chunk(chunk=chunk, actor=actor, llm=llm)
        if not chunk_claims:
            skipped_chunks += 1
            continue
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

    stats = {
        "total_chunks": len(chunks),
        "skipped_chunks": skipped_chunks,
        "capability_chunks": len(chunks) - skipped_chunks,
        "raw_claims": len(all_claims),
    }
    return all_claims, stats


def extract_all_claims(
    chunks: list[ContextualChunk],
    actor: str,
    llm: LLMBackend,
) -> list[AtomicClaim]:
    """Run analytical capability claim extraction across all ingested ContextualChunks."""
    claims, _ = extract_all_claims_with_stats(chunks=chunks, actor=actor, llm=llm)
    return claims
