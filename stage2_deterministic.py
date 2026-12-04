"""Stage 2: Deterministic verification (RapidFuzz quote check, MITRE STIX 2.1 check, actor-alias check)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
from rapidfuzz import fuzz

import config
from schemas import AtomicClaim, ContextualChunk, DeterministicCheckDetail

# Offline STIX 2.1 Enterprise seed bundle used only if mitre_enterprise.json cannot be downloaded.
_SEED_ENTERPRISE_TECHNIQUES: list[tuple[str, str, bool]] = [
    ("T1003", "OS Credential Dumping", False),
    ("T1003.001", "LSASS Memory", False),
    ("T1003.003", "NTDS", False),
    ("T1016", "System Network Configuration Discovery", False),
    ("T1021", "Remote Services", False),
    ("T1021.001", "Remote Desktop Protocol", False),
    ("T1021.002", "SMB/Windows Admin Shares", False),
    ("T1036", "Masquerading", False),
    ("T1049", "System Network Connections Discovery", False),
    ("T1057", "Process Discovery", False),
    ("T1059", "Command and Scripting Interpreter", False),
    ("T1059.001", "PowerShell", False),
    ("T1059.003", "Windows Command Shell", False),
    ("T1070", "Indicator Removal", False),
    ("T1070.001", "Clear Windows Event Logs", False),
    ("T1078", "Valid Accounts", False),
    ("T1086", "PowerShell (Deprecated)", True),
    ("T1087", "Account Discovery", False),
    ("T1087.002", "Domain Account", False),
    ("T1090", "Proxy", False),
    ("T1090.002", "External Proxy", False),
    ("T1110", "Brute Force", False),
    ("T1110.003", "Password Spraying", False),
    ("T1190", "Exploit Public-Facing Application", False),
    ("T1486", "Data Encrypted for Impact", False),
    ("T1505", "Server Software Component", False),
    ("T1505.003", "Web Shell", False),
    ("T1528", "Steal Application Access Token", False),
    ("T1562", "Impair Defenses", False),
    ("T1562.001", "Disable or Modify Tools", False),
]


def build_seed_stix_bundle() -> dict:
    """Construct a valid STIX 2.1 Enterprise ATT&CK bundle for offline/sandbox resilience."""
    objects = []
    for idx, (ext_id, name, deprecated) in enumerate(_SEED_ENTERPRISE_TECHNIQUES, start=1):
        objects.append(
            {
                "type": "attack-pattern",
                "spec_version": "2.1",
                "id": f"attack-pattern--00000000-0000-4000-8000-{idx:012d}",
                "name": name,
                "revoked": False,
                "x_mitre_deprecated": deprecated,
                "external_references": [
                    {
                        "source_name": "mitre-attack",
                        "external_id": ext_id,
                        "url": f"https://attack.mitre.org/techniques/{ext_id.replace('.', '/')}",
                    }
                ],
            }
        )
    return {
        "type": "bundle",
        "id": "bundle--cti-receipts-enterprise-seed",
        "objects": objects,
    }


def ensure_mitre_stix_cached(
    stix_path: Path = config.MITRE_STIX_PATH,
    url: str = config.MITRE_STIX_URL,
) -> Path:
    """Download and cache MITRE Enterprise STIX 2.1 JSON locally, with offline STIX fallback."""
    if stix_path.exists() and stix_path.stat().st_size > 0:
        return stix_path

    stix_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        resp = httpx.get(url, follow_redirects=True, timeout=25.0)
        resp.raise_for_status()
        payload = resp.json()
        if isinstance(payload, dict) and isinstance(payload.get("objects"), list):
            stix_path.write_text(json.dumps(payload), encoding="utf-8")
            return stix_path
    except Exception as exc:
        print(
            f"[INFO] Could not download live MITRE STIX bundle ({exc}); "
            f"writing offline Enterprise STIX 2.1 bundle to {stix_path.name}."
        )

    seed_bundle = build_seed_stix_bundle()
    stix_path.write_text(json.dumps(seed_bundle, indent=2), encoding="utf-8")
    return stix_path


class MitreStixIndex:
    """In-memory index of active MITRE ATT&CK Enterprise techniques from STIX 2.1 JSON."""

    def __init__(self, stix_path: Path = config.MITRE_STIX_PATH) -> None:
        resolved_path = ensure_mitre_stix_cached(stix_path)
        data = json.loads(resolved_path.read_text(encoding="utf-8"))
        self.active_techniques: dict[str, str] = {}
        self.deprecated_or_revoked: set[str] = set()

        for obj in data.get("objects", []):
            if obj.get("type") != "attack-pattern":
                continue
            is_bad = bool(obj.get("revoked", False) or obj.get("x_mitre_deprecated", False))
            name = str(obj.get("name", ""))
            for ref in obj.get("external_references", []):
                if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
                    ext_id = str(ref["external_id"]).upper()
                    if is_bad:
                        self.deprecated_or_revoked.add(ext_id)
                    else:
                        self.active_techniques[ext_id] = name

    def is_valid_id(self, mitre_id: str | None) -> bool:
        """Return True if mitre_id is None (no technique claimed) or an active Enterprise ID."""
        if mitre_id is None:
            return True
        return mitre_id.strip().upper() in self.active_techniques


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def verify_quote_fuzzy(
    verbatim_quote: str,
    raw_text: str,
    threshold: float = config.QUOTE_FUZZY_THRESHOLD,
    min_chars: int = config.MIN_QUOTE_CHARS,
) -> tuple[float, bool]:
    """Verify verbatim_quote appears in raw_text with RapidFuzz partial_ratio >= threshold."""
    norm_quote = _norm(verbatim_quote)
    norm_raw = _norm(raw_text)
    if len(norm_quote) < min_chars or not norm_raw:
        return 0.0, False
    score = float(fuzz.partial_ratio(norm_quote, norm_raw))
    return score, score >= threshold


def verify_actor_alias(actor: str, chunk: ContextualChunk) -> bool:
    """Confirm the claimed actor or a recognized alias appears in the chunk or situating header."""
    haystack = _norm(f"{chunk.situating_header} {chunk.raw_text}")
    aliases = list(config.ACTOR_ALIASES.get(actor, []))
    aliases.append(actor.lower())
    return any(alias.lower() in haystack for alias in aliases)


def check_claim_deterministic(
    claim: AtomicClaim,
    chunk: ContextualChunk | None,
    mitre_index: MitreStixIndex,
) -> DeterministicCheckDetail:
    """Run all deterministic checks (quote fuzzy match, MITRE ID existence, actor alias)."""
    if chunk is None:
        return DeterministicCheckDetail(
            claim_id=claim.claim_id,
            quote_partial_ratio=0.0,
            quote_pass=False,
            mitre_valid=mitre_index.is_valid_id(claim.mitre_id),
            actor_alias_pass=False,
            deterministic_pass=False,
            notes=f"Referenced chunk '{claim.chunk_id}' not found.",
        )

    quote_score, quote_pass = verify_quote_fuzzy(claim.verbatim_quote, chunk.raw_text)
    mitre_valid = mitre_index.is_valid_id(claim.mitre_id)
    actor_alias_pass = verify_actor_alias(claim.actor, chunk)
    deterministic_pass = quote_pass and mitre_valid and actor_alias_pass

    failures: list[str] = []
    if not quote_pass:
        failures.append(
            f"quote_partial_ratio={quote_score:.1f} < {config.QUOTE_FUZZY_THRESHOLD:.1f} "
            f"(or len < {config.MIN_QUOTE_CHARS})"
        )
    if not mitre_valid:
        failures.append(f"invalid/revoked MITRE ID '{claim.mitre_id}'")
    if not actor_alias_pass:
        failures.append(f"actor/alias for '{claim.actor}' missing from chunk")

    return DeterministicCheckDetail(
        claim_id=claim.claim_id,
        quote_partial_ratio=round(quote_score, 2),
        quote_pass=quote_pass,
        mitre_valid=mitre_valid,
        actor_alias_pass=actor_alias_pass,
        deterministic_pass=deterministic_pass,
        notes="; ".join(failures) if failures else "All deterministic checks passed.",
    )


def run_deterministic_checks(
    claims: list[AtomicClaim],
    chunks_by_id: dict[str, ContextualChunk],
    mitre_index: MitreStixIndex | None = None,
) -> dict[str, DeterministicCheckDetail]:
    """Run deterministic Stage 2 checks for every extracted AtomicClaim."""
    index = mitre_index or MitreStixIndex()
    results: dict[str, DeterministicCheckDetail] = {}
    for claim in claims:
        chunk = chunks_by_id.get(claim.chunk_id)
        results[claim.claim_id] = check_claim_deterministic(claim, chunk, index)
    return results
