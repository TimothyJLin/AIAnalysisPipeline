"""Stage 2: Deterministic verification (RapidFuzz quote check, MITRE STIX 2.1 check, actor-alias check)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
from rapidfuzz import fuzz

import config
from schemas import AtomicClaim, ContextualChunk, DeterministicCheckDetail, SourceReceipt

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


SEED_BUNDLE_ID = "bundle--cti-receipts-enterprise-seed"


def _is_seed_bundle(stix_path: Path) -> bool:
    try:
        return json.loads(stix_path.read_text(encoding="utf-8")).get("id") == SEED_BUNDLE_ID
    except Exception:
        return False


def ensure_mitre_stix_cached(
    stix_path: Path = config.MITRE_STIX_PATH,
    url: str = config.MITRE_STIX_URL,
    allow_seed: bool = True,
) -> Path:
    """Download and cache the MITRE Enterprise STIX 2.1 bundle.

    The 30-technique offline seed is a smoke-test stand-in only: with allow_seed=False (live runs)
    a cached seed is replaced by the real bundle, and a failed download raises instead of
    silently marking most real techniques as invalid.
    """
    if stix_path.exists() and stix_path.stat().st_size > 0:
        if allow_seed or not _is_seed_bundle(stix_path):
            return stix_path
        print(f"[INFO] {stix_path.name} is the 30-technique offline seed; downloading the real ATT&CK bundle.")

    stix_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        resp = httpx.get(url, follow_redirects=True, timeout=25.0)
        resp.raise_for_status()
        payload = resp.json()
        if isinstance(payload, dict) and isinstance(payload.get("objects"), list):
            stix_path.write_text(json.dumps(payload), encoding="utf-8")
            return stix_path
    except Exception as exc:
        if not allow_seed:
            raise RuntimeError(
                f"Could not download the MITRE ATT&CK bundle from {url} ({exc}). Live runs refuse the "
                f"30-technique seed. Download it manually to {stix_path} and rerun."
            ) from exc
        print(
            f"[INFO] Could not download live MITRE STIX bundle ({exc}); "
            f"writing offline Enterprise STIX 2.1 bundle to {stix_path.name}."
        )

    seed_bundle = build_seed_stix_bundle()
    stix_path.write_text(json.dumps(seed_bundle, indent=2), encoding="utf-8")
    return stix_path


class MitreStixIndex:
    """In-memory index of active MITRE ATT&CK Enterprise techniques from STIX 2.1 JSON."""

    def __init__(self, stix_path: Path | None = None, allow_seed: bool = True) -> None:
        resolved_path = ensure_mitre_stix_cached(stix_path or config.MITRE_STIX_PATH, allow_seed=allow_seed)
        data = json.loads(resolved_path.read_text(encoding="utf-8"))
        self.is_seed = data.get("id") == SEED_BUNDLE_ID
        self.active_techniques: dict[str, str] = {}
        self.deprecated_or_revoked: set[str] = set()
        # Revoked technique -> its official successor (STIX "revoked-by"), e.g. T1574.002 -> T1574.001.
        self.replacement: dict[str, str] = {}

        stix_to_ext: dict[str, str] = {}
        revoked_by: dict[str, str] = {}
        for obj in data.get("objects", []):
            if obj.get("type") == "relationship" and obj.get("relationship_type") == "revoked-by":
                revoked_by[str(obj.get("source_ref"))] = str(obj.get("target_ref"))
                continue
            if obj.get("type") != "attack-pattern":
                continue
            is_bad = bool(obj.get("revoked", False) or obj.get("x_mitre_deprecated", False))
            name = str(obj.get("name", ""))
            for ref in obj.get("external_references", []):
                if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
                    ext_id = str(ref["external_id"]).upper()
                    stix_to_ext[str(obj.get("id"))] = ext_id
                    if is_bad:
                        self.deprecated_or_revoked.add(ext_id)
                    else:
                        self.active_techniques[ext_id] = name

        for src, dst in revoked_by.items():
            old_id, new_id = stix_to_ext.get(src), stix_to_ext.get(dst)
            # Follow chains (A revoked by B, B revoked by C) a few steps.
            hops = 0
            while new_id and new_id not in self.active_techniques and hops < 5:
                dst = revoked_by.get(next((k for k, v in stix_to_ext.items() if v == new_id), ""), "")
                new_id, hops = stix_to_ext.get(dst), hops + 1
            if old_id and new_id and new_id in self.active_techniques:
                self.replacement[old_id] = new_id

    def is_valid_id(self, mitre_id: str | None) -> bool:
        """Return True if mitre_id is None (no technique claimed) or an active Enterprise ID."""
        if mitre_id is None:
            return True
        return mitre_id.strip().upper() in self.active_techniques


def normalize_mitre_id(claim: AtomicClaim, index: MitreStixIndex) -> tuple[AtomicClaim, str]:
    """Fix a claim's ATT&CK ID instead of discarding an otherwise-verifiable claim.

    * revoked ID with an official successor -> use the successor   (action "remapped:OLD->NEW")
    * ID that is not a current technique and has no successor -> drop it (action "stripped:OLD")
    * valid or empty                                           -> unchanged (action "")
    A stripped ID is still an error by the generator and is counted in the results; a remapped
    one is an outdated-but-real technique. Applied identically to both arms.
    """
    mid = (claim.mitre_id or "").strip().upper()
    if not mid or index.is_valid_id(mid):
        return claim, ""
    new_id = index.replacement.get(mid)
    if new_id:
        return claim.model_copy(update={"mitre_id": new_id}), f"remapped:{mid}->{new_id}"
    return claim.model_copy(update={"mitre_id": None}), f"stripped:{mid}"


def normalize_mitre_ids(
    claims: list[AtomicClaim], index: MitreStixIndex
) -> tuple[list[AtomicClaim], dict[str, str], dict[str, int]]:
    """normalize_mitre_id over a list. Returns (claims, {claim_id: action}, counts)."""
    out: list[AtomicClaim] = []
    actions: dict[str, str] = {}
    for c in claims:
        nc, action = normalize_mitre_id(c, index)
        out.append(nc)
        if action:
            actions[c.claim_id] = action
    counts = {
        "remapped": sum(1 for a in actions.values() if a.startswith("remapped")),
        "stripped": sum(1 for a in actions.values() if a.startswith("stripped")),
        "with_mitre_id": sum(1 for c in claims if c.mitre_id),
        "total_claims": len(claims),
    }
    return out, actions, counts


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


def verify_quote_exact(verbatim_quote: str, raw_text: str) -> bool:
    """True when the whitespace/case-normalized quote is a literal substring of raw_text."""
    norm_quote = _norm(verbatim_quote)
    return len(norm_quote) >= config.MIN_QUOTE_CHARS and norm_quote in _norm(raw_text)


_NUMBER_RE = re.compile(r"\d[\d,./:-]*\d|\d")


def numbers_preserved(verbatim_quote: str, raw_text: str) -> bool:
    """Every number-like token in the quote (counts, dates, CVE IDs, versions) occurs in raw_text.

    Fuzzy matching scores '10,000' vs '1,000' at ~98, so a non-exact quote may only pass when
    its numbers are untouched.
    """
    norm_raw = _norm(raw_text)
    return all(tok in norm_raw for tok in _NUMBER_RE.findall(_norm(verbatim_quote)))


def verify_actor_alias(actor: str, chunk: ContextualChunk) -> bool:
    """Confirm the claimed actor or a recognized alias appears in the chunk's own raw_text.

    The LLM-written situating header is deliberately NOT searched: it is generated text and
    can name the actor even when the source passage does not.
    """
    haystack = _norm(chunk.raw_text)
    aliases = list(config.ACTOR_ALIASES.get(actor, []))
    aliases.append(actor.lower())
    return any(alias.lower() in haystack for alias in aliases)


def resolve_actor_check(
    actor: str,
    chunk: ContextualChunk,
    attribution: str = "unknown",
) -> tuple[bool, str, bool]:
    """Return (passed, mode, contested_alias).

    * chunk text names the actor or an alias          -> chunk_named
    * else, manifest says the doc is about the actor  -> doc_explicit / doc_contextual
    * contested documents must name an alias in the chunk, and are flagged
    """
    named = verify_actor_alias(actor, chunk)
    haystack = _norm(chunk.raw_text)
    names_target = actor.lower() in haystack
    contested_terms = [a.lower() for a in config.CONTESTED_ALIASES.get(actor, [])]
    only_contested = (
        named
        and not names_target
        and any(t in haystack for t in contested_terms)
        and not any(
            a.lower() in haystack
            for a in config.ACTOR_ALIASES.get(actor, [])
            if a.lower() not in contested_terms
        )
    )
    contested = attribution == "contested" or only_contested

    if named:
        return True, "chunk_named", contested
    if attribution in {"explicit", "contextual"}:
        return True, f"doc_{attribution}", False
    return False, "failed", contested


# ---------------------------------------------------------------------------------------------
# Hedge check: catch claims stated more certainly than the source (e.g. "likely" -> "confirmed").
# Levels follow ICD 203 ranks in config.HEDGING_RANK (5 = stated as fact ... 1 = unlikely).
# Unambiguous epistemic cues can fail a claim when they sit inside its own quote. Modal verbs
# (may/might/could) are often about capability ("could allow attackers"), so they only flag.
_HEDGE_CUES: list[tuple[int, str]] = [
    (4, r"assess(?:es|ed)? (?:with|at) high confidence"),
    (4, r"almost certain(?:ly)?"),
    (4, r"(?:with |at )?high confidence"),
    (4, r"highly likely"),
    (1, r"(?:with |at )?low confidence"),
    (1, r"unlikely"),
    (1, r"improbable"),
    (3, r"(?:with |at )?moderate confidence"),
    (3, r"likely"),
    (3, r"probabl[ey]"),
    (3, r"suspected"),
    (3, r"believed?|believes"),
    (3, r"assess(?:es|ed)?"),
    (3, r"appears? to|appeared to"),
    (2, r"possibly"),
    (2, r"roughly even"),
    (2, r"suggests?|suggested"),
]
_MODAL_CUES: list[tuple[int, str]] = [(2, r"may(?!\s+\d)"), (2, r"might"), (2, r"could"), (2, r"possible")]
_LEVEL_NAME = {5: "stated_as_fact", 4: "almost_certain", 3: "likely", 2: "roughly_even", 1: "unlikely"}


def hedge_level(text: str, include_modals: bool = False) -> int:
    """Most cautious ICD 203 level signalled in text (5 = no hedge, stated as fact)."""
    t = _norm(text)
    # Remove month names so "May 2024" is not read as the modal verb "may".
    t = re.sub(r"\bmay\s+(?=\d)|\b\d{1,2}\s+may\b", " ", t)
    found: list[int] = []
    for level, pat in _HEDGE_CUES + (_MODAL_CUES if include_modals else []):
        rx = re.compile(r"\b" + pat + r"\b")
        if rx.search(t):
            found.append(level)
            t = rx.sub(" ", t)  # longer phrases first, so "high confidence" does not also count as "assess"
    return min(found) if found else 5


def _claim_level(claim: AtomicClaim) -> int:
    rank = config.HEDGING_RANK.get(claim.source_hedging, 0)
    return rank if rank > 0 else hedge_level(claim.claim_text, include_modals=True)


def _quote_context(quote: str, raw_text: str) -> str:
    """The sentence(s) around the quote plus the sentence before (e.g. 'We assess that ...')."""
    text = re.sub(r"\s+", " ", raw_text)
    q = re.sub(r"\s+", " ", quote).strip()
    if not q:
        return ""
    idx = text.lower().find(q.lower())
    if idx == -1:
        al = fuzz.partial_ratio_alignment(q.lower(), text.lower())
        if al is None or al.score < config.QUOTE_FUZZY_THRESHOLD:
            return ""
        idx, end = al.dest_start, al.dest_end
    else:
        end = idx + len(q)
    starts = [0] + [m.end() for m in re.finditer(r"[.!?]\s+", text)]
    before = [p for p in starts if p <= idx]
    begin = before[-2] if len(before) >= 2 else 0
    after = re.search(r"[.!?](\s|$)", text[end:])
    stop = end + after.end() if after else len(text)
    return text[begin:stop]


def check_hedge(claim: AtomicClaim, receipts: list[SourceReceipt], chunks_by_id: dict[str, ContextualChunk]) -> tuple[str, int, int]:
    """Return (outcome, source_level, claim_level). outcome: ok | flag | fail.

    fail: no receipt's own quote is as certain as the claim (every quote hedges below it).
    flag: the quotes are fine, but the surrounding sentence hedges below it (worth a human look).
    """
    c_level = _claim_level(claim)
    if not receipts:
        return "ok", 5, c_level
    quote_levels = [hedge_level(r.verbatim_quote) for r in receipts]
    if c_level > max(quote_levels):
        return "fail", max(quote_levels), c_level
    ctx_levels = []
    for r in receipts:
        ch = chunks_by_id.get(r.chunk_id)
        ctx = _quote_context(r.verbatim_quote, ch.raw_text) if ch else r.verbatim_quote
        # Context uses unambiguous cues only; modal verbs there are mostly about capability.
        ctx_levels.append(hedge_level(ctx or r.verbatim_quote))
    if c_level > max(ctx_levels):
        return "flag", max(ctx_levels), c_level
    return "ok", max(quote_levels), c_level


def reported_alias_names(actor: str, raw_text: str) -> list[str]:
    """Alias names (other than the actor's own name) that appear in the passage."""
    hay = _norm(raw_text)
    return sorted({a for a in config.ACTOR_ALIASES.get(actor, []) if a != actor.lower() and a in hay})


def _apply_hedge_and_vendor(
    detail: DeterministicCheckDetail,
    claim: AtomicClaim,
    receipts: list[SourceReceipt],
    chunks_by_id: dict[str, ContextualChunk],
    attribution_by_doc: dict[str, str],
) -> DeterministicCheckDetail:
    outcome, s_level, c_level = check_hedge(claim, receipts, chunks_by_id)
    names: set[str] = set()
    contested_flags: list[bool] = []
    for r in receipts:
        ch = chunks_by_id.get(r.chunk_id)
        raw = ch.raw_text if ch else ""
        names.update(reported_alias_names(claim.actor, raw))
        names_target = claim.actor.lower() in _norm(raw)
        contested_flags.append(attribution_by_doc.get(r.doc_id, "unknown") == "contested" and not names_target)
    vendor_only = bool(contested_flags) and all(contested_flags)
    update: dict = {
        "hedge_check": outcome,
        "source_hedge_level": _LEVEL_NAME.get(s_level, str(s_level)),
        "claim_hedge_level": _LEVEL_NAME.get(c_level, str(c_level)),
        "vendor_name_only": vendor_only,
        "reported_names": sorted(names),
    }
    if outcome == "fail" and detail.deterministic_pass:
        update["deterministic_pass"] = False
        update["notes"] = (
            f"hedge upgrade: claim is '{update['claim_hedge_level']}' but its quote only says "
            f"'{update['source_hedge_level']}'"
        )
    elif outcome == "flag":
        update["notes"] = (detail.notes + " | " if detail.notes else "") + (
            f"hedge flag: surrounding text is '{update['source_hedge_level']}', claim is '{update['claim_hedge_level']}'"
        )
    return detail.model_copy(update=update)


def check_claim_deterministic(
    claim: AtomicClaim,
    chunk: ContextualChunk | None,
    mitre_index: MitreStixIndex,
    attribution: str = "unknown",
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
            actor_check_mode="failed",
        )

    quote_score, fuzzy_pass = verify_quote_fuzzy(claim.verbatim_quote, chunk.raw_text)
    quote_exact = verify_quote_exact(claim.verbatim_quote, chunk.raw_text)
    numbers_ok = numbers_preserved(claim.verbatim_quote, chunk.raw_text)
    quote_pass = quote_exact or (fuzzy_pass and numbers_ok)
    mitre_valid = mitre_index.is_valid_id(claim.mitre_id)
    actor_alias_pass, actor_mode, contested = resolve_actor_check(claim.actor, chunk, attribution)
    deterministic_pass = quote_pass and mitre_valid and actor_alias_pass

    failures: list[str] = []
    if not quote_pass:
        if fuzzy_pass and not numbers_ok:
            failures.append(
                f"quote fuzzy-matches ({quote_score:.1f}) but a number in it is not in the source"
            )
        else:
            failures.append(
                f"quote_partial_ratio={quote_score:.1f} < {config.QUOTE_FUZZY_THRESHOLD:.1f} "
                f"(or len < {config.MIN_QUOTE_CHARS})"
            )
    if not mitre_valid:
        failures.append(f"invalid/revoked MITRE ID '{claim.mitre_id}'")
    if not actor_alias_pass:
        failures.append(f"actor/alias for '{claim.actor}' missing from chunk")

    detail = DeterministicCheckDetail(
        claim_id=claim.claim_id,
        quote_partial_ratio=round(quote_score, 2),
        quote_pass=quote_pass,
        mitre_valid=mitre_valid,
        actor_alias_pass=actor_alias_pass,
        deterministic_pass=deterministic_pass,
        notes="; ".join(failures) if failures else "All deterministic checks passed.",
        quote_exact=quote_exact,
        actor_check_mode=actor_mode,
        contested_alias=contested,
        valid_receipt_count=1 if deterministic_pass else 0,
        total_receipt_count=1,
    )
    receipt = SourceReceipt(doc_id=claim.doc_id, chunk_id=chunk.chunk_id, verbatim_quote=claim.verbatim_quote)
    return _apply_hedge_and_vendor(
        detail, claim, [receipt] if quote_pass else [], {chunk.chunk_id: chunk}, {claim.doc_id: attribution}
    )


def audit_and_prune_claim_receipts(
    claim: AtomicClaim,
    chunks_by_id: dict[str, ContextualChunk],
    mitre_index: MitreStixIndex,
    attribution_by_doc: dict[str, str] | None = None,
) -> tuple[AtomicClaim, DeterministicCheckDetail]:
    """Audit every SourceReceipt on a claim, dropping invalid receipts immediately."""
    attr_map = attribution_by_doc or {}
    receipts = claim.all_receipts()
    if not receipts:
        return claim, DeterministicCheckDetail(
            claim_id=claim.claim_id,
            quote_partial_ratio=0.0,
            quote_pass=False,
            mitre_valid=mitre_index.is_valid_id(claim.mitre_id),
            actor_alias_pass=False,
            deterministic_pass=False,
            notes="Claim has no source receipts.",
            actor_check_mode="failed",
            valid_receipt_count=0,
            total_receipt_count=0,
        )

    mitre_valid = mitre_index.is_valid_id(claim.mitre_id)
    valid_receipts: list[SourceReceipt] = []
    best_score = 0.0
    any_exact = False
    any_contested = False
    actor_modes: list[str] = []
    failure_notes: list[str] = []

    for r in receipts:
        chunk = chunks_by_id.get(r.chunk_id)
        attribution = attr_map.get(r.doc_id, "unknown")
        if chunk is None:
            failure_notes.append(f"[{r.chunk_id}] missing chunk")
            continue

        score, fuzzy_pass = verify_quote_fuzzy(r.verbatim_quote, chunk.raw_text)
        exact = verify_quote_exact(r.verbatim_quote, chunk.raw_text)
        nums_ok = numbers_preserved(r.verbatim_quote, chunk.raw_text)
        q_pass = exact or (fuzzy_pass and nums_ok)
        actor_pass, a_mode, contested = resolve_actor_check(claim.actor, chunk, attribution)

        best_score = max(best_score, score)
        if q_pass and actor_pass:
            valid_receipts.append(r)
            any_exact = any_exact or exact
            any_contested = any_contested or contested
            actor_modes.append(a_mode)
        else:
            if not q_pass:
                if fuzzy_pass and not nums_ok:
                    failure_notes.append(f"[{r.chunk_id}] number mismatch in quote")
                else:
                    failure_notes.append(f"[{r.chunk_id}] quote_partial_ratio={score:.1f} < {config.QUOTE_FUZZY_THRESHOLD:.1f}")
            if not actor_pass:
                failure_notes.append(f"[{r.chunk_id}] actor/alias missing")

    if not mitre_valid:
        failure_notes.append(f"invalid/revoked MITRE ID '{claim.mitre_id}'")

    det_pass = mitre_valid and len(valid_receipts) > 0
    if valid_receipts:
        primary = valid_receipts[0]
        pruned_claim = claim.model_copy(
            update={
                "receipts": valid_receipts,
                "doc_id": primary.doc_id,
                "chunk_id": primary.chunk_id,
                "verbatim_quote": primary.verbatim_quote,
            }
        )
    else:
        pruned_claim = claim

    notes = "All deterministic checks passed."
    if not det_pass:
        notes = "; ".join(failure_notes) if failure_notes else "All receipts failed deterministic verification."
    elif len(valid_receipts) < len(receipts):
        notes = f"Kept {len(valid_receipts)}/{len(receipts)} valid receipts (dropped invalid receipts)."

    detail = DeterministicCheckDetail(
        claim_id=claim.claim_id,
        quote_partial_ratio=round(best_score, 2),
        quote_pass=len(valid_receipts) > 0,
        mitre_valid=mitre_valid,
        actor_alias_pass=len(actor_modes) > 0,
        deterministic_pass=det_pass,
        notes=notes,
        quote_exact=any_exact,
        actor_check_mode=actor_modes[0] if actor_modes else "failed",
        contested_alias=any_contested,
        valid_receipt_count=len(valid_receipts),
        total_receipt_count=len(receipts),
    )
    return pruned_claim, _apply_hedge_and_vendor(detail, pruned_claim, valid_receipts, chunks_by_id, attr_map)


def run_deterministic_checks(
    claims: list[AtomicClaim],
    chunks_by_id: dict[str, ContextualChunk],
    mitre_index: MitreStixIndex | None = None,
    attribution_by_doc: dict[str, str] | None = None,
) -> dict[str, DeterministicCheckDetail]:
    """Run deterministic Stage 2 checks for every extracted AtomicClaim."""
    index = mitre_index or MitreStixIndex()
    attribution_by_doc = attribution_by_doc or {}
    results: dict[str, DeterministicCheckDetail] = {}
    for claim in claims:
        receipts = claim.all_receipts()
        if len(receipts) > 1:
            _, detail = audit_and_prune_claim_receipts(
                claim, chunks_by_id, index, attribution_by_doc
            )
            results[claim.claim_id] = detail
        else:
            chunk = chunks_by_id.get(claim.chunk_id)
            attribution = attribution_by_doc.get(claim.doc_id, "unknown")
            results[claim.claim_id] = check_claim_deterministic(claim, chunk, index, attribution)
    return results
