"""Tests for the Dec 6 fixes: NLI load guard, baseline citations, hedge check, vendor labels, final check."""

from __future__ import annotations

import pytest

import stage3_validate
from schemas import AtomicClaim, ContextualChunk, DeterministicCheckDetail, SourceReceipt
from stage2_deterministic import check_claim_deterministic, check_hedge, hedge_level, MitreStixIndex
from stage4_5_final_check import final_check
from stage4_synthesize import _normalize_doc_id, baseline_citation_report, vendor_label


def _chunk(doc: str, text: str, n: int = 1) -> ContextualChunk:
    return ContextualChunk(
        chunk_id=f"{doc}__chunk_{n:02d}", doc_id=doc, doc_title=doc, section_title="s",
        situating_header="", raw_text=text,
    )


def _claim(cid: str, doc: str, text: str, quote: str, hedge: str = "unspecified", n: int = 1) -> AtomicClaim:
    r = SourceReceipt(doc_id=doc, chunk_id=f"{doc}__chunk_{n:02d}", verbatim_quote=quote)
    return AtomicClaim(
        claim_id=cid, actor="Salt Typhoon", category="operational_tradecraft_ttps", claim_text=text,
        source_hedging=hedge, mitre_id=None, receipts=[r], doc_id=doc, chunk_id=r.chunk_id, verbatim_quote=quote,
    )


# --- NLI guard -------------------------------------------------------------------------------

def test_require_nli_model_raises_when_load_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CTI_OFFLINE_NLI", "0")
    stage3_validate._NLI_MODEL_SINGLETON["broken-nli"] = None
    stage3_validate._NLI_LOAD_ERRORS["broken-nli"] = "OSError: sentencepiece missing"
    try:
        with pytest.raises(RuntimeError, match="sentencepiece"):
            stage3_validate.require_nli_model("broken-nli")
        with pytest.raises(RuntimeError):
            stage3_validate.FrozenNLICrossEncoderValidator(model_id="broken-nli")
    finally:
        stage3_validate._NLI_MODEL_SINGLETON.pop("broken-nli", None)
        stage3_validate._NLI_LOAD_ERRORS.pop("broken-nli", None)


def test_offline_nli_is_allowed_only_when_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CTI_OFFLINE_NLI", "1")
    assert stage3_validate.require_nli_model().startswith("offline_stand_in (CTI_OFFLINE_NLI=1)")


# --- Hedge check -----------------------------------------------------------------------------

def test_hedge_levels_and_month_may() -> None:
    assert hedge_level("The actors exploited CVE-2023-20198.") == 5
    assert hedge_level("We assess with high confidence that the actor is state-backed.") == 4
    assert hedge_level("The actor likely used SoftEther VPN.") == 3
    assert hedge_level("Activity began in May 2024.", include_modals=True) == 5
    assert hedge_level("The actor may use FTP servers.", include_modals=True) == 2


def test_hedge_check_fails_upgrade_inside_quote_and_flags_context() -> None:
    text = "Talos investigated the intrusions. We believe the threat actor also used SoftEther VPN for its network."
    ch = _chunk("s06", text)
    upgraded = _claim("c1", "s06", "Salt Typhoon used SoftEther VPN.", "We believe the threat actor also used SoftEther VPN", "confirmed_observed")
    outcome, _, _ = check_hedge(upgraded, upgraded.all_receipts(), {ch.chunk_id: ch})
    assert outcome == "fail"

    trimmed = _claim("c2", "s06", "Salt Typhoon used SoftEther VPN.", "the threat actor also used SoftEther VPN", "confirmed_observed")
    outcome, _, _ = check_hedge(trimmed, trimmed.all_receipts(), {ch.chunk_id: ch})
    assert outcome == "flag"  # quote cut just after the hedge: caught via the surrounding sentence

    faithful = _claim("c3", "s06", "Salt Typhoon likely used SoftEther VPN.", "We believe the threat actor also used SoftEther VPN", "likely")
    outcome, _, _ = check_hedge(faithful, faithful.all_receipts(), {ch.chunk_id: ch})
    assert outcome == "ok"


def test_hedge_fail_blocks_deterministic_pass() -> None:
    ch = _chunk("s01", "Salt Typhoon actors likely exfiltrate data over GRE tunnels from compromised routers.")
    claim = _claim("c1", "s01", "Salt Typhoon exfiltrates data over GRE tunnels.",
                   "Salt Typhoon actors likely exfiltrate data over GRE tunnels", "confirmed_observed")
    det = check_claim_deterministic(claim, ch, MitreStixIndex(allow_seed=True), "explicit")
    assert det.hedge_check == "fail" and det.deterministic_pass is False


# --- Baseline citations ----------------------------------------------------------------------

def test_baseline_citation_report_outcomes() -> None:
    chunks = [_chunk("s01", "The actors modified router ACLs to add attacker IP addresses."),
              _chunk("s05", "RedMike attempted to exploit more than 1,000 Cisco devices globally.")]
    claims = [
        _claim("a", "s01", "x", "modified router ACLs to add attacker IP addresses"),
        _claim("b", "s01", "x", "attempted to exploit more than 1,000 Cisco devices"),
        _claim("c", "s99", "x", "modified router ACLs"),
        _claim("d", "s05", "x", "deployed a kernel rootkit on Exchange servers"),
    ]
    per, counts = baseline_citation_report(claims, chunks)
    assert per["a"]["outcome"] == "correct"
    assert per["b"]["outcome"] == "wrong_doc" and per["b"]["best_doc"] == "s05"
    assert per["c"]["outcome"] == "unknown_doc"
    assert per["d"]["outcome"] == "quote_not_found"
    assert counts == {"correct": 1, "wrong_doc": 1, "unknown_doc": 1, "quote_not_found": 1}


def test_normalize_doc_id_only_fixes_trivial_spellings() -> None:
    chunks = [_chunk("s01_cisa_aa25_239a", "text")]
    assert _normalize_doc_id("S01_CISA_AA25_239A.pdf", chunks) == "s01_cisa_aa25_239a"
    assert _normalize_doc_id("s02_other", chunks) == "s02_other"


# --- Vendor labels + final check -------------------------------------------------------------

def _det(cid: str, vendor: bool = False, names: list[str] | None = None) -> DeterministicCheckDetail:
    return DeterministicCheckDetail(
        claim_id=cid, quote_partial_ratio=100.0, quote_pass=True, mitre_valid=True, actor_alias_pass=True,
        deterministic_pass=True, vendor_name_only=vendor, reported_names=names or [],
    )


def test_vendor_label_uses_manifest_publisher_and_names() -> None:
    claim = _claim("v1", "s08_trend", "Earth Estries cleans its backdoor after each operation.", "cleaned its existing backdoor")
    meta = {"s08_trend": {"publisher": "Trend Micro", "names_used": "Earth Estries", "attribution": "contested"}}
    assert vendor_label(claim, _det("v1", True, ["earth estries"]), meta) == "Reported by Trend Micro under the name Earth Estries"
    assert vendor_label(claim, _det("v1", False), meta) is None


def test_final_check_statuses() -> None:
    ok_claim = _claim("c1", "s01", "Salt Typhoon modified router ACLs to add attacker IP addresses.", "modified router ACLs")
    hedged = _claim("c2", "s06", "Salt Typhoon likely pivots through trusted telecom infrastructure.", "likely conducted", n=2)
    vendor = _claim("c3", "s08", "Earth Estries regularly cleans its existing backdoor.", "cleaned its existing backdoor", n=3)
    dets = {"c1": _det("c1"), "c2": _det("c2"), "c3": _det("c3", True, ["earth estries"])}
    md = (
        "## 2. Tradecraft\n"
        "- Salt Typhoon modified router ACLs to add attacker IP addresses [s01, s01__chunk_01].\n"
        "- Salt Typhoon pivots through trusted telecom infrastructure [s06, s06__chunk_02].\n"
        "- Salt Typhoon regularly cleans its existing backdoor [s08, s08__chunk_03].\n"
        "- Salt Typhoon also operates a botnet of 5,000 hijacked home routers worldwide.\n"
        "- No verified claim addresses the actor's strategic intent or sponsorship.\n"
        "- Salt Typhoon modified router ACLs to add 200 attacker IP addresses [s01, s01__chunk_01].\n"
        "## Verified Source Receipts\n| a | b |\n"
    )
    rows, counts = final_check(md, [ok_claim, hedged, vendor], dets)
    status = [r["status"] for r in rows]
    assert status == ["ok", "hedge_upgrade", "vendor_unlabelled", "uncited", "gap_statement", "number_not_in_claim"]
    assert counts["total"] == 6
