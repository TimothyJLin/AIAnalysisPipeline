"""Tests for Stage 1 'So-What?' filtering, multi-receipt pruning, Stage 2.5 consolidation, and 5-section synthesis."""

from __future__ import annotations

import json
from pathlib import Path

import config
from llm_client import MockCTILLMClient
from schemas import AtomicClaim, ContextualChunk, DeterministicCheckDetail, SourceReceipt
from stage1_extract import extract_claims_from_chunk, is_non_capability_chunk
from stage2_deterministic import (
    MitreStixIndex,
    audit_and_prune_claim_receipts,
    build_seed_stix_bundle,
)
from stage2_5_consolidate import consolidate_claims
from stage3_validate import ZeroShotAPIValidator
from stage4_synthesize import synthesize_grounded_profile


def test_source_receipt_and_legacy_category_coercion() -> None:
    legacy = AtomicClaim(
        claim_id="leg_1",
        actor="Volt Typhoon",
        category="capabilities_ttps",  # type: ignore[arg-type]
        claim_text="Volt Typhoon uses ntdsutil.exe.",
        source_hedging="confirmed_observed",
        mitre_id="T1003.003",
        doc_id="doc1",
        chunk_id="doc1__chunk_01",
        verbatim_quote="Volt Typhoon invoked ntdsutil.exe to dump NTDS.dit.",
    )
    assert legacy.category == "operational_tradecraft_ttps"
    assert len(legacy.receipts) == 1
    assert legacy.primary_quote == "Volt Typhoon invoked ntdsutil.exe to dump NTDS.dit."


def test_stage1_skips_boilerplate_mitigations_iocs_and_enforces_cap() -> None:
    llm = MockCTILLMClient()

    mitigation_chunk = ContextualChunk(
        doc_id="s02",
        chunk_id="s02__chunk_01",
        section_title="Mitigations and Patching Recommendations",
        situating_header="Defensive recommendations.",
        raw_text=(
            "Organizations should apply patches immediately and enable MFA across all accounts. "
            "Network defenders should implement network segmentation and review firewall logs weekly."
        ),
    )
    assert is_non_capability_chunk(mitigation_chunk, "Salt Typhoon")[0] is True
    assert extract_claims_from_chunk(mitigation_chunk, "Salt Typhoon", llm) == []

    ioc_chunk = ContextualChunk(
        doc_id="s05",
        chunk_id="s05__chunk_09",
        section_title="Indicators of Compromise (IoCs)",
        situating_header="IoC table.",
        raw_text=(
            "192.0.2.10 198.51.100.25 203.0.113.42 "
            "deadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeef "
            "cafebabecafebabecafebabecafebabecafebabecafebabecafebabecafebabe"
        ),
    )
    assert is_non_capability_chunk(ioc_chunk, "Salt Typhoon")[0] is True

    cap_chunk = ContextualChunk(
        doc_id="s01",
        chunk_id="s01__chunk_02",
        section_title="Operational Tradecraft",
        situating_header="Salt Typhoon TTPs.",
        raw_text=(
            "Salt Typhoon exploited Ivanti Connect Secure CVE-2024-21887 (T1190). "
            "The actors modified router ACLs and disabled logging (T1070.001). "
            "The actors likely route C2 traffic through compromised VPS servers (T1090). "
            "Confirmed victims include telecommunications providers in North America."
        ),
    )
    assert is_non_capability_chunk(cap_chunk, "Salt Typhoon")[0] is False
    extracted = extract_claims_from_chunk(cap_chunk, "Salt Typhoon", llm)
    assert 1 <= len(extracted) <= config.MAX_CLAIMS_PER_CHUNK


def test_stage2_pruning_and_stage2_5_consolidation_range(tmp_path: Path) -> None:
    stix_path = tmp_path / "seed.json"
    stix_path.write_text(json.dumps(build_seed_stix_bundle()), encoding="utf-8")
    idx = MitreStixIndex(stix_path, allow_seed=True)

    c1 = ContextualChunk(
        doc_id="s01",
        chunk_id="s01__c1",
        section_title="Tradecraft",
        situating_header="Salt Typhoon",
        raw_text="Salt Typhoon used STOWAWAY multi-hop proxy tools for C2 relays across compromised routers.",
    )
    c2 = ContextualChunk(
        doc_id="s06",
        chunk_id="s06__c1",
        section_title="Infrastructure",
        situating_header="Salt Typhoon",
        raw_text="Private sector reporting suggests Salt Typhoon may leverage STOWAWAY proxies for C2 traffic.",
    )
    chunks_by_id = {"s01__c1": c1, "s06__c1": c2}

    multi_claim = AtomicClaim(
        claim_id="m1",
        actor="Salt Typhoon",
        category="infrastructure_resources",
        claim_text="Salt Typhoon uses STOWAWAY proxies for multi-hop C2.",
        source_hedging="likely",
        mitre_id="T1090",
        receipts=[
            SourceReceipt(
                doc_id="s01",
                chunk_id="s01__c1",
                verbatim_quote="Salt Typhoon used STOWAWAY multi-hop proxy tools for C2 relays",
                source_attribution="authoring_agency_confirmed",
            ),
            SourceReceipt(
                doc_id="s06",
                chunk_id="s06__c1",
                verbatim_quote="completely fabricated non-existent quote from nowhere",
                source_attribution="industry_partner_reported",
            ),
        ],
    )
    pruned, det = audit_and_prune_claim_receipts(
        multi_claim, chunks_by_id, idx, {"s01": "explicit", "s06": "explicit"}
    )
    assert det.deterministic_pass is True
    assert det.valid_receipt_count == 1
    assert len(pruned.all_receipts()) == 1

    # Build 60 diverse surviving claims and confirm Stage 2.5 consolidates into [25, 40]
    cats = [
        "strategic_intent",
        "initial_access_exploitation",
        "operational_tradecraft_ttps",
        "infrastructure_resources",
        "victimology_targeting",
        "evidence_gaps_constraints",
    ]
    mitres = [None, "T1190", "T1078", "T1090", "T1070.001", None]
    synthetic_claims: list[AtomicClaim] = []
    synthetic_det: dict[str, DeterministicCheckDetail] = {}
    for i in range(60):
        cat = cats[i % len(cats)]
        mid = mitres[i % len(mitres)]
        doc_id = "s01" if i % 2 == 0 else "s06"
        cid = f"raw_{i:02d}"
        hedging = "confirmed_observed" if i % 3 != 0 else "likely"
        attrib = "authoring_agency_confirmed" if i % 2 == 0 else "industry_partner_reported"
        quote = f"Salt Typhoon demonstrated capability pattern number {i} in {cat} activity."
        synthetic_claims.append(
            AtomicClaim(
                claim_id=cid,
                actor="Salt Typhoon",
                category=cat,  # type: ignore[arg-type]
                claim_text=f"Salt Typhoon executes capability {i} within {cat} operations.",
                source_hedging=hedging,  # type: ignore[arg-type]
                mitre_id=mid,
                receipts=[
                    SourceReceipt(
                        doc_id=doc_id,
                        chunk_id=f"{doc_id}__chunk_{i:02d}",
                        verbatim_quote=quote,
                        source_attribution=attrib,  # type: ignore[arg-type]
                    )
                ],
            )
        )
        synthetic_det[cid] = DeterministicCheckDetail(
            claim_id=cid,
            quote_partial_ratio=100.0,
            quote_pass=True,
            mitre_valid=True,
            actor_alias_pass=True,
            deterministic_pass=True,
            valid_receipt_count=1,
            total_receipt_count=1,
        )

    consolidated = consolidate_claims(
        claims=synthetic_claims,
        det_details=synthetic_det,
        actor="Salt Typhoon",
        llm=MockCTILLMClient(),
        mode="llm",
    )
    assert config.CONSOLIDATED_MIN_CLAIMS <= len(consolidated) <= config.CONSOLIDATED_MAX_CLAIMS
    assert all(1 <= len(c.all_receipts()) <= config.MAX_RECEIPTS_PER_CLAIM for c in consolidated)


def test_stage3_catches_consolidation_scope_exaggeration_and_stage4_five_sections() -> None:
    llm = MockCTILLMClient()
    validator = ZeroShotAPIValidator(llm=llm)

    ch1 = ContextualChunk(
        doc_id="s01",
        chunk_id="s01__c1",
        section_title="Exploitation",
        situating_header="Salt Typhoon",
        raw_text="Salt Typhoon exploited CVE-2023-20198 in observed router intrusions.",
    )
    ch2 = ContextualChunk(
        doc_id="s06",
        chunk_id="s06__c2",
        section_title="Analysis",
        situating_header="Salt Typhoon",
        raw_text="In one compromise, Salt Typhoon modified ACL configurations on a Cisco device.",
    )
    exaggerated = AtomicClaim(
        claim_id="cap_exag",
        actor="Salt Typhoon",
        category="initial_access_exploitation",
        claim_text="Salt Typhoon routinely across all victims exploits CVE-2023-20198 and modifies ACLs.",
        source_hedging="confirmed_observed",
        mitre_id="T1190",
        receipts=[
            SourceReceipt(doc_id="s01", chunk_id="s01__c1", verbatim_quote="Salt Typhoon exploited CVE-2023-20198 in observed router intrusions."),
            SourceReceipt(doc_id="s06", chunk_id="s06__c2", verbatim_quote="In one compromise, Salt Typhoon modified ACL configurations on a Cisco device."),
        ],
    )
    det = DeterministicCheckDetail(
        claim_id="cap_exag",
        quote_partial_ratio=100.0,
        quote_pass=True,
        mitre_valid=True,
        actor_alias_pass=True,
        deterministic_pass=True,
        valid_receipt_count=2,
        total_receipt_count=2,
    )
    res = validator.validate_consolidated_claim([ch1, ch2], exaggerated, det)
    assert res.verdict == "DISTORTED"

    # Verify 5-section executive synthesis structure
    clean_claim = exaggerated.model_copy(
        update={
            "claim_id": "cap_clean",
            "claim_text": "Salt Typhoon exploited CVE-2023-20198 and modified router ACL configurations.",
        }
    )
    clean_res = validator.validate_consolidated_claim([ch1, ch2], clean_claim, det)
    assert clean_res.verdict == "SUPPORTED"
    md = synthesize_grounded_profile("Salt Typhoon", [(clean_claim, clean_res)], llm)
    for heading in (
        "## 1. Strategic Intent",
        "## 2. Initial Access & Exploitation",
        "## 3. Operational Tradecraft & TTPs",
        "## 4. Infrastructure & Resources",
        "## 5. Victimology & Targeting",
        "## 6. Evidence Gaps & Constraints",
    ):
        assert heading in md
    assert "_No verified claims met the survival threshold in this category._" in md
    assert clean_claim.claim_text in md
    assert "[s01, s01__c1]" in md
    assert "[s06, s06__c2]" in md
    assert "## Verified Source Receipts" in md


def test_merge_modes_dedupe_keeps_original_wording_and_off_passes_through() -> None:
    from schemas import AtomicClaim, DeterministicCheckDetail, SourceReceipt

    def mk(cid: str, text: str, hedge: str, doc: str, quote: str) -> AtomicClaim:
        r = SourceReceipt(doc_id=doc, chunk_id=f"{doc}_c1", verbatim_quote=quote)
        return AtomicClaim(
            claim_id=cid, actor="Salt Typhoon", category="initial_access_exploitation",
            claim_text=text, source_hedging=hedge, mitre_id=None, receipts=[r],
            doc_id=doc, chunk_id=r.chunk_id, verbatim_quote=quote,
        )

    claims = [
        mk("a", "Salt Typhoon exploited Cisco IOS XE CVE-2023-20198 on edge routers.", "confirmed_observed", "S01", "exploited CVE-2023-20198 in Cisco IOS XE"),
        mk("b", "Salt Typhoon likely exploited Cisco IOS XE CVE-2023-20198 on edge routers.", "likely", "S04", "likely exploited CVE-2023-20198 against IOS XE"),
        mk("c", "The actor modified router ACLs to whitelist attacker IP addresses.", "confirmed_observed", "S01", "modified ACLs to add IP addresses"),
    ]
    det = {
        c.claim_id: DeterministicCheckDetail(
            claim_id=c.claim_id, quote_partial_ratio=100.0, quote_pass=True, quote_exact=True,
            mitre_valid=True, actor_alias_pass=True, deterministic_pass=True,
            valid_receipt_count=1, total_receipt_count=1,
        )
        for c in claims
    }
    llm = MockCTILLMClient()
    off = consolidate_claims(claims, det, "Salt Typhoon", llm, mode="off")
    assert [c.claim_id for c in off] == ["a", "b", "c"]

    deduped = consolidate_claims(claims, det, "Salt Typhoon", llm, mode="dedupe")
    assert len(deduped) == 2
    texts = {c.claim_text for c in deduped}
    # Near-duplicates collapse onto the more cautious wording, verbatim, with both sources attached.
    assert claims[1].claim_text in texts and claims[2].claim_text in texts
    merged = next(c for c in deduped if c.claim_text == claims[1].claim_text)
    assert merged.source_hedging == "likely"
    assert merged.receipts[0].doc_id == "S04"
    assert {r.doc_id for r in merged.all_receipts()} == {"S01", "S04"}


def test_stage1_blocks_front_matter_intake_forms_and_mitigation_stubs() -> None:
    from stage1_extract import is_junk_sentence_or_claim

    llm = MockCTILLMClient()
    banner = "Last Revised: September 03, 2025 Alert Code: AA25-239A Related topics: Cybersecurity Best Practices."
    form_line = (
        "Date, time, and location of the incident; Number of people affected; "
        "Name of the submitting company or organization; and Designated point of contact."
    )
    stub_line = "Suggested configuration changes to mitigate described issues."

    assert is_junk_sentence_or_claim(banner) is True
    assert is_junk_sentence_or_claim(form_line) is True
    assert is_junk_sentence_or_claim(stub_line) is True
    assert is_junk_sentence_or_claim("Salt Typhoon exploited Cisco IOS XE CVE-2023-20198 on edge routers.") is False
    assert is_junk_sentence_or_claim("Exploitation of zero-day vulnerabilities has not been observed to date.") is False

    banner_chunk = ContextualChunk(
        doc_id="s01_cisa_aa25_239a",
        chunk_id="s01_cisa_aa25_239a__chunk_01",
        section_title="Countering Chinese State-Sponsored Actors",
        situating_header="Document metadata header.",
        raw_text=f"{banner} Critical Infrastructure Security and Resilience.",
    )
    assert is_non_capability_chunk(banner_chunk, "Salt Typhoon")[0] is True
    assert extract_claims_from_chunk(banner_chunk, "Salt Typhoon", llm) == []

    intake_chunk = ContextualChunk(
        doc_id="s01_cisa_aa25_239a",
        chunk_id="s01_cisa_aa25_239a__chunk_155",
        section_title="Cybersecurity and Infrastructure Security Agency (CISA)",
        situating_header="Reporting contact section.",
        raw_text=(
            "U.S. organizations are encouraged to report suspicious or criminal activity related to "
            f"information in this advisory to CISA via its Incident Reporting System. {form_line}"
        ),
    )
    assert is_non_capability_chunk(intake_chunk, "Salt Typhoon")[0] is True
    assert extract_claims_from_chunk(intake_chunk, "Salt Typhoon", llm) == []

    mixed_chunk = ContextualChunk(
        doc_id="s06_talos_weathering_storm",
        chunk_id="s06_talos_weathering_storm__chunk_05",
        section_title="Hardening and Observations",
        situating_header="Mixed technical observations and mitigation heading.",
        raw_text=(
            f"{stub_line} "
            "Salt Typhoon actors leveraged compromised TACACS accounts and modified router ACLs to persist."
        ),
    )
    extracted = extract_claims_from_chunk(mixed_chunk, "Salt Typhoon", llm)
    assert len(extracted) == 1
    assert "Suggested configuration changes" not in extracted[0].claim_text
    assert "modified router ACLs" in extracted[0].claim_text


def test_stage4_zero_rewrite_deterministic_assembly_never_calls_llm() -> None:
    from schemas import ValidationResult

    class _NoCallLLM:
        def synthesize_grounded_profile(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            raise AssertionError("Stage 4 must assemble deterministically without LLM rewriting")

    low_claim = AtomicClaim(
        claim_id="c_low",
        actor="Salt Typhoon",
        category="operational_tradecraft_ttps",
        claim_text="Salt Typhoon likely uses living-off-the-land binaries on compromised routers.",
        source_hedging="likely",
        mitre_id="T1070",
        receipts=[SourceReceipt(doc_id="s08_trend", chunk_id="s08_trend__chunk_03", verbatim_quote="likely uses living-off-the-land")],
    )
    high_claim = AtomicClaim(
        claim_id="c_high",
        actor="Salt Typhoon",
        category="operational_tradecraft_ttps",
        claim_text="Salt Typhoon captured TACACS and RADIUS traffic across edge devices.",
        source_hedging="confirmed_observed",
        mitre_id="T1040",
        receipts=[SourceReceipt(doc_id="s06_talos", chunk_id="s06_talos__chunk_02", verbatim_quote="captured TACACS and RADIUS")],
    )
    pairs = [
        (
            low_claim,
            ValidationResult(
                claim_id="c_low", deterministic_pass=True, verdict="SUPPORTED", calibrated_prob=0.78, rationale="supported"
            ),
        ),
        (
            high_claim,
            ValidationResult(
                claim_id="c_high", deterministic_pass=True, verdict="SUPPORTED", calibrated_prob=0.96, rationale="supported"
            ),
        ),
    ]
    det = {
        "c_low": DeterministicCheckDetail(
            claim_id="c_low", quote_partial_ratio=100.0, quote_pass=True, mitre_valid=True,
            actor_alias_pass=True, deterministic_pass=True, vendor_name_only=True, reported_names=["earth estries"],
        ),
        "c_high": DeterministicCheckDetail(
            claim_id="c_high", quote_partial_ratio=100.0, quote_pass=True, mitre_valid=True,
            actor_alias_pass=True, deterministic_pass=True,
        ),
    }
    meta = {"s08_trend": {"publisher": "Trend Micro", "names_used": "Earth Estries"}}

    md_no_llm = synthesize_grounded_profile("Salt Typhoon", pairs, det_details=det, doc_meta=meta)
    md_stub = synthesize_grounded_profile("Salt Typhoon", pairs, llm=_NoCallLLM(), det_details=det, doc_meta=meta)  # type: ignore[arg-type]
    assert md_no_llm == md_stub
    assert md_stub.index(high_claim.claim_text) < md_stub.index(low_claim.claim_text)
    assert "Reported by Trend Micro under the name Earth Estries:" in md_stub
    assert "(`T1040`)" in md_stub
    assert "(hedging=confirmed_observed, p=0.96)" in md_stub
    assert "[s06_talos, s06_talos__chunk_02]" in md_stub
    assert "## Verified Source Receipts" in md_stub


def test_semantic_offline_bucketing_and_doc_id_first_baseline_matching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from stage2_5_consolidate import _EMBEDDING_MODEL_SINGLETON
    from stage4_synthesize import _match_best_chunk

    monkeypatch.setenv("CTI_OFFLINE_EMBEDDINGS", "1")
    _EMBEDDING_MODEL_SINGLETON.clear()

    def _mk(cid: str, text: str, mitre: str | None, doc: str) -> AtomicClaim:
        r = SourceReceipt(doc_id=doc, chunk_id=f"{doc}__chunk_01", verbatim_quote=text[:30])
        return AtomicClaim(
            claim_id=cid,
            actor="Salt Typhoon",
            category="operational_tradecraft_ttps",
            claim_text=text,
            source_hedging="confirmed_observed",
            mitre_id=mitre,
            receipts=[r],
            doc_id=doc,
            chunk_id=r.chunk_id,
            verbatim_quote=r.verbatim_quote,
        )

    c_dup1 = _mk("c1", "Salt Typhoon modified router ACL configurations to permit access.", "T1070.001", "s01")
    c_dup2 = _mk("c2", "Salt Typhoon modified router ACL configurations to allow access.", "T1070.001", "s05")
    c_diff_mitre = _mk("c3", "Salt Typhoon modified router ACL configurations to permit access.", "T1562", "s06")
    c_contested = _mk("c4", "Salt Typhoon modified router ACL configurations to permit access.", "T1070.001", "s08")

    det = {
        c.claim_id: DeterministicCheckDetail(
            claim_id=c.claim_id,
            quote_partial_ratio=100.0,
            quote_pass=True,
            quote_exact=True,
            mitre_valid=True,
            actor_alias_pass=True,
            deterministic_pass=True,
            contested_alias=(c.claim_id == "c4"),
            valid_receipt_count=1,
            total_receipt_count=1,
        )
        for c in (c_dup1, c_dup2, c_diff_mitre, c_contested)
    }
    merged = consolidate_claims([c_dup1, c_dup2, c_diff_mitre, c_contested], det, "Salt Typhoon", MockCTILLMClient(), mode="dedupe")
    # c1 + c2 share (category, T1070.001, contested=False) -> merge; c3 (T1562) & c4 (contested=True) stay separate.
    assert len(merged) == 3

    # Fair doc_id-first chunk matching for baseline claims
    ch_cisa = ContextualChunk(
        doc_id="s01_cisa_aa25_239a",
        chunk_id="s01_cisa_aa25_239a__chunk_08",
        section_title="Exploitation",
        situating_header="CISA advisory.",
        raw_text="Salt Typhoon exploited Cisco routers for persistent access.",
    )
    ch_contested = ContextualChunk(
        doc_id="s08_trend_earth_estries_2023",
        chunk_id="s08_trend_earth_estries_2023__chunk_04",
        section_title="Backdoor",
        situating_header="Trend report.",
        raw_text="Earth Estries exploited Cisco routers and deployed GhostSpider backdoors for persistent access.",
    )
    baseline_cisa_claim = AtomicClaim(
        claim_id="b1",
        actor="Salt Typhoon",
        category="initial_access_exploitation",
        claim_text="Salt Typhoon exploited Cisco routers for persistent access.",
        source_hedging="confirmed_observed",
        doc_id="AA25-239A",
        chunk_id="",
        verbatim_quote="exploited Cisco routers for persistent access",
        receipts=[SourceReceipt(doc_id="AA25-239A", chunk_id="", verbatim_quote="exploited Cisco routers for persistent access")],
    )
    matched = _match_best_chunk(baseline_cisa_claim, [ch_contested, ch_cisa])
    assert matched is not None and matched.doc_id == "s01_cisa_aa25_239a"

    # Unrecognized/empty doc_id falls back corpus-wide
    unknown_claim = baseline_cisa_claim.model_copy(
        update={
            "doc_id": "",
            "verbatim_quote": "deployed GhostSpider backdoors",
            "receipts": [SourceReceipt(doc_id="", chunk_id="", verbatim_quote="deployed GhostSpider backdoors")],
        }
    )
    fallback = _match_best_chunk(unknown_claim, [ch_cisa, ch_contested])
    assert fallback is not None and fallback.doc_id == "s08_trend_earth_estries_2023"
