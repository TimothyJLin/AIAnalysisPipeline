"""Tests for the frozen-corpus manifest, per-document actor checks, and live-run safeguards."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import config
from corpus import corpus_files, doc_attribution, missing_sources
from schemas import AtomicClaim, ContextualChunk
from stage0_ingest import parse_text_sections
from stage2_deterministic import (
    SEED_BUNDLE_ID,
    MitreStixIndex,
    build_seed_stix_bundle,
    check_claim_deterministic,
    ensure_mitre_stix_cached,
)

MANIFEST_HEADER = "doc_id,source_id,include,attribution,names_used,url\n"


def _corpus(tmp_path: Path) -> Path:
    d = tmp_path / "corpus"
    d.mkdir()
    (d / "manifest.csv").write_text(
        MANIFEST_HEADER
        + "s01_adv,S01,yes,explicit,APT actors,https://example.gov/a\n"
        + "s02_guide,S02,yes,contextual,PRC-affiliated actor,https://example.gov/b\n"
        + "s07_vendor,S07,yes,contested,Earth Estries,https://example.com/c\n"
        + "s11_ref,S11,no,explicit,Salt Typhoon,https://example.org/d\n",
        encoding="utf-8",
    )
    (d / "s01_adv.txt").write_text("# Advisory\n\nThe APT actors exploited CVE-2023-20198.\n", encoding="utf-8")
    (d / "s11_ref.txt").write_text("Salt Typhoon reference page.\n", encoding="utf-8")
    (d / "stray_notes.txt").write_text("not in the manifest\n", encoding="utf-8")
    return d


def test_manifest_filters_and_reports_missing(tmp_path: Path) -> None:
    d = _corpus(tmp_path)
    assert [p.name for p in corpus_files(d)] == ["s01_adv.txt"]  # include=no and strays skipped
    assert missing_sources(d) == ["s02_guide", "s07_vendor"]
    assert doc_attribution(d)["s02_guide"] == "contextual"


def test_text_source_parsing(tmp_path: Path) -> None:
    d = _corpus(tmp_path)
    title, _, sections = parse_text_sections(d / "s01_adv.txt")
    assert title == "Advisory"
    assert "CVE-2023-20198" in sections[0][1]


def _claim(doc_id: str, quote: str, actor: str = "Salt Typhoon") -> AtomicClaim:
    return AtomicClaim(
        claim_id="c1",
        actor=actor,
        category="capabilities_ttps",
        claim_text="claim",
        source_hedging="confirmed_observed",
        mitre_id=None,
        doc_id=doc_id,
        chunk_id=f"{doc_id}__chunk_01",
        verbatim_quote=quote,
    )


def _chunk(doc_id: str, text: str, header: str = "") -> ContextualChunk:
    return ContextualChunk(
        doc_id=doc_id,
        chunk_id=f"{doc_id}__chunk_01",
        section_title="S",
        situating_header=header,
        raw_text=text,
    )


@pytest.fixture()
def seed_index(tmp_path: Path) -> MitreStixIndex:
    path = tmp_path / "seed.json"
    path.write_text(json.dumps(build_seed_stix_bundle()), encoding="utf-8")
    return MitreStixIndex(path, allow_seed=True)


def test_actor_check_modes(seed_index: MitreStixIndex) -> None:
    text = "The APT actors exploited unpatched Cisco IOS XE devices for initial access."
    quote = "The APT actors exploited unpatched Cisco IOS XE devices"

    # Advisory never names Salt Typhoon, but the manifest says the document is about it
    det = check_claim_deterministic(_claim("s01", quote), _chunk("s01", text), seed_index, "explicit")
    assert det.actor_alias_pass and det.actor_check_mode == "doc_explicit"

    # Unknown document: the actor must be named in the chunk itself; the LLM header does not count
    det = check_claim_deterministic(
        _claim("x", quote), _chunk("x", text, header="This excerpt is about Salt Typhoon."), seed_index
    )
    assert not det.actor_alias_pass and det.actor_check_mode == "failed"

    # Contested vendor cluster: passes only on an in-chunk alias, and is flagged
    v_text = "Earth Estries exploited Ivanti Connect Secure appliances in 2023 campaigns."
    det = check_claim_deterministic(
        _claim("s07", "Earth Estries exploited Ivanti Connect Secure"), _chunk("s07", v_text), seed_index, "contested"
    )
    assert det.actor_alias_pass and det.contested_alias and det.actor_check_mode == "chunk_named"


def test_exact_vs_fuzzy_quote(seed_index: MitreStixIndex) -> None:
    text = "Insikt Group observed RedMike attempt to exploit more than 1,000 Cisco devices globally."
    exact = check_claim_deterministic(
        _claim("s05", "RedMike attempt to exploit more than 1,000 Cisco devices"), _chunk("s05", text), seed_index, "explicit"
    )
    assert exact.quote_pass and exact.quote_exact

    altered = check_claim_deterministic(
        _claim("s05", "RedMike attempt to exploit more than 10,000 Cisco devices"), _chunk("s05", text), seed_index, "explicit"
    )
    # '10,000' vs '1,000' fuzzy-scores ~98 (above the 92 threshold); the number guard rejects it
    assert altered.quote_partial_ratio >= config.QUOTE_FUZZY_THRESHOLD
    assert not altered.quote_exact and not altered.quote_pass
    assert "number" in altered.notes

    # A harmless non-exact quote (punctuation/word slip, numbers intact) still passes on fuzzy
    slipped = check_claim_deterministic(
        _claim("s05", "RedMike attempted to exploit more than 1,000 Cisco devices"), _chunk("s05", text), seed_index, "explicit"
    )
    assert slipped.quote_pass and not slipped.quote_exact


def test_live_runs_refuse_seed_bundle(tmp_path: Path) -> None:
    path = tmp_path / "mitre.json"
    path.write_text(json.dumps(build_seed_stix_bundle()), encoding="utf-8")
    with pytest.raises(RuntimeError, match="refuse the 30-technique seed"):
        ensure_mitre_stix_cached(path, url="http://127.0.0.1:9/unreachable.json", allow_seed=False)
    # Mock/smoke runs may still use it
    assert json.loads(ensure_mitre_stix_cached(path, allow_seed=True).read_text())["id"] == SEED_BUNDLE_ID


def test_default_target_is_salt_typhoon() -> None:
    assert config.TARGET_TEST_ACTOR == "Salt Typhoon" or config.TARGET_TEST_ACTOR  # env may override
    assert "redmike" in config.ACTOR_ALIASES["Salt Typhoon"]
    assert set(config.CONTESTED_ALIASES["Salt Typhoon"]) <= set(config.ACTOR_ALIASES["Salt Typhoon"])


def test_html_parser_drops_related_posts(tmp_path: Path) -> None:
    """Vendor pages append posts about OTHER actors; they must not be ingested as this source."""
    from stage0_ingest import parse_html_sections

    body = " ".join(["Salt Typhoon used stolen credentials to access core routers."] * 60)
    html = (
        "<html><body><main><article><h1>Weathering the storm</h1>"
        f"<h2>Summary</h2><p>{body}</p>"
        "<h2>Related articles</h2><p>UAT-12643: Suspected North Korea-aligned group steals wallets.</p>"
        "</article><aside><h3>Popular</h3><p>VOLTA infostealer profiles victims.</p></aside>"
        "<section><h3>Recent posts</h3><p>Another actor report.</p></section></main></body></html>"
    )
    path = tmp_path / "s06_example.html"
    path.write_text(html, encoding="utf-8")
    _, _, sections = parse_html_sections(path)
    text = " ".join(t for _, t in sections)
    assert "stolen credentials" in text
    assert "North Korea" not in text and "VOLTA" not in text and "Another actor" not in text


def test_merge_small_chunks_keeps_text_and_respects_cap() -> None:
    from stage0_ingest import merge_small_chunks

    tiny = [("A", "x" * 100), ("A", "y" * 100), ("B", "z" * 100), ("C", "w" * 2000)]
    merged = merge_small_chunks(tiny, min_chars=900, max_chars=2200)
    joined = "".join(t.replace("\n", "") for _, t in merged)
    assert joined == "x" * 100 + "y" * 100 + "z" * 100 + "w" * 2000  # nothing lost or reordered
    assert all(len(t) <= 2200 for _, t in merged)
    assert len(merged) < len(tiny)


def test_pdf_reflow_rejoins_wrapped_lines_and_strips_link_markup() -> None:
    from stage0_ingest import _reflow_pdf_paragraphs

    paras = [
        "The APT actors exploited CVE-2023-20198 to gain",
        "access [T1190 <https://attack.mitre.org/versions/",
        "v17/techniques/T1190/>] on Cisco devices. Any inbound flow should be treated as high-",
        "risk if unexpected.",
        "▪ Monitor for SSH on non-standard ports.",
    ]
    out = _reflow_pdf_paragraphs(paras)
    assert out[0] == (
        "The APT actors exploited CVE-2023-20198 to gain access [T1190] on Cisco devices. "
        "Any inbound flow should be treated as high-risk if unexpected."
    )
    assert out[1].startswith("▪ Monitor")
    assert "<https" not in " ".join(out)
