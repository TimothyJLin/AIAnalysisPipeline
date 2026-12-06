"""Comprehensive unit and end-to-end smoke tests for the CTI Receipts pipeline."""

from __future__ import annotations

import inspect
from pathlib import Path

import pymupdf
import numpy as np
import pytest

import config
from llm_client import MockCTILLMClient
from run_pipeline import run_baseline, run_eval, run_grounded
from schemas import AtomicClaim, ContextualChunk, DeterministicCheckDetail
from stage0_ingest import (
    ingest_file,
    parse_html_sections,
    parse_pdf_sections,
    parse_text_sections,
    strip_html_to_plain_text,
)
from stage2_deterministic import (
    MitreStixIndex,
    check_claim_deterministic,
    ensure_mitre_stix_cached,
)
from stage3_validate import BaseValidator, OpenWeightValidator, ZeroShotAPIValidator
from stage5_evaluate import compute_brier_score, compute_ece
from train_rlcr.make_synthetic_pairs import (
    assert_no_test_actor_leakage,
    generate_synthetic_pairs,
)
from train_rlcr.train_grpo_brier import (
    brier_reward_func,
    compute_brier_grpo_reward,
)


def test_strict_model_separation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CTI_ALLOW_SAME_FAMILY", "0")
    config.enforce_model_separation("openai/gpt-4o-mini", "anthropic/claude-3-5-sonnet-latest")
    with pytest.raises(ValueError, match="Strict model separation violated"):
        config.enforce_model_separation("openai/gpt-4o-mini", "openai/gpt-4o")


def test_html_and_pdf_ingest(tmp_path: Path) -> None:
    llm = MockCTILLMClient()
    txt_file = config.SYNTHETIC_FIXTURES_DIR / "cisa_aa23_144a_volt_typhoon_lotl.txt"
    title, _, sections = parse_text_sections(txt_file)
    assert "AA23-144a" in title
    assert len(sections) >= 3

    # Verify HTML + CSS tags are stripped cleanly to plain text
    html_sample = (
        "<html><head><style>body { color: red; }</style></head>"
        "<body><h1>Volt Typhoon HTML Sample</h1><h2>Capabilities</h2>"
        "<p>CISA observed Volt Typhoon invoking ntdsutil.exe (T1003.003).</p></body></html>"
    )
    stripped = strip_html_to_plain_text(html_sample)
    assert "color: red" not in stripped
    assert "<p>" not in stripped
    assert "Volt Typhoon HTML Sample" in stripped

    html_file = tmp_path / "sample.html"
    html_file.write_text(html_sample, encoding="utf-8")
    h_title, _, h_sections = parse_html_sections(html_file)
    assert h_title == "Volt Typhoon HTML Sample"
    assert len(h_sections) == 1
    assert "color: red" not in h_sections[0][1]

    # Build a synthetic 1-page PDF using PyMuPDF and verify PDF section parsing
    pdf_path = tmp_path / "sample_advisory.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "AA25-001a: Volt Typhoon PDF Advisory", fontsize=16)
    page.insert_text((72, 110), "Technical Capabilities", fontsize=14)
    page.insert_text(
        (72, 132),
        "CISA observed Volt Typhoon using ntdsutil.exe to dump NTDS.dit (T1003.003).",
        fontsize=10,
    )
    doc.save(pdf_path)
    doc.close()

    pdf_title, _, pdf_sections = parse_pdf_sections(pdf_path)
    assert "Volt Typhoon" in pdf_title
    assert len(pdf_sections) >= 1
    chunks = ingest_file(pdf_path, llm)
    assert len(chunks) >= 1
    assert "Volt Typhoon" in chunks[0].raw_text or "Volt Typhoon" in chunks[0].situating_header


def test_stage2_deterministic_checks(tmp_path: Path) -> None:
    stix_path = ensure_mitre_stix_cached(tmp_path / "mitre_test.json")
    mitre_idx = MitreStixIndex(stix_path)
    chunk = ContextualChunk(
        doc_id="doc1",
        chunk_id="doc1__chunk_01",
        section_title="Capabilities",
        situating_header="This excerpt describes Volt Typhoon activity observed by CISA. Confidence is high.",
        raw_text="Observed commands documented Volt Typhoon invoking ntdsutil.exe to dump NTDS.dit (T1003.003).",
    )

    good_claim = AtomicClaim(
        claim_id="c1",
        actor="Volt Typhoon",
        category="capabilities_ttps",
        claim_text="Volt Typhoon invoked ntdsutil.exe to dump NTDS.dit.",
        source_hedging="confirmed_observed",
        mitre_id="T1003.003",
        doc_id="doc1",
        chunk_id="doc1__chunk_01",
        verbatim_quote="Observed commands documented Volt Typhoon invoking ntdsutil.exe to dump NTDS.dit (T1003.003).",
    )
    assert check_claim_deterministic(good_claim, chunk, mitre_idx).deterministic_pass is True

    hallucinated_mitre = good_claim.model_copy(update={"mitre_id": "T1003.099"})
    assert check_claim_deterministic(hallucinated_mitre, chunk, mitre_idx).deterministic_pass is False

    deprecated_mitre = good_claim.model_copy(update={"mitre_id": "T1086"})
    assert check_claim_deterministic(deprecated_mitre, chunk, mitre_idx).deterministic_pass is False

    short_quote = good_claim.model_copy(update={"verbatim_quote": "ntdsutil.exe"})
    assert check_claim_deterministic(short_quote, chunk, mitre_idx).deterministic_pass is False

    wrong_actor = good_claim.model_copy(update={"actor": "Andariel"})
    assert check_claim_deterministic(wrong_actor, chunk, mitre_idx).deterministic_pass is False


def test_validator_isolation_and_openweight_parser() -> None:
    sig = inspect.signature(BaseValidator.validate_claim)
    assert list(sig.parameters.keys()) == ["self", "chunk", "claim", "det_detail"]

    llm = MockCTILLMClient()
    api_val = ZeroShotAPIValidator(llm=llm)
    ow_val = OpenWeightValidator(llm_fallback=llm)

    chunk = ContextualChunk(
        doc_id="doc1",
        chunk_id="doc1__chunk_01",
        section_title="Proxies",
        situating_header="This section covers Volt Typhoon infrastructure. It carries a 'likely' caveat.",
        raw_text="Volt Typhoon actors likely route traffic through compromised SOHO routers (T1090.002).",
    )
    distorted_claim = AtomicClaim(
        claim_id="c_dist",
        actor="Volt Typhoon",
        category="resources_infrastructure",
        claim_text="CISA confirmed Volt Typhoon routinely uses compromised SOHO routers.",
        source_hedging="confirmed_observed",
        mitre_id="T1090.002",
        doc_id="doc1",
        chunk_id="doc1__chunk_01",
        verbatim_quote="Volt Typhoon actors likely route traffic through compromised SOHO routers (T1090.002).",
    )
    det = DeterministicCheckDetail(
        claim_id="c_dist",
        quote_partial_ratio=100.0,
        quote_pass=True,
        mitre_valid=True,
        actor_alias_pass=True,
        deterministic_pass=True,
        notes="ok",
    )
    res_api = api_val.validate_claim(chunk, distorted_claim, det)
    res_ow = ow_val.validate_claim(chunk, distorted_claim, det)
    assert res_api.verdict == "DISTORTED"
    assert res_api.calibrated_prob < 0.5
    assert res_ow.verdict == "DISTORTED"


def test_rlcr_reward_and_synthetic_non_leakage(tmp_path: Path) -> None:
    # Exact reward checks: correctness + (1 - (p - y)^2)
    r_sup = compute_brier_grpo_reward(
        "<think>Exact match.</think><verdict>SUPPORTED</verdict><prob>1.00</prob>",
        "SUPPORTED",
    )
    assert pytest.approx(r_sup, abs=1e-6) == 2.0

    r_dist = compute_brier_grpo_reward(
        "<think>Hedging upgraded.</think><verdict>DISTORTED</verdict><prob>0.10</prob>",
        "DISTORTED",
    )
    assert pytest.approx(r_dist, abs=1e-6) == 1.0 + (1.0 - 0.01)

    r_bad_format = compute_brier_grpo_reward("No tags here", "SUPPORTED")
    assert r_bad_format == -0.5

    batch_scores = brier_reward_func(
        completions=[
            [{"content": "<think>ok</think><verdict>UNSUPPORTED</verdict><prob>0.0</prob>"}]
        ],
        true_label=["UNSUPPORTED"],
    )
    assert pytest.approx(batch_scores[0], abs=1e-6) == 2.0

    # Synthetic pair generation on raw_train/ must have zero leakage of the target test actor
    out_jsonl = tmp_path / "pairs.jsonl"
    pairs = generate_synthetic_pairs(
        train_dir=config.RAW_TRAIN_DIR,
        output_path=out_jsonl,
        llm=MockCTILLMClient(),
    )
    assert len(pairs) >= 9
    target = config.TARGET_TEST_ACTOR.lower()
    assert all(target not in p["prompt"].lower() for p in pairs)

    leaked_chunk = ContextualChunk(
        doc_id="bad",
        chunk_id="bad_1",
        section_title="Leak",
        situating_header=f"Mentions {config.TARGET_TEST_ACTOR}.",
        raw_text=f"{config.TARGET_TEST_ACTOR} activity.",
    )
    with pytest.raises(ValueError, match="Data leakage detected"):
        assert_no_test_actor_leakage([leaked_chunk])


def test_end_to_end_pipeline_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    artifacts_dir = tmp_path / "artifacts"
    human_csv = tmp_path / "human_eval_template.csv"
    stix_path = tmp_path / "mitre_enterprise.json"

    monkeypatch.setattr(config, "ARTIFACTS_DIR", artifacts_dir)
    monkeypatch.setattr(config, "HUMAN_EVAL_CSV_PATH", human_csv)
    monkeypatch.setattr(config, "MITRE_STIX_PATH", stix_path)

    llm = MockCTILLMClient()
    fixtures = config.SYNTHETIC_FIXTURES_DIR  # hand-written stand-ins: smoke test only
    actor = "Volt Typhoon"
    grounded = run_grounded(actor=actor, input_dir=fixtures, llm=llm)
    baseline = run_baseline(actor=actor, input_dir=fixtures, llm=llm)
    assert grounded.backend == "mock" and baseline.backend == "mock"

    # Mock bundles must not be evaluated unless explicitly allowed
    with pytest.raises(SystemExit, match="Refusing to evaluate"):
        run_eval(actor=actor, input_dir=fixtures, llm=llm)

    # Without human labels, calibration metrics are absent, not computed against the validator
    report = run_eval(actor=actor, input_dir=fixtures, llm=llm, allow_mock=True)
    assert "WARNING" in report
    assert report["grounded"]["brier_score"] is None
    assert report["grounded"]["n_human_labeled"] == 0

    assert (artifacts_dir / "grounded_profile.md").exists()
    assert (artifacts_dir / "baseline_profile.md").exists()
    assert human_csv.exists()
    assert grounded.profile_markdown.strip() != ""

    # Fill human labels for every row, then calibration metrics appear and use them
    import csv as _csv

    rows = list(_csv.DictReader(human_csv.open(encoding="utf-8")))
    for r in rows:
        r["human_verdict"] = "SUPPORTED"
    with human_csv.open("w", encoding="utf-8", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    report = run_eval(actor=actor, input_dir=fixtures, llm=llm, allow_mock=True)
    assert report["grounded"]["n_human_labeled"] == report["grounded"]["total_claims"]
    assert report["grounded"]["brier_score"] is not None
    assert report["grounded"]["human_supported_rate"] == 1.0
    assert (artifacts_dir / "reliability_curve.png").stat().st_size > 1000

    # Sanity-check single-class Brier helper
    assert compute_brier_score(np.array([1, 1]), np.array([0.9, 0.9])) < 0.02
    assert compute_ece(np.array([1, 0]), np.array([0.9, 0.1]), n_bins=5) < 0.15


def test_stage0_stage1_checkpoint_reuse_and_mock_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import run_pipeline

    artifacts_dir = tmp_path / "artifacts"
    human_csv = tmp_path / "human_eval_template.csv"
    stix_path = tmp_path / "mitre_enterprise.json"
    monkeypatch.setattr(config, "ARTIFACTS_DIR", artifacts_dir)
    monkeypatch.setattr(config, "HUMAN_EVAL_CSV_PATH", human_csv)
    monkeypatch.setattr(config, "MITRE_STIX_PATH", stix_path)

    llm = MockCTILLMClient()
    fixtures = config.SYNTHETIC_FIXTURES_DIR
    actor = "Volt Typhoon"

    # First run creates Stage 0 & Stage 1 checkpoints
    b1 = run_grounded(actor=actor, input_dir=fixtures, llm=llm)
    s0_cache = artifacts_dir / "stage0_chunks_cache.json"
    s1_cache = artifacts_dir / "stage1_raw_claims_cache.json"
    assert s0_cache.exists()
    assert s1_cache.exists()

    # Second run with reuse_extractions=True must NOT invoke ingest_directory or extract_all_claims_with_stats
    def _boom(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("Should have reused Stage 0/1 checkpoint!")

    monkeypatch.setattr(run_pipeline, "ingest_directory", _boom)
    monkeypatch.setattr(run_pipeline, "extract_all_claims_with_stats", _boom)

    b2 = run_grounded(actor=actor, input_dir=fixtures, llm=llm, reuse_extractions=True)
    assert len(b2.claims) == len(b1.claims)

    # Baseline also reuses Stage 0 chunks checkpoint without calling ingest_directory
    b_base = run_baseline(actor=actor, input_dir=fixtures, llm=llm, reuse_extractions=True)
    assert len(b_base.chunks) == len(b1.chunks)

    # Guard: mock checkpoints must never be reused when require_live=True
    assert run_pipeline._load_stage0_cache(actor, fixtures, "mock", require_live=True) is None
    assert run_pipeline._load_stage1_cache(actor, fixtures, "live", require_live=True) is None
