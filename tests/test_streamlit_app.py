"""Structural, syntax, and evaluation-helper tests for the Streamlit UI (app.py)."""

from __future__ import annotations

import ast
import py_compile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

import config
from llm_client import MockCTILLMClient
from run_pipeline import run_baseline, run_grounded
from schemas import PipelineRunBundle
from stage4_synthesize import build_comparison_table_html, format_paragraph_with_bold_quote, pretty_doc_ref
from stage5_evaluate import build_side_by_side_reliability_figure, compute_cohen_kappa


def test_app_syntax_and_required_streamlit_patterns() -> None:
    app_path = config.BASE_DIR / "app.py"
    py_compile.compile(str(app_path), doraise=True)

    source = app_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    assert isinstance(tree, ast.Module)

    assert "import pandas as pd" in source
    assert "import streamlit as st" in source
    assert "@st.cache_data" in source
    assert "st.status(" in source
    assert "st.tabs(" in source
    assert "config.sync_streamlit_secrets()" in source
    assert "ensure_default_cached_bundles" in source
    assert "Pipeline Walkthrough" in source
    assert "Test Prompt & Input Corpus Preview" in source
    assert "How the pipeline works" in source
    assert "5 · Compare" in source
    assert "4 · Report" in source
    assert "2 · Check" in source
    assert "3 · Verify" in source
    assert "Merge similar claims" in source
    assert "Tracing excerpt: " in source
    assert "SOURCE PARAGRAPH" in source
    assert "2.5 · Dedupe" in source
    assert "capability chunks kept" in source
    assert "zero LLM rewriting" in source
    assert "Attached SourceReceipts" in source
    assert "pretty_doc_ref" in source
    assert "View 2-sentence situating note" in source
    assert "All Categories" in source
    assert "Show top 20" in source
    assert "Side-by-Side Written Profiles" in source
    assert "Pipeline Brier (checker-graded)" not in source
    assert "Baseline Brier (checker-graded)" not in source
    assert "FrozenNLICrossEncoderValidator" in source
    assert "nli_cross_encoder" in source
    assert "Receipt Cards (Recommended)" in source
    assert "Post-Hoc Out-of-Fold Brier Calibration" in source
    assert "run_brier_calibrator_from_human_csv" in source
    assert "_render_pipeline_section_header" in source
    assert "_render_macro_banner" in source
    assert "_render_stage_section_card" in source
    assert "Extract claims" in source
    assert "AI checker" in source
    assert "font-size:0.82rem" in source
    assert "One stage at a time" not in source
    assert "All stages on one page" not in source

    # Verify all stage options and absence of raw SVG diagram blocks
    for stage_box in (
        "Split into chunks",
        "Extract claims",
        "Code check",
        "Merge similar claims",
        "AI checker",
        "Assemble report",
        "5 · Compare",
    ):
        assert stage_box in source
    assert "<svg" not in source

    assert "Blind Human Annotation Studio" in source
    assert "Calibration & Ablation Metrics" in source


def test_auto_bundle_bootstrap_populates_missing_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifacts_dir = tmp_path / "artifacts"
    human_csv = tmp_path / "human_eval_template.csv"
    stix_path = tmp_path / "mitre_enterprise.json"

    monkeypatch.setattr(config, "ARTIFACTS_DIR", artifacts_dir)
    monkeypatch.setattr(config, "HUMAN_EVAL_CSV_PATH", human_csv)
    monkeypatch.setattr(config, "MITRE_STIX_PATH", stix_path)

    mock_llm = MockCTILLMClient()
    run_grounded(actor="Volt Typhoon", input_dir=config.SYNTHETIC_FIXTURES_DIR, llm=mock_llm)
    run_baseline(actor="Volt Typhoon", input_dir=config.SYNTHETIC_FIXTURES_DIR, llm=mock_llm)

    grounded_path = artifacts_dir / "grounded_bundle.json"
    baseline_path = artifacts_dir / "baseline_bundle.json"
    assert grounded_path.exists()
    assert baseline_path.exists()
    assert human_csv.exists()

    g_bundle = PipelineRunBundle.model_validate_json(grounded_path.read_text(encoding="utf-8"))
    b_bundle = PipelineRunBundle.model_validate_json(baseline_path.read_text(encoding="utf-8"))
    assert g_bundle.backend == "mock"
    assert b_bundle.backend == "mock"
    assert len(g_bundle.claims) > 0
    assert len(b_bundle.claims) > 0


def test_sync_streamlit_secrets_fallback() -> None:
    status = config.sync_streamlit_secrets()
    assert isinstance(status, dict)
    assert "OPENAI_API_KEY" in status
    assert "ANTHROPIC_API_KEY" in status
    assert "GEMINI_API_KEY" in status


def test_cohen_kappa_and_side_by_side_reliability_figure() -> None:
    assert (
        compute_cohen_kappa(
            ["SUPPORTED", "DISTORTED", "UNSUPPORTED"],
            ["SUPPORTED", "DISTORTED", "UNSUPPORTED"],
        )
        == 1.0
    )
    assert compute_cohen_kappa(["SUPPORTED", "SUPPORTED"], ["SUPPORTED", "SUPPORTED"]) == 1.0
    assert compute_cohen_kappa([], []) == 0.0

    fig = build_side_by_side_reliability_figure(
        grounded_y=np.array([1, 1, 0, 1]),
        grounded_probs=np.array([0.95, 0.92, 0.15, 0.90]),
        baseline_y=np.array([1, 0, 0, 1]),
        baseline_probs=np.array([0.95, 0.91, 0.89, 0.93]),
    )
    try:
        assert len(fig.axes) == 2
        assert fig.axes[0].get_title() == "Naive Single-Prompt Baseline"
        assert fig.axes[1].get_title() == "Grounded & Calibrated Validator"
    finally:
        plt.close(fig)


def test_comparison_table_wraps_and_bolds_quote_inside_paragraph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "ARTIFACTS_DIR", tmp_path / "artifacts")
    monkeypatch.setattr(config, "HUMAN_EVAL_CSV_PATH", tmp_path / "human_eval_template.csv")
    monkeypatch.setattr(config, "MITRE_STIX_PATH", tmp_path / "mitre_enterprise.json")

    sample_raw = (
        "CISA and partner agencies assess Volt Typhoon conducts long-term cyber operations.\n"
        "Observed commands documented the actors invoking ntdsutil.exe to dump NTDS.dit for credential access.\n"
        "The actors also maintain footholds on compromised network edge appliances."
    )
    quote = "invoking ntdsutil.exe to dump NTDS.dit"
    para_html, matched = format_paragraph_with_bold_quote(sample_raw, quote)
    assert matched is True
    assert "<strong" in para_html
    assert "Observed commands documented" in para_html
    assert quote in para_html

    # Verify long multi-sentence CISA chunks are trimmed cleanly around the quoted sentence
    import html as _html
    import re as _re

    long_chunk13 = (
        "Investigations associated with these APT actors indicate that they are having considerable success "
        "exploiting publicly known common vulnerabilities and exposures (CVEs) and other avoidable weaknesses "
        "within compromised infrastructure [ T1190 <https://attack.mitre.org/versions/v17/techniques/T1190/> ]. "
        "Exploitation of zero-day vulnerabilities has not been observed to date. The APT actors will likely "
        "continue to adapt their tactics as new vulnerabilities are discovered and as targets implement "
        "mitigations, and will likely expand their use of existing vulnerabilities. The following list is not "
        "exhaustive and the authoring agencies suspect that the APT actors may target other devices (e.g., "
        "Fortinet firewalls, Juniper firewalls, Microsoft Exchange, Nokia routers and switches, Sierra Wireless "
        "devices, Sonicwall firewalls, etc.). If not yet patched, defenders should prioritize the following "
        "CVEs due to their historical exploitation on exposed network edge devices by these APT actors. "
        "Example exploited CVEs, ordered by year, include:"
    )
    chunk13_quote = (
        "Investigations associated with these APT actors indicate that they are having considerable success "
        "exploiting publicly known common vulnerabilities and exposures (CVEs) and other avoidable weaknesses "
        "within compromised infrastructure [ T1190 <https://attack.mitre.org/versions/v17/techniques/T1190/> ]."
    )
    c13_html, c13_matched = format_paragraph_with_bold_quote(long_chunk13, chunk13_quote)
    assert c13_matched is True
    assert "<strong" in c13_html
    assert "Exploitation of zero-day vulnerabilities has not been observed to date." in c13_html
    plain_c13 = _html.unescape(_re.sub(r"<[^>]+>", "", c13_html))
    assert len(plain_c13) >= 500

    mock_llm = MockCTILLMClient()
    grounded_bundle = run_grounded(actor="Volt Typhoon", input_dir=config.SYNTHETIC_FIXTURES_DIR, llm=mock_llm)
    baseline_bundle = run_baseline(actor="Volt Typhoon", input_dir=config.SYNTHETIC_FIXTURES_DIR, llm=mock_llm)

    assert pretty_doc_ref("s01_cisa_aa25_239a", "s01_cisa_aa25_239a__chunk_14") == "AA25-239A §14"
    assert pretty_doc_ref("s01_cisa_aa25_239a", "s01_cisa_aa25_239a__chunk_14", sep=" · ") == "AA25-239A · §14"
    assert pretty_doc_ref("s06_talos_weathering_storm", "s06_talos_weathering_storm__chunk_02") == "Talos Weathering Storm §2"

    for bundle, only_surviving in ((grounded_bundle, True), (baseline_bundle, False)):
        table_html, row_count = build_comparison_table_html(bundle, only_surviving=only_surviving)
        assert row_count > 0
        assert "table-layout:fixed" in table_html
        assert "white-space:normal" in table_html
        assert "white-space:nowrap" in table_html
        assert "overflow-wrap:break-word" in table_html
        assert "font-size:0.82rem" in table_html
        assert ">Source Receipt<" in table_html
        assert ">Confidence<" in table_html
        assert "Probability True" not in table_html
        assert "<strong" in table_html
        assert "__chunk_" not in table_html
        assert "authoring_agency_confirmed" not in table_html
        assert "s01_cisa" not in table_html
        assert "\n\n" not in table_html
        assert "<svg" not in table_html
        assert not any(line.startswith("    ") for line in table_html.splitlines())

    limited_html, limited_n = build_comparison_table_html(grounded_bundle, only_surviving=True, max_rows=2)
    assert 1 <= limited_n <= 2
    assert limited_html.count("<tr>") <= 3  # 1 header row + up to 2 data rows

    cat_target = grounded_bundle.claims[0].category
    cat_html, cat_n = build_comparison_table_html(
        grounded_bundle, only_surviving=False, category_filter=cat_target
    )
    assert cat_n >= 1
    assert "<table" in cat_html
