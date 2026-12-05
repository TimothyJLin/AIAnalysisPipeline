"""Structural, syntax, and evaluation-helper tests for the Streamlit UI (app.py)."""

from __future__ import annotations

import ast
import py_compile

import matplotlib.pyplot as plt
import numpy as np

import config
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
    assert "Pipeline Walkthrough" in source
    assert "1. Test Prompt" in source
    assert "2. Step-by-Step Pipeline Flowchart" in source
    assert "3. Final Output Comparisons" in source

    # Verify all 6 concrete stage boxes and absence of raw SVG diagram blocks
    for stage_box in (
        "Split Reports (Stage 0)",
        "Pull Claims + Receipts (Stage 1)",
        "Fact-Check Quotes & IDs (Stage 2)",
        "Score Confidence (Stage 3)",
        "Write the Profile (Stage 4)",
        "Measure Results (Stage 5)",
    ):
        assert stage_box in source
    assert "<svg" not in source

    assert "Blind Human Annotation Studio" in source
    assert "Calibration & Ablation Metrics" in source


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
