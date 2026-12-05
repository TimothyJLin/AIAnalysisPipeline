"""Offline unit tests for frozen NLI feature extraction and out-of-fold Brier calibration."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest
from rapidfuzz import fuzz

from schemas import AtomicClaim, ContextualChunk, DeterministicCheckDetail, SourceReceipt
from stage3_validate import (
    CALIBRATION_FEATURE_NAMES,
    FrozenNLICrossEncoderValidator,
    _NLI_MODEL_SINGLETON,
    detect_hedging_mismatch,
    extract_calibration_features,
    score_nli_cross_encoder,
)
from stage5_evaluate import (
    build_three_way_calibration_figure,
    fit_predict_brier_calibrator,
)


def test_extract_calibration_features_and_zero_shot_validator_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CTI_OFFLINE_NLI", "1")
    _NLI_MODEL_SINGLETON.clear()

    chunk_text = (
        "Private sector industry reporting suggests Salt Typhoon likely routes C2 traffic "
        "through compromised SOHO routers (T1090.002), though authoring agencies have not "
        "independently confirmed this activity."
    )
    faithful_claim = AtomicClaim(
        claim_id="c_faithful",
        actor="Salt Typhoon",
        category="infrastructure_resources",
        claim_text=(
            "Private sector industry reporting suggests Salt Typhoon likely routes C2 traffic "
            "through compromised SOHO routers."
        ),
        source_hedging="likely",
        mitre_id="T1090.002",
        receipts=[
            SourceReceipt(
                doc_id="s01",
                chunk_id="s01__c1",
                verbatim_quote="Salt Typhoon likely routes C2 traffic through compromised SOHO routers (T1090.002)",
                source_attribution="industry_partner_reported",
            )
        ],
    )
    upgraded_claim = faithful_claim.model_copy(
        update={
            "claim_id": "c_distorted",
            "claim_text": "Salt Typhoon confirmed routing C2 traffic across all compromised SOHO routers.",
            "source_hedging": "confirmed_observed",
        }
    )

    feats_faithful = extract_calibration_features(faithful_claim, chunk_text, raw_llm_prob=0.84)
    feats_distorted = extract_calibration_features(upgraded_claim, chunk_text, raw_llm_prob=0.95)

    assert len(CALIBRATION_FEATURE_NAMES) == 6
    assert feats_faithful.shape == (6,)
    assert pytest.approx(float(np.sum(feats_faithful[:3])), abs=1e-6) == 1.0
    assert pytest.approx(float(np.sum(feats_distorted[:3])), abs=1e-6) == 1.0

    expected_fuzzy = fuzz.partial_ratio(
        faithful_claim.primary_quote.lower(), chunk_text.lower()
    ) / 100.0
    assert pytest.approx(float(feats_faithful[4]), abs=1e-6) == expected_fuzzy
    assert float(feats_faithful[3]) == pytest.approx(0.84, abs=1e-6)
    assert float(feats_faithful[5]) == 0.0
    assert float(feats_distorted[5]) == 1.0
    assert detect_hedging_mismatch(chunk_text, upgraded_claim.claim_text) == 1.0
    assert feats_faithful[0] > feats_distorted[0]

    chunk_obj = ContextualChunk(
        doc_id="s01",
        chunk_id="s01__c1",
        section_title="Infrastructure",
        situating_header="Joint advisory with industry caveats.",
        raw_text=chunk_text,
    )
    det_pass = DeterministicCheckDetail(
        claim_id="c",
        quote_partial_ratio=100.0,
        quote_pass=True,
        mitre_valid=True,
        actor_alias_pass=True,
        deterministic_pass=True,
        valid_receipt_count=1,
        total_receipt_count=1,
    )
    validator = FrozenNLICrossEncoderValidator()
    res_good = validator.validate_claim(chunk_obj, faithful_claim, det_pass)
    res_bad = validator.validate_claim(chunk_obj, upgraded_claim, det_pass)
    assert res_good.verdict == "SUPPORTED"
    assert res_good.calibrated_prob >= 0.50
    assert res_bad.verdict == "DISTORTED"
    assert res_bad.calibrated_prob < 0.50

    det_fail = det_pass.model_copy(update={"deterministic_pass": False, "notes": "Bad MITRE"})
    res_det_fail = validator.validate_claim(chunk_obj, faithful_claim, det_fail)
    assert res_det_fail.verdict == "UNSUPPORTED"
    assert res_det_fail.calibrated_prob <= 0.04


def test_cross_encoder_logit_softmax_and_id2label_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CTI_OFFLINE_NLI", "0")
    _NLI_MODEL_SINGLETON.clear()

    class _FakeConfig:
        id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}

    class _FakeModel:
        config = _FakeConfig()

    class _FakeCrossEncoder:
        model = _FakeModel()

        def predict(self, pairs: list[tuple[str, str]], apply_softmax: bool = True) -> np.ndarray:
            assert len(pairs) == 1
            assert apply_softmax is False
            return np.array([[-2.0, 2.5, -1.0]], dtype=float)

    _NLI_MODEL_SINGLETON["fake-nli"] = _FakeCrossEncoder()
    try:
        ent, con, neu = score_nli_cross_encoder("premise", "hypothesis", model_id="fake-nli")
        assert ent > 0.85
        assert con < 0.05
        assert neu < 0.05
        assert pytest.approx(ent + con + neu, abs=1e-6) == 1.0
    finally:
        _NLI_MODEL_SINGLETON.clear()


def test_fit_predict_brier_calibrator_strictly_improves_brier_and_ece() -> None:
    rng = np.random.default_rng(7)
    n = 120
    half = n // 2

    # Supported claims: high NLI entailment, matching hedging, strong fuzzy quote, high LLM conf
    pos_X = np.column_stack(
        [
            rng.uniform(0.75, 0.96, size=half),   # nli_entailment
            rng.uniform(0.01, 0.08, size=half),   # nli_contradiction
            rng.uniform(0.03, 0.17, size=half),   # nli_neutral
            rng.uniform(0.85, 0.98, size=half),   # raw_llm_prob
            rng.uniform(0.92, 1.00, size=half),   # quote_fuzzy_score
            np.zeros(half, dtype=float),          # hedging_mismatch
        ]
    )
    # Distorted / unsupported claims: raw LLM is severely overconfident (0.85-0.96),
    # and half still look high-overlap to zero-shot NLI (0.70-0.88) despite hedging_mismatch == 1.0.
    neg_entail = np.concatenate(
        [
            rng.uniform(0.70, 0.88, size=half // 2),
            rng.uniform(0.12, 0.35, size=half - half // 2),
        ]
    )
    neg_hedge = np.concatenate(
        [
            np.ones(half // 2, dtype=float),
            rng.integers(0, 2, size=half - half // 2).astype(float),
        ]
    )
    neg_X = np.column_stack(
        [
            neg_entail,
            rng.uniform(0.10, 0.45, size=half),   # nli_contradiction
            rng.uniform(0.05, 0.35, size=half),   # nli_neutral
            rng.uniform(0.84, 0.97, size=half),   # raw_llm_prob (overconfident!)
            rng.uniform(0.55, 0.94, size=half),   # quote_fuzzy_score
            neg_hedge,
        ]
    )

    X = np.vstack([pos_X, neg_X])
    y_binary = np.concatenate([np.ones(half, dtype=float), np.zeros(half, dtype=float)])

    res = fit_predict_brier_calibrator(X, y_binary, n_splits=5)
    raw = res["raw_llm_prob"]
    nli = res["zero_shot_nli_prob"]
    cal = res["brier_calibrated_prob"]

    assert cal["brier_score"] < raw["brier_score"]
    assert cal["brier_score"] < nli["brier_score"]
    assert cal["ece"] < raw["ece"]
    assert cal["ece"] < nli["ece"]
    assert cal["accuracy"] >= 0.90

    for est in (raw, nli, cal):
        assert 0.0 <= est["accuracy"] <= 1.0
        assert sum(est["count"]) == n
        assert len(est["mean_predicted_prob"]) == len(est["empirical_accuracy"]) == len(est["count"])

    fig = build_three_way_calibration_figure(res)
    try:
        assert len(fig.axes) == 1
    finally:
        plt.close(fig)


def test_out_of_fold_zero_leakage_guarantee() -> None:
    rng = np.random.default_rng(123)
    n = 100
    X_noise = rng.uniform(0.0, 1.0, size=(n, 6))
    y_balanced = np.array([1.0 if i < 50 else 0.0 for i in range(n)], dtype=float)

    res = fit_predict_brier_calibrator(X_noise, y_balanced, n_splits=5)
    # Out-of-fold predictions on pure noise cannot drop substantially below base-rate entropy (0.25)
    assert res["brier_calibrated_prob"]["brier_score"] >= 0.22
