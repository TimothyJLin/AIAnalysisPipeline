"""Tests for Stage 5 intervals/significance and gold key-judgment coverage."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import stage5_coverage
from schemas import AtomicClaim, PipelineRunBundle, SourceReceipt, ValidationResult
from stage5_coverage import CoverageVerdict, score_coverage, shortlist
from stage5_stats import (
    bootstrap_brier,
    bootstrap_brier_diff,
    compare_proportions,
    fmt_prop,
    mcnemar_exact,
    wilson_ci,
)


def test_wilson_matches_known_values() -> None:
    lo, hi = wilson_ci(12, 40)
    assert abs(lo - 0.1806) < 1e-3 and abs(hi - 0.4542) < 1e-3
    assert wilson_ci(0, 10)[0] == 0.0 and wilson_ci(10, 10)[1] == 1.0
    assert wilson_ci(0, 0) == (None, None)


def test_fisher_and_mcnemar() -> None:
    same = compare_proportions(10, 40, 10, 40)
    assert same["fisher_p"] == 1.0 and same["difference"] == 0.0
    assert compare_proportions(35, 40, 10, 40)["fisher_p"] < 0.001
    t = mcnemar_exact([True] * 8 + [False] * 2, [False] * 8 + [True] * 2)
    assert t["only_arm1"] == 8 and t["only_arm2"] == 2 and 0.1 < t["mcnemar_exact_p"] < 0.2
    assert fmt_prop(same["arm1"]) == "10/40 = 25% [14-40%]"


def test_bootstrap_brier_interval_contains_point() -> None:
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 60)
    good = np.clip(y * 0.8 + 0.1, 0, 1)
    bad = np.full(60, 0.9)
    b = bootstrap_brier(y, good)
    assert b["ci95"][0] <= b["brier"] <= b["ci95"][1]
    d = bootstrap_brier_diff(y, good, y, bad)
    assert d["difference"] < 0 and d["excludes_zero"]


def _bundle(mode: str, texts: list[str], verdicts: list[str]) -> PipelineRunBundle:
    claims, vals = [], []
    for i, (t, v) in enumerate(zip(texts, verdicts)):
        r = SourceReceipt(doc_id="s01", chunk_id="s01__chunk_01", verbatim_quote="quote text here ok")
        claims.append(AtomicClaim(claim_id=f"{mode}{i}", actor="Salt Typhoon", category="victimology_targeting",
                                  claim_text=t, source_hedging="confirmed_observed", mitre_id=None, receipts=[r],
                                  doc_id="s01", chunk_id="s01__chunk_01", verbatim_quote=r.verbatim_quote))
        vals.append(ValidationResult(claim_id=f"{mode}{i}", deterministic_pass=True, verdict=v,
                                     calibrated_prob=0.95 if v == "SUPPORTED" else 0.1, rationale=""))
    return PipelineRunBundle(mode=mode, actor="Salt Typhoon", claims=claims, validations=vals)


def test_coverage_scores_both_arms_with_cache(tmp_path: Path, monkeypatch) -> None:
    gold = tmp_path / "gold.csv"
    gold.write_text(
        "judgment_id,dimension,hedged,text,source_id,quote,drafted_by,verified_by,keep\n"
        "G1,target,no,Targets backbone routers of major telecommunications providers.,S01,q,x,C.C.,Y\n"
        "G2,capability,no,Modifies router ACLs to add attacker IP addresses.,S01,q,x,C.C.,Y\n"
        "G3,intent,no,Dropped row.,S01,q,x,C.C.,N\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(stage5_coverage, "CACHE_PATH", tmp_path / "cache.json")
    grounded = _bundle("grounded", ["Salt Typhoon targets backbone routers of major telecommunications providers.",
                                    "Salt Typhoon modifies router ACLs to add attacker IP addresses."],
                       ["SUPPORTED", "SUPPORTED"])
    baseline = _bundle("baseline", ["Salt Typhoon targets backbone routers of major telecommunications providers.",
                                    "The actor uses cloud storage for exfiltration."], ["SUPPORTED", "UNSUPPORTED"])

    class _Mock:
        is_mock = True

    rep = score_coverage(grounded, baseline, _Mock(), gold_path=gold, out_csv=tmp_path / "cov.csv")
    assert rep["n_gold"] == 2
    assert rep["grounded_stated"]["k"] == 2 and rep["baseline_stated"]["k"] == 1
    assert rep["paired_test_stated"]["only_arm1"] == 1
    assert (tmp_path / "cache.json").exists() and (tmp_path / "cov.csv").exists()


def test_live_judge_rejects_claim_ids_not_in_shortlist(tmp_path: Path) -> None:
    class _Live:
        is_mock = False
        calls = 0

        def _complete_structured(self, model, system, user, schema, temperature=0.0):
            _Live.calls += 1
            return CoverageVerdict(covered=True, claim_id="made_up", reason="r")

    b = _bundle("grounded", ["Salt Typhoon targets routers."], ["SUPPORTED"])
    cache: dict = {}
    v = stage5_coverage.judge(_Live(), "Targets routers.", shortlist("Targets routers.", b.claims), cache)
    assert v.covered and v.claim_id is None
    stage5_coverage.judge(_Live(), "Targets routers.", shortlist("Targets routers.", b.claims), cache)
    assert _Live.calls == 1  # second call served from cache
