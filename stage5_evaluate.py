"""Stage 5: Evaluation metrics (Claim Survival %, Brier Score, ECE, Platt Scaling, Reliability Curve)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, cohen_kappa_score
from sklearn.model_selection import StratifiedKFold

import config
from schemas import AtomicClaim, ContextualChunk, PipelineRunBundle, ValidationResult, VerdictLiteral


def compute_survival_metrics(
    claims: list[AtomicClaim],
    validations: list[ValidationResult],
    min_prob: float = config.SURVIVAL_PROB_THRESHOLD,
) -> dict[str, Any]:
    """Compute claim survival rate, deterministic pass rate, and verdict breakdown."""
    total = len(claims)
    if total == 0:
        return {
            "total_claims": 0,
            "deterministic_pass_count": 0,
            "deterministic_pass_rate": 0.0,
            "surviving_count": 0,
            "survival_rate": 0.0,
            "verdict_counts": {"SUPPORTED": 0, "DISTORTED": 0, "UNSUPPORTED": 0},
        }

    val_by_id = {v.claim_id: v for v in validations}
    det_pass = 0
    surviving = 0
    verdict_counts = {"SUPPORTED": 0, "DISTORTED": 0, "UNSUPPORTED": 0}

    for c in claims:
        v = val_by_id.get(c.claim_id)
        if v is None:
            continue
        verdict_counts[v.verdict] = verdict_counts.get(v.verdict, 0) + 1
        if v.deterministic_pass:
            det_pass += 1
        if v.deterministic_pass and v.verdict == "SUPPORTED" and v.calibrated_prob >= min_prob:
            surviving += 1

    return {
        "total_claims": total,
        "deterministic_pass_count": det_pass,
        "deterministic_pass_rate": round(det_pass / total, 4),
        "surviving_count": surviving,
        "survival_rate": round(surviving / total, 4),
        "verdict_counts": verdict_counts,
    }


def compute_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Brier score safely even when y_true has a single class in small batches."""
    if len(y_true) == 0:
        return 0.0
    probs_clipped = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    y_bin = np.asarray(y_true, dtype=int)
    return float(brier_score_loss(y_bin, probs_clipped, pos_label=1))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = config.ECE_NUM_BINS) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width confidence bins."""
    if len(y_true) == 0:
        return 0.0
    probs = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    targets = np.asarray(y_true, dtype=float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    n = len(targets)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        acc = float(np.mean(targets[mask]))
        conf = float(np.mean(probs[mask]))
        ece += (count / n) * abs(acc - conf)
    return float(ece)


class PlattCalibrator:
    """Post-hoc Platt Scaling calibrator via LogisticRegression on logit probabilities."""

    def __init__(self) -> None:
        self._lr = LogisticRegression(C=1.0, solver="lbfgs")
        self._fitted = False
        self._fallback_base_rate = 0.5

    @staticmethod
    def _to_logit(probs: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(probs, dtype=float), 1e-4, 1.0 - 1e-4)
        return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> "PlattCalibrator":
        y_arr = np.asarray(y_true, dtype=int)
        if len(np.unique(y_arr)) < 2:
            self._fallback_base_rate = float(np.mean(y_arr)) if len(y_arr) else 0.5
            self._fitted = False
            return self
        self._lr.fit(self._to_logit(probs), y_arr)
        self._fitted = True
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        p_arr = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
        if not self._fitted:
            return p_arr
        return self._lr.predict_proba(self._to_logit(p_arr))[:, 1]


def _reliability_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = config.ECE_NUM_BINS,
) -> tuple[np.ndarray, np.ndarray]:
    """Return mean predicted confidence and empirical accuracy for non-empty bins."""
    probs = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    targets = np.asarray(y_true, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    xs, ys = [], []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs <= hi) if i == n_bins - 1 else (probs >= lo) & (probs < hi)
        if np.any(mask):
            xs.append(float(np.mean(probs[mask])))
            ys.append(float(np.mean(targets[mask])))
    return np.array(xs), np.array(ys)


def plot_reliability_diagram(
    series: dict[str, tuple[np.ndarray, np.ndarray]],
    output_path: Path,
) -> Path:
    """Plot Reliability Diagram + confidence histogram comparing Grounded vs Baseline."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_cal, ax_hist) = plt.subplots(
        2,
        1,
        figsize=(7.5, 8.0),
        gridspec_kw={"height_ratios": [2.4, 1.0]},
    )

    ax_cal.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect Calibration (y = x)")
    palette = ["#0f4c81", "#c53030", "#0f766e", "#273c75"]

    for idx, (label, (y_true, y_prob)) in enumerate(series.items()):
        color = palette[idx % len(palette)]
        brier = compute_brier_score(y_true, y_prob)
        ece = compute_ece(y_true, y_prob)
        xs, ys = _reliability_bins(y_true, y_prob)
        legend_lbl = f"{label} (Brier={brier:.3f}, ECE={ece:.3f})"
        if len(xs) > 0:
            ax_cal.plot(xs, ys, marker="o", linewidth=2.0, color=color, label=legend_lbl)
        ax_hist.hist(
            np.clip(y_prob, 0.0, 1.0),
            bins=10,
            range=(0.0, 1.0),
            alpha=0.45,
            color=color,
            label=label,
            edgecolor="white",
        )

    ax_cal.set_title("Reliability Diagram: Grounded Receipts vs Naive Baseline")
    ax_cal.set_xlabel("Mean Predicted Support Probability")
    ax_cal.set_ylabel("Empirical Support Frequency")
    ax_cal.set_xlim(-0.02, 1.02)
    ax_cal.set_ylim(-0.02, 1.02)
    ax_cal.grid(True, alpha=0.3)
    ax_cal.legend(loc="upper left", fontsize=9)

    ax_hist.set_title("Predicted Confidence Distribution")
    ax_hist.set_xlabel("Confidence Bin")
    ax_hist.set_ylabel("Claim Count")
    ax_hist.set_xlim(0.0, 1.0)
    ax_hist.grid(True, alpha=0.3)
    ax_hist.legend(loc="upper left", fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def compute_cohen_kappa(y_true_verdicts: list[str], y_pred_verdicts: list[str]) -> float:
    """Compute 3-class Cohen's Kappa between human/reference labels and validator verdicts."""
    if not y_true_verdicts or len(y_true_verdicts) != len(y_pred_verdicts):
        return 0.0
    score = float(
        cohen_kappa_score(
            y_true_verdicts,
            y_pred_verdicts,
            labels=["SUPPORTED", "DISTORTED", "UNSUPPORTED"],
        )
    )
    if np.isnan(score):
        return 1.0 if y_true_verdicts == y_pred_verdicts else 0.0
    return round(score, 4)


def build_side_by_side_reliability_figure(
    grounded_y: np.ndarray,
    grounded_probs: np.ndarray,
    baseline_y: np.ndarray,
    baseline_probs: np.ndarray,
) -> plt.Figure:
    """Build a 1x2 side-by-side Reliability Diagram comparing Naive Baseline vs Grounded."""
    fig, (ax_base, ax_grd) = plt.subplots(1, 2, figsize=(12.0, 5.2), sharey=True)

    panels = [
        (
            ax_base,
            "Naive Single-Prompt Baseline",
            baseline_y,
            baseline_probs,
            "#c53030",
        ),
        (
            ax_grd,
            "Grounded & Calibrated Validator",
            grounded_y,
            grounded_probs,
            "#0f4c81",
        ),
    ]

    for ax, title, y_arr, p_arr, color in panels:
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect Calibration (y = x)")
        xs, ys = _reliability_bins(y_arr, p_arr)
        brier = compute_brier_score(y_arr, p_arr)
        ece = compute_ece(y_arr, p_arr)

        if len(xs) > 0:
            ax.plot(xs, ys, marker="o", linewidth=2.2, color=color, label="Empirical Accuracy")
            ax.fill_between(xs, xs, ys, color=color, alpha=0.14, label="Calibration Gap")

        ax.text(
            0.04,
            0.84,
            f"Brier: {brier:.4f}\nECE:   {ece:.4f}\nClaims: {len(y_arr)}",
            transform=ax.transAxes,
            fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#c7ddf7", alpha=0.92),
        )
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Mean Predicted Support Probability")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8.5)

    ax_base.set_ylabel("Empirical Support Frequency")
    fig.suptitle(
        "Calibration Comparison: Naive Baseline vs. Grounded Receipts Validator",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    return fig


def _load_existing_human_annotations(csv_path: Path) -> dict[tuple[str, str], tuple[str, str]]:
    """Load existing (human_verdict, reviewer) keyed by (run_mode, claim_id)."""
    existing: dict[tuple[str, str], tuple[str, str]] = {}
    if not csv_path.exists():
        return existing
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            mode = (row.get("run_mode") or "").strip()
            cid = (row.get("claim_id") or "").strip()
            hv = (row.get("human_verdict") or "").strip().upper()
            rev = (row.get("reviewer") or "").strip()
            if mode and cid and (hv in ("SUPPORTED", "DISTORTED", "UNSUPPORTED") or rev):
                existing[(mode, cid)] = (
                    hv if hv in ("SUPPORTED", "DISTORTED", "UNSUPPORTED") else "",
                    rev,
                )
    return existing


def export_human_eval_template(
    csv_path: Path,
    bundles: list[PipelineRunBundle],
    existing_human_labels: dict[tuple[str, str], VerdictLiteral] | None = None,
) -> Path:
    """Export claims from grounded and baseline runs to CSV for human ground-truth grading."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    preserved_rows = _load_existing_human_annotations(csv_path)

    fieldnames = [
        "run_mode",
        "claim_id",
        "actor",
        "category",
        "doc_id",
        "chunk_id",
        "source_hedging",
        "mitre_id",
        "claim_text",
        "verbatim_quote",
        "receipt_count",
        "all_receipts_json",
        "deterministic_pass",
        "validator_verdict",
        "predicted_prob",
        "reference_verdict",
        "human_verdict",
        "situating_header",
        "raw_text",
        "reviewer",
    ]

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for bundle in bundles:
            val_by_id = {v.claim_id: v for v in bundle.validations}
            chunks_by_id = {ch.chunk_id: ch for ch in bundle.chunks}
            for claim in bundle.claims:
                val = val_by_id.get(claim.claim_id)
                receipts = claim.all_receipts()
                seen_cids: list[str] = []
                for r in receipts:
                    if r.chunk_id and r.chunk_id not in seen_cids:
                        seen_cids.append(r.chunk_id)
                if not seen_cids and claim.chunk_id:
                    seen_cids = [claim.chunk_id]

                cited_chunks = [chunks_by_id[cid] for cid in seen_cids if cid in chunks_by_id]
                if len(cited_chunks) > 1:
                    situating_joined = " | ".join(
                        f"[{ch.doc_id}, {ch.chunk_id}] {ch.situating_header}" for ch in cited_chunks
                    )
                    raw_joined = "\n\n---\n\n".join(
                        f"[{ch.doc_id}, {ch.chunk_id}]\n{ch.raw_text}" for ch in cited_chunks
                    )
                elif len(cited_chunks) == 1:
                    situating_joined = cited_chunks[0].situating_header
                    raw_joined = cited_chunks[0].raw_text
                else:
                    situating_joined = ""
                    raw_joined = ""

                pred_prob = (
                    bundle.naive_probs.get(claim.claim_id, val.calibrated_prob if val else 0.5)
                    if bundle.mode == "baseline"
                    else (val.calibrated_prob if val else 0.0)
                )
                ref_verdict = bundle.reference_labels.get(
                    claim.claim_id, val.verdict if val else "UNSUPPORTED"
                )
                prev_hv, prev_rev = preserved_rows.get((bundle.mode, claim.claim_id), ("", ""))
                if existing_human_labels is not None:
                    human_v = existing_human_labels.get((bundle.mode, claim.claim_id), "")
                else:
                    human_v = prev_hv
                writer.writerow(
                    {
                        "run_mode": bundle.mode,
                        "claim_id": claim.claim_id,
                        "actor": claim.actor,
                        "category": claim.category,
                        "doc_id": claim.doc_id,
                        "chunk_id": claim.chunk_id,
                        "source_hedging": claim.source_hedging,
                        "mitre_id": claim.mitre_id or "",
                        "claim_text": claim.claim_text,
                        "verbatim_quote": claim.primary_quote,
                        "receipt_count": len(receipts),
                        "all_receipts_json": json.dumps(
                            [r.model_dump() for r in receipts], ensure_ascii=False
                        ),
                        "deterministic_pass": val.deterministic_pass if val else False,
                        "validator_verdict": val.verdict if val else "UNSUPPORTED",
                        "predicted_prob": round(float(pred_prob), 4),
                        "reference_verdict": ref_verdict,
                        "human_verdict": human_v,
                        "situating_header": situating_joined,
                        "raw_text": raw_joined,
                        "reviewer": prev_rev,
                    }
                )
    return csv_path


def load_human_eval_labels(csv_path: Path) -> dict[tuple[str, str], VerdictLiteral]:
    """Load populated human_verdict labels keyed by (run_mode, claim_id)."""
    labels: dict[tuple[str, str], VerdictLiteral] = {}
    if not csv_path.exists():
        return labels
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            hv = (row.get("human_verdict") or "").strip().upper()
            mode = (row.get("run_mode") or "").strip()
            cid = (row.get("claim_id") or "").strip()
            if hv in ("SUPPORTED", "DISTORTED", "UNSUPPORTED") and mode and cid:
                labels[(mode, cid)] = hv  # type: ignore[assignment]
    return labels


def _resolve_ground_truth(
    bundle: PipelineRunBundle,
    human_labels: dict[tuple[str, str], VerdictLiteral],
) -> tuple[np.ndarray, np.ndarray, list[str], str]:
    """Return (y_true, labeled_index, human_verdicts, label_source) using HUMAN labels only.

    Claims without a human_verdict are left out of calibration metrics. They are never filled in
    with the validator's own verdict: grading the validator against itself is circular and gives
    meaningless near-zero Brier/ECE.
    """
    y_list: list[int] = []
    idx: list[int] = []
    verdicts: list[str] = []
    for i, claim in enumerate(bundle.claims):
        hv = human_labels.get((bundle.mode, claim.claim_id))
        if hv is None:
            continue
        idx.append(i)
        verdicts.append(hv)
        y_list.append(1 if hv == "SUPPORTED" else 0)

    n, total = len(idx), len(bundle.claims)
    if n == 0:
        source = "none: fill human_verdict in human_eval_template.csv"
    elif n == total:
        source = f"human ({n}/{total} claims)"
    else:
        source = f"human sample ({n}/{total} claims)"
    return np.array(y_list, dtype=int), np.array(idx, dtype=int), verdicts, source


def compute_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute bootstrap 95% confidence intervals for Brier Score, ECE, and empirical support rate."""
    y_arr = (np.asarray(y_true, dtype=float) >= 0.5).astype(int)
    p_arr = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    n = len(y_arr)
    if n == 0 or len(p_arr) != n:
        return {
            "brier_ci95": [None, None],
            "ece_ci95": [None, None],
            "support_rate_ci95": [None, None],
        }

    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n, size=(n_boot, n))
    y_boots = y_arr[idx_mat]
    p_boots = p_arr[idx_mat]

    brier_vals = np.mean((p_boots - y_boots) ** 2, axis=1)
    supp_vals = np.mean(y_boots, axis=1)
    ece_vals = np.array(
        [compute_ece(y_boots[i], p_boots[i], n_bins=5) for i in range(n_boot)],
        dtype=float,
    )

    return {
        "brier_ci95": [
            round(float(np.percentile(brier_vals, 2.5)), 4),
            round(float(np.percentile(brier_vals, 97.5)), 4),
        ],
        "ece_ci95": [
            round(float(np.percentile(ece_vals, 2.5)), 4),
            round(float(np.percentile(ece_vals, 97.5)), 4),
        ],
        "support_rate_ci95": [
            round(float(np.percentile(supp_vals, 2.5)), 4),
            round(float(np.percentile(supp_vals, 97.5)), 4),
        ],
    }


def compare_brier_bootstrap_pvalue(
    y_a: np.ndarray,
    p_a: np.ndarray,
    y_b: np.ndarray,
    p_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap Brier difference (arm A - arm B), 95% CI, and two-sided empirical p-value."""
    ya = (np.asarray(y_a, dtype=float) >= 0.5).astype(float)
    pa = np.clip(np.asarray(p_a, dtype=float), 0.0, 1.0)
    yb = (np.asarray(y_b, dtype=float) >= 0.5).astype(float)
    pb = np.clip(np.asarray(p_b, dtype=float), 0.0, 1.0)
    if len(ya) == 0 or len(yb) == 0 or len(ya) != len(pa) or len(yb) != len(pb):
        raise ValueError("Both arms must have non-empty matching y and prob arrays.")

    obs_delta = compute_brier_score(ya, pa) - compute_brier_score(yb, pb)
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, len(ya), size=(n_boot, len(ya)))
    ib = rng.integers(0, len(yb), size=(n_boot, len(yb)))
    brier_a = np.mean((pa[ia] - ya[ia]) ** 2, axis=1)
    brier_b = np.mean((pb[ib] - yb[ib]) ** 2, axis=1)
    diffs = brier_a - brier_b

    ci_lo = float(np.percentile(diffs, 2.5))
    ci_hi = float(np.percentile(diffs, 97.5))
    p_le = (int(np.sum(diffs <= 0.0)) + 1) / (n_boot + 1)
    p_ge = (int(np.sum(diffs >= 0.0)) + 1) / (n_boot + 1)
    p_val = min(1.0, 2.0 * min(p_le, p_ge))

    return {
        "delta_brier": round(float(obs_delta), 4),
        "ci95_low": round(ci_lo, 4),
        "ci95_high": round(ci_hi, 4),
        "p_value": round(float(p_val), 4),
    }


def _calibration_block(
    y: np.ndarray, probs_all: np.ndarray, idx: np.ndarray
) -> dict[str, Any]:
    if len(idx) == 0:
        return {
            "brier_score": None,
            "ece": None,
            "human_supported_rate": None,
            "brier_ci95": [None, None],
            "ece_ci95": [None, None],
            "support_rate_ci95": [None, None],
        }
    probs = probs_all[idx]
    ci = compute_bootstrap_ci(y, probs)
    return {
        "brier_score": round(compute_brier_score(y, probs), 4),
        "ece": round(compute_ece(y, probs), 4),
        "human_supported_rate": round(float(np.mean(y)), 4),
        **ci,
    }


def _validator_agreement(
    bundle: PipelineRunBundle, idx: np.ndarray, human_verdicts: list[str]
) -> dict[str, Any]:
    """How often the pipeline's validator agrees with the human label (RQ4)."""
    if len(idx) == 0:
        return {"n_human_labeled": 0, "validator_human_accuracy": None, "validator_human_kappa": None}
    val_by_id = {v.claim_id: v.verdict for v in bundle.validations}
    preds = [val_by_id.get(bundle.claims[i].claim_id, "UNSUPPORTED") for i in idx]
    acc = float(np.mean([p == h for p, h in zip(preds, human_verdicts)]))
    kappa = compute_cohen_kappa(human_verdicts, preds)
    return {
        "n_human_labeled": int(len(idx)),
        "validator_human_accuracy": round(acc, 4),
        "validator_human_kappa": None if np.isnan(kappa) else round(float(kappa), 4),
    }


def _comparison_block(
    grounded: PipelineRunBundle,
    baseline: PipelineRunBundle,
    g_y: np.ndarray, g_probs: np.ndarray, g_idx: np.ndarray,
    b_y: np.ndarray, b_probs: np.ndarray, b_idx: np.ndarray,
) -> dict[str, Any]:
    """Grounded (arm1) vs baseline (arm2) with 95% intervals and significance tests."""
    from stage5_stats import bootstrap_brier, bootstrap_brier_diff, compare_proportions

    def counts(bundle: PipelineRunBundle) -> tuple[int, int, int]:
        m = compute_survival_metrics(bundle.claims, bundle.validations)
        return m["verdict_counts"]["SUPPORTED"], m["surviving_count"], m["total_claims"]

    g_sup, g_surv, g_n = counts(grounded)
    b_sup, b_surv, b_n = counts(baseline)
    out: dict[str, Any] = {
        "note": "arm1 = grounded pipeline, arm2 = baseline. Checker-graded rows are the AI checker grading "
        "claims; human rows use human_verdict labels only.",
        "checker_supported": compare_proportions(g_sup, g_n, b_sup, b_n),
        "survival": compare_proportions(g_surv, g_n, b_surv, b_n),
    }
    if len(g_idx) and len(b_idx):
        out["human_supported"] = compare_proportions(int(g_y.sum()), len(g_y), int(b_y.sum()), len(b_y))
    if len(g_idx):
        out["human_brier_grounded"] = bootstrap_brier(g_y, g_probs[g_idx])
    if len(b_idx):
        out["human_brier_baseline"] = bootstrap_brier(b_y, b_probs[b_idx])
    if len(g_idx) and len(b_idx):
        out["human_brier_difference"] = bootstrap_brier_diff(g_y, g_probs[g_idx], b_y, b_probs[b_idx])
    return out


def evaluate_runs(
    grounded: PipelineRunBundle,
    baseline: PipelineRunBundle,
    csv_path: Path = config.HUMAN_EVAL_CSV_PATH,
    plot_path: Path = config.ARTIFACTS_DIR / "reliability_curve.png",
    platt_calibrator: PlattCalibrator | None = None,
) -> dict[str, Any]:
    """Compare Grounded Pipeline vs Naive Baseline.

    Survival metrics come from the pipeline's own gates. Brier/ECE and validator agreement are
    computed ONLY on human-labeled claims (None until labels exist).
    """
    human_labels = load_human_eval_labels(csv_path)

    g_y, g_idx, g_hv, g_label_src = _resolve_ground_truth(grounded, human_labels)
    g_val_map = {v.claim_id: v for v in grounded.validations}
    g_probs = np.array(
        [g_val_map[c.claim_id].calibrated_prob if c.claim_id in g_val_map else 0.0 for c in grounded.claims],
        dtype=float,
    )

    b_y, b_idx, b_hv, b_label_src = _resolve_ground_truth(baseline, human_labels)
    b_probs = np.array(
        [baseline.naive_probs.get(c.claim_id, 0.90) for c in baseline.claims],
        dtype=float,
    )

    g_block = _calibration_block(g_y, g_probs, g_idx)
    b_block = _calibration_block(b_y, b_probs, b_idx)

    g_platt: dict[str, Any] = {}
    if platt_calibrator is not None and platt_calibrator._fitted and len(g_idx):
        g_probs_platt = platt_calibrator.transform(g_probs)
        g_platt = {
            "brier_platt": round(compute_brier_score(g_y, g_probs_platt[g_idx]), 4),
            "ece_platt": round(compute_ece(g_y, g_probs_platt[g_idx]), 4),
        }

    plot_series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if len(g_idx):
        plot_series["Grounded Pipeline"] = (g_y, g_probs[g_idx])
    if len(b_idx):
        plot_series["Naive Baseline"] = (b_y, b_probs[b_idx])
    if plot_series:
        plot_reliability_diagram(plot_series, plot_path)

    def det_breakdown(bundle: PipelineRunBundle) -> dict[str, Any]:
        dets = list(bundle.deterministic_details.values())
        modes: dict[str, int] = {}
        for d in dets:
            modes[d.actor_check_mode or "unknown"] = modes.get(d.actor_check_mode or "unknown", 0) + 1
        return {
            "quote_exact_count": sum(1 for d in dets if d.quote_exact),
            "quote_fuzzy_only_count": sum(1 for d in dets if d.quote_pass and not d.quote_exact),
            "contested_alias_count": sum(1 for d in dets if d.contested_alias),
            "actor_check_modes": modes,
        }

    comparison = _comparison_block(grounded, baseline, g_y, g_probs, g_idx, b_y, b_probs, b_idx)
    brier_vs_base = (
        compare_brier_bootstrap_pvalue(g_y, g_probs[g_idx], b_y, b_probs[b_idx])
        if (len(g_idx) >= 5 and len(b_idx) >= 5)
        else None
    )

    return {
        "backend": {"grounded": grounded.backend, "baseline": baseline.backend},
        "comparison": comparison,
        "brier_comparison_vs_baseline": brier_vs_base,
        "grounded": {
            **compute_survival_metrics(grounded.claims, grounded.validations),
            **det_breakdown(grounded),
            **g_block,
            **g_platt,
            **_validator_agreement(grounded, g_idx, g_hv),
            "label_source": g_label_src,
            "mean_predicted_prob": round(float(np.mean(g_probs)) if len(g_probs) else 0.0, 4),
        },
        "baseline": {
            **compute_survival_metrics(baseline.claims, baseline.validations),
            **det_breakdown(baseline),
            **b_block,
            **_validator_agreement(baseline, b_idx, b_hv),
            "label_source": b_label_src,
            "mean_predicted_prob": round(float(np.mean(b_probs)) if len(b_probs) else 0.0, 4),
        },
        "reliability_curve_path": str(plot_path) if plot_series else None,
        "human_eval_csv_path": str(csv_path),
    }


def evaluate_probability_estimator(
    y_binary: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 5,
    label: str = "",
) -> dict[str, Any]:
    """Compute Accuracy (@0.5), Brier Score, ECE, and bin reliability curve arrays."""
    y_int = (np.asarray(y_binary, dtype=float) >= 0.5).astype(int)
    p_clip = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    if len(y_int) == 0 or len(y_int) != len(p_clip):
        raise ValueError("y_binary and probs must be non-empty arrays of identical length.")

    accuracy = float(np.mean((p_clip >= 0.5).astype(int) == y_int))
    brier = compute_brier_score(y_int, p_clip)
    ece = compute_ece(y_int, p_clip, n_bins=n_bins)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    mean_pred: list[float] = []
    emp_acc: list[float] = []
    counts: list[int] = []
    all_bins: list[dict[str, Any]] = []

    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (p_clip >= lo) & (p_clip <= hi) if i == n_bins - 1 else (p_clip >= lo) & (p_clip < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mp = float(np.mean(p_clip[mask]))
            ea = float(np.mean(y_int[mask]))
            mean_pred.append(mp)
            emp_acc.append(ea)
            counts.append(cnt)
        else:
            mp = None  # type: ignore[assignment]
            ea = None  # type: ignore[assignment]
        all_bins.append(
            {
                "bin_low": round(lo, 4),
                "bin_high": round(hi, 4),
                "mean_predicted_prob": mp,
                "empirical_accuracy": ea,
                "count": cnt,
            }
        )

    boot_ci = compute_bootstrap_ci(y_int, p_clip)
    return {
        "label": label,
        "accuracy": round(accuracy, 4),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "brier_ci95": boot_ci["brier_ci95"],
        "ece_ci95": boot_ci["ece_ci95"],
        "support_rate_ci95": boot_ci["support_rate_ci95"],
        "probs": [round(float(v), 6) for v in p_clip],
        "mean_predicted_prob": mean_pred,
        "empirical_accuracy": emp_acc,
        "count": counts,
        "reliability_bins": {
            "bin_edges": [round(float(e), 4) for e in edges],
            "mean_predicted_prob": mean_pred,
            "empirical_accuracy": emp_acc,
            "count": counts,
            "all_bins": all_bins,
        },
    }


def _fit_brier_logistic_weights(
    Z_train: np.ndarray,
    y_train: np.ndarray,
    l2_reg: float = 1e-2,
) -> tuple[np.ndarray, float]:
    """Fit regularized logistic weights (w, b) minimizing exact Brier Score via L-BFGS-B."""
    n_samples, n_features = Z_train.shape
    base_rate = float(np.clip(np.mean(y_train), 1e-3, 1.0 - 1e-3))
    init_bias = float(np.log(base_rate / (1.0 - base_rate)))
    theta0 = np.zeros(n_features + 1, dtype=float)
    theta0[-1] = init_bias

    def _loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:-1]
        b = float(theta[-1])
        logits = np.clip(Z_train @ w + b, -35.0, 35.0)
        p = expit(logits)
        diff = p - y_train
        loss = float(np.mean(diff * diff) + l2_reg * np.sum(w * w))
        d_logits = (2.0 / max(1, n_samples)) * diff * p * (1.0 - p)
        grad_w = Z_train.T @ d_logits + 2.0 * l2_reg * w
        grad_b = float(np.sum(d_logits))
        grad = np.concatenate([grad_w, np.array([grad_b], dtype=float)])
        return loss, grad

    res = minimize(_loss_and_grad, theta0, method="L-BFGS-B", jac=True)
    theta_hat = res.x
    return theta_hat[:-1], float(theta_hat[-1])


def fit_predict_brier_calibrator(
    X: np.ndarray,
    y_binary: np.ndarray,
    n_splits: int = 5,
    l2_reg: float = 1e-2,
) -> dict[str, Any]:
    """Fit direct Brier-loss calibrator out-of-fold and compare 3 probability estimators."""
    X_arr = np.asarray(X, dtype=float)
    y_arr = (np.asarray(y_binary, dtype=float) >= 0.5).astype(float)
    if X_arr.ndim != 2 or X_arr.shape[1] < 4:
        raise ValueError("X must be 2D with at least 4 columns (features 0 and 3 hold NLI & LLM probs).")
    if len(y_arr) != X_arr.shape[0]:
        raise ValueError("X and y_binary must contain the same number of samples.")

    pos_count = int(np.sum(y_arr >= 0.5))
    neg_count = int(len(y_arr) - pos_count)
    min_class = min(pos_count, neg_count)
    if min_class < 2:
        raise ValueError("At least 2 samples per class (SUPPORTED and non-SUPPORTED) are required.")

    effective_splits = max(2, min(int(n_splits), min_class))
    skf = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=42)
    oof_brier_probs = np.zeros(len(y_arr), dtype=float)

    for train_idx, val_idx in skf.split(X_arr, y_arr.astype(int)):
        X_tr = X_arr[train_idx]
        mean = np.mean(X_tr, axis=0)
        std = np.std(X_tr, axis=0)
        safe_std = np.where(std < 1e-8, 1.0, std)
        Z_tr = (X_tr - mean) / safe_std
        Z_va = (X_arr[val_idx] - mean) / safe_std

        w_hat, b_hat = _fit_brier_logistic_weights(Z_tr, y_arr[train_idx], l2_reg=l2_reg)
        logits_va = np.clip(Z_va @ w_hat + b_hat, -35.0, 35.0)
        oof_brier_probs[val_idx] = expit(logits_va)

    # Full-dataset model strictly for inference on future unlabeled claims (never used in OOF metrics)
    full_mean = np.mean(X_arr, axis=0)
    full_std = np.std(X_arr, axis=0)
    full_safe_std = np.where(full_std < 1e-8, 1.0, full_std)
    w_full, b_full = _fit_brier_logistic_weights(
        (X_arr - full_mean) / full_safe_std,
        y_arr,
        l2_reg=l2_reg,
    )

    raw_llm_probs = np.clip(X_arr[:, 3], 0.0, 1.0)
    zero_shot_nli_probs = np.clip(X_arr[:, 0], 0.0, 1.0)
    brier_cal_probs = np.clip(oof_brier_probs, 0.0, 1.0)

    raw_eval = evaluate_probability_estimator(
        y_arr, raw_llm_probs, n_bins=5, label="Uncalibrated Raw LLM Confidence"
    )
    nli_eval = evaluate_probability_estimator(
        y_arr, zero_shot_nli_probs, n_bins=5, label="Zero-Shot Frozen NLI Entailment"
    )
    cal_eval = evaluate_probability_estimator(
        y_arr, brier_cal_probs, n_bins=5, label="Out-of-Fold Brier Calibrator"
    )

    return {
        "n_samples": int(len(y_arr)),
        "n_splits": int(effective_splits),
        "y_binary": [float(v) for v in y_arr],
        "raw_llm_prob": raw_eval,
        "zero_shot_nli_prob": nli_eval,
        "brier_calibrated_prob": cal_eval,
        "estimators": {
            "raw_llm_prob": raw_eval,
            "zero_shot_nli_prob": nli_eval,
            "brier_calibrated_prob": cal_eval,
        },
        "probabilities": {
            "raw_llm_prob": raw_eval["probs"],
            "zero_shot_nli_prob": nli_eval["probs"],
            "brier_calibrated_prob": cal_eval["probs"],
        },
        "p_brier_calibrated": cal_eval["probs"],
        "deployment_model": {
            "weights": [float(v) for v in w_full],
            "bias": float(b_full),
            "scaler_mean": [float(v) for v in full_mean],
            "scaler_std": [float(v) for v in full_safe_std],
            "l2_reg": float(l2_reg),
        },
    }


def build_three_way_calibration_figure(comparison: dict[str, Any]) -> plt.Figure:
    """Plot 5-bin Reliability Diagrams for Raw LLM, Zero-Shot NLI, and Brier Calibrator."""
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect Calibration (y = x)")

    specs = (
        ("raw_llm_prob", "Raw LLM Confidence", "#c53030", "s"),
        ("zero_shot_nli_prob", "Zero-Shot Frozen NLI", "#0284c7", "^"),
        ("brier_calibrated_prob", "OOF Brier Calibrator", "#0f766e", "o"),
    )
    for key, short_name, color, marker in specs:
        est = comparison[key]
        xs = est["mean_predicted_prob"]
        ys = est["empirical_accuracy"]
        lbl = (
            f"{short_name} (Acc={est['accuracy']:.2f}, "
            f"Brier={est['brier_score']:.3f}, ECE={est['ece']:.3f})"
        )
        if xs and ys:
            ax.plot(xs, ys, marker=marker, linewidth=2.2, color=color, label=lbl)

    ax.set_title("Reliability Curves: Raw LLM vs. Frozen NLI vs. Brier Calibrator", fontweight="bold")
    ax.set_xlabel("Mean Predicted Support Probability")
    ax.set_ylabel("Empirical Support Frequency")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    return fig


def run_brier_calibrator_from_human_csv(
    bundles: list[PipelineRunBundle],
    csv_path: Path = config.HUMAN_EVAL_CSV_PATH,
    n_splits: int = 5,
    l2_reg: float = 1e-2,
) -> dict[str, Any] | None:
    """Build (X, y_binary) from human-labeled claims in CSV and run fit_predict_brier_calibrator."""
    from stage3_validate import extract_calibration_features, require_nli_model

    human_labels = load_human_eval_labels(csv_path)
    if not human_labels:
        return None
    # The calibrator's main feature is the NLI score: stop rather than fit it on the stand-in.
    nli_status = require_nli_model()

    claim_lookup: dict[tuple[str, str], tuple[PipelineRunBundle, AtomicClaim]] = {}
    chunk_lookup: dict[tuple[str, str], ContextualChunk] = {}
    for bundle in bundles:
        for ch in bundle.chunks:
            chunk_lookup[(bundle.mode, ch.chunk_id)] = ch
        for cl in bundle.claims:
            claim_lookup[(bundle.mode, cl.claim_id)] = (bundle, cl)

    features: list[np.ndarray] = []
    targets: list[float] = []
    for (mode, cid), verdict in human_labels.items():
        if (mode, cid) not in claim_lookup:
            continue
        bundle, claim = claim_lookup[(mode, cid)]
        val_map = {v.claim_id: v for v in bundle.validations}
        raw_p = (
            float(bundle.naive_probs.get(cid, 0.90))
            if mode == "baseline"
            else float(val_map[cid].calibrated_prob if cid in val_map else 0.85)
        )
        cited_chunks: list[ContextualChunk] = []
        seen_cids: set[str] = set()
        for r in claim.all_receipts():
            if r.chunk_id and r.chunk_id not in seen_cids and (mode, r.chunk_id) in chunk_lookup:
                seen_cids.add(r.chunk_id)
                cited_chunks.append(chunk_lookup[(mode, r.chunk_id)])
        if not cited_chunks and (mode, claim.chunk_id) in chunk_lookup:
            cited_chunks = [chunk_lookup[(mode, claim.chunk_id)]]
        chunk_input: list[ContextualChunk] | str = cited_chunks if cited_chunks else ""
        feat = extract_calibration_features(claim=claim, chunk_text=chunk_input, raw_llm_prob=raw_p)
        features.append(feat)
        targets.append(1.0 if verdict == "SUPPORTED" else 0.0)

    if len(targets) < 4:
        return None
    y_arr = np.asarray(targets, dtype=float)
    if min(int(np.sum(y_arr >= 0.5)), int(np.sum(y_arr < 0.5))) < 2:
        return None
    result = fit_predict_brier_calibrator(np.vstack(features), y_arr, n_splits=n_splits, l2_reg=l2_reg)
    if isinstance(result, dict):
        result["nli_scorer"] = nli_status
    return result
