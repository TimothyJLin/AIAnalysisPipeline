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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, cohen_kappa_score

import config
from schemas import AtomicClaim, PipelineRunBundle, ValidationResult, VerdictLiteral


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
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]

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
            "#d62728",
        ),
        (
            ax_grd,
            "Grounded & Calibrated Validator",
            grounded_y,
            grounded_probs,
            "#1f77b4",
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
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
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


def _calibration_block(
    y: np.ndarray, probs_all: np.ndarray, idx: np.ndarray
) -> dict[str, Any]:
    if len(idx) == 0:
        return {"brier_score": None, "ece": None, "human_supported_rate": None}
    probs = probs_all[idx]
    return {
        "brier_score": round(compute_brier_score(y, probs), 4),
        "ece": round(compute_ece(y, probs), 4),
        "human_supported_rate": round(float(np.mean(y)), 4),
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

    return {
        "backend": {"grounded": grounded.backend, "baseline": baseline.backend},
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
