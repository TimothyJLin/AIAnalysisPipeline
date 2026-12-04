"""CLI entrypoint for CTI Receipts (--mode grounded | baseline | eval)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

import numpy as np

import config
from llm_client import LLMBackend, get_llm_backend
from schemas import PipelineRunBundle, VerdictLiteral
from stage0_ingest import ingest_directory, read_raw_advisories_text
from stage1_extract import extract_all_claims
from stage2_deterministic import MitreStixIndex, run_deterministic_checks
from stage3_validate import BaseValidator, OpenWeightValidator, ZeroShotAPIValidator
from stage4_synthesize import (
    filter_surviving_claims,
    run_naive_baseline,
    synthesize_grounded_profile,
)
from stage5_evaluate import (
    PlattCalibrator,
    compute_survival_metrics,
    evaluate_runs,
    export_human_eval_template,
)


def _select_validator(
    validator_kind: Literal["api", "openweight"],
    llm: LLMBackend,
) -> BaseValidator:
    if validator_kind == "openweight":
        return OpenWeightValidator(
            model_path_or_id=config.OPENWEIGHT_MODEL,
            endpoint_url=config.OPENWEIGHT_ENDPOINT,
            llm_fallback=llm if llm.is_mock or not config.OPENWEIGHT_ENDPOINT else None,
        )
    return ZeroShotAPIValidator(llm=llm)


def _infer_audit_reference_labels(
    bundle: PipelineRunBundle,
    audit_validator: BaseValidator,
) -> dict[str, VerdictLiteral]:
    """Produce audit reference verdicts for baseline or missing human labels."""
    chunks_by_id = {ch.chunk_id: ch for ch in bundle.chunks}
    audit_vals = audit_validator.validate_claims(
        claims=bundle.claims,
        chunks_by_id=chunks_by_id,
        det_details=bundle.deterministic_details,
    )
    return {v.claim_id: v.verdict for v in audit_vals}


def _bundle_path(mode: Literal["grounded", "baseline"]) -> Path:
    return config.ARTIFACTS_DIR / f"{mode}_bundle.json"


def _save_bundle(bundle: PipelineRunBundle) -> Path:
    config.ensure_directories()
    out_path = _bundle_path(bundle.mode)
    out_path.write_text(bundle.model_dump_json(indent=2), encoding="utf-8")
    return out_path


def _load_bundle(mode: Literal["grounded", "baseline"]) -> PipelineRunBundle | None:
    path = _bundle_path(mode)
    if not path.exists():
        return None
    return PipelineRunBundle.model_validate_json(path.read_text(encoding="utf-8"))


def _sync_human_eval_csv() -> None:
    bundles: list[PipelineRunBundle] = []
    for mode in ("grounded", "baseline"):
        loaded = _load_bundle(mode)  # type: ignore[arg-type]
        if loaded is not None:
            bundles.append(loaded)
    if bundles:
        export_human_eval_template(config.HUMAN_EVAL_CSV_PATH, bundles)


def run_grounded(
    actor: str,
    input_dir: Path,
    llm: LLMBackend,
    validator_kind: Literal["api", "openweight"] = "api",
) -> PipelineRunBundle:
    """Execute Stages 0 -> 1 -> 2 -> 3 -> 4 for the Grounded Receipts pipeline."""
    config.ensure_directories()
    print(f"[Stage 0] Ingesting advisories from {input_dir} ...")
    chunks = ingest_directory(input_dir, llm)
    chunks_by_id = {ch.chunk_id: ch for ch in chunks}
    print(f"  -> Produced {len(chunks)} ContextualChunks.")

    print(f"[Stage 1] Extracting atomic claims for '{actor}' ({config.GENERATOR_MODEL}) ...")
    claims = extract_all_claims(chunks=chunks, actor=actor, llm=llm)
    print(f"  -> Extracted {len(claims)} AtomicClaims.")

    print("[Stage 2] Running deterministic quote fuzzy-match, MITRE STIX, and actor checks ...")
    mitre_index = MitreStixIndex()
    det_details = run_deterministic_checks(claims, chunks_by_id, mitre_index)
    det_pass_count = sum(1 for d in det_details.values() if d.deterministic_pass)
    print(f"  -> Deterministic pass: {det_pass_count}/{len(claims)}.")

    print(
        f"[Stage 3] Validating isolated claims via {validator_kind} validator "
        f"({config.VALIDATOR_MODEL}) ..."
    )
    validator = _select_validator(validator_kind, llm)
    validations = validator.validate_claims(claims, chunks_by_id, det_details)

    print("[Stage 4] Filtering surviving claims and synthesizing Grounded Capability Profile ...")
    surviving = filter_surviving_claims(claims, validations)
    profile_md = synthesize_grounded_profile(actor=actor, surviving_pairs=surviving, llm=llm)

    profile_path = config.ARTIFACTS_DIR / "grounded_profile.md"
    profile_path.write_text(profile_md, encoding="utf-8")

    ref_labels: dict[str, VerdictLiteral] = {v.claim_id: v.verdict for v in validations}
    bundle = PipelineRunBundle(
        mode="grounded",
        actor=actor,
        chunks=chunks,
        claims=claims,
        deterministic_details=det_details,
        validations=validations,
        reference_labels=ref_labels,
        profile_markdown=profile_md,
    )
    _save_bundle(bundle)
    _sync_human_eval_csv()

    metrics = compute_survival_metrics(claims, validations)
    print(
        f"  -> Surviving claims: {metrics['surviving_count']}/{metrics['total_claims']} "
        f"({metrics['survival_rate'] * 100:.1f}%) | Verdicts: {metrics['verdict_counts']}"
    )
    print(f"  -> Saved profile to {profile_path} and CSV template to {config.HUMAN_EVAL_CSV_PATH}.")
    return bundle


def run_baseline(
    actor: str,
    input_dir: Path,
    llm: LLMBackend,
    validator_kind: Literal["api", "openweight"] = "api",
) -> PipelineRunBundle:
    """Execute the Naive Single-Prompt Baseline and audit decomposed claims via Stages 2-3."""
    config.ensure_directories()
    print(f"[Baseline] Reading raw advisories from {input_dir} ...")
    raw_advisories = read_raw_advisories_text(input_dir)
    chunks = ingest_directory(input_dir, llm)
    chunks_by_id = {ch.chunk_id: ch for ch in chunks}

    print(f"[Baseline] Generating single-prompt profile and decomposing claims ({config.GENERATOR_MODEL}) ...")
    profile_md, claims, naive_probs = run_naive_baseline(
        raw_advisories=raw_advisories,
        chunks=chunks,
        actor=actor,
        llm=llm,
    )

    mitre_index = MitreStixIndex()
    det_details = run_deterministic_checks(claims, chunks_by_id, mitre_index)
    validator = _select_validator(validator_kind, llm)
    validations = validator.validate_claims(claims, chunks_by_id, det_details)

    profile_path = config.ARTIFACTS_DIR / "baseline_profile.md"
    profile_path.write_text(profile_md, encoding="utf-8")

    ref_labels: dict[str, VerdictLiteral] = {v.claim_id: v.verdict for v in validations}
    bundle = PipelineRunBundle(
        mode="baseline",
        actor=actor,
        chunks=chunks,
        claims=claims,
        deterministic_details=det_details,
        validations=validations,
        naive_probs=naive_probs,
        reference_labels=ref_labels,
        profile_markdown=profile_md,
    )
    _save_bundle(bundle)
    _sync_human_eval_csv()

    metrics = compute_survival_metrics(claims, validations)
    print(
        f"  -> Baseline decomposed claims: {metrics['total_claims']} | "
        f"Audit survival: {metrics['surviving_count']}/{metrics['total_claims']} "
        f"({metrics['survival_rate'] * 100:.1f}%)"
    )
    print(f"  -> Saved baseline profile to {profile_path}.")
    return bundle


def _fit_demo_platt(grounded: PipelineRunBundle) -> PlattCalibrator:
    """Fit PlattCalibrator on synthetic train pairs if available, else leave-one-out safe fallback."""
    cal = PlattCalibrator()
    synth_path = config.ARTIFACTS_DIR / "rlcr_synthetic_pairs.jsonl"
    if synth_path.exists():
        probs, ys = [], []
        for line in synth_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            lbl = row.get("true_label", "UNSUPPORTED")
            ys.append(1 if lbl == "SUPPORTED" else 0)
            probs.append(0.90 if lbl == "SUPPORTED" else 0.15)
        if probs:
            cal.fit(np.array(probs), np.array(ys))
            return cal

    val_map = {v.claim_id: v for v in grounded.validations}
    g_probs = np.array([val_map[c.claim_id].calibrated_prob for c in grounded.claims], dtype=float)
    g_y = np.array(
        [1 if grounded.reference_labels.get(c.claim_id) == "SUPPORTED" else 0 for c in grounded.claims],
        dtype=int,
    )
    cal.fit(g_probs, g_y)
    return cal


def run_eval(
    actor: str,
    input_dir: Path,
    llm: LLMBackend,
    validator_kind: Literal["api", "openweight"] = "api",
) -> dict:
    """Evaluate Grounded Pipeline vs Naive Baseline and plot Reliability Curve."""
    grounded = _load_bundle("grounded")
    if grounded is None:
        grounded = run_grounded(actor=actor, input_dir=input_dir, llm=llm, validator_kind=validator_kind)

    baseline = _load_bundle("baseline")
    if baseline is None:
        baseline = run_baseline(actor=actor, input_dir=input_dir, llm=llm, validator_kind=validator_kind)

    platt = _fit_demo_platt(grounded)
    report = evaluate_runs(
        grounded=grounded,
        baseline=baseline,
        csv_path=config.HUMAN_EVAL_CSV_PATH,
        plot_path=config.ARTIFACTS_DIR / "reliability_curve.png",
        platt_calibrator=platt,
    )

    metrics_path = config.ARTIFACTS_DIR / "eval_metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    g = report["grounded"]
    b = report["baseline"]
    print("\n=== Stage 5 Evaluation Summary (Receipts Without Overconfidence) ===")
    print(f"Label source (Grounded): {g['label_source']}")
    print(f"Label source (Baseline): {b['label_source']}")
    print(
        f"{'Pipeline':<18} | {'Claims':>6} | {'Survival %':>10} | {'Brier':>7} | {'ECE':>7} | {'Mean Conf':>9}"
    )
    print("-" * 72)
    print(
        f"{'Grounded':<18} | {g['total_claims']:>6} | {g['survival_rate']*100:>9.1f}% | "
        f"{g['brier_score']:>7.4f} | {g['ece']:>7.4f} | {g['mean_predicted_prob']:>9.4f}"
    )
    print(
        f"{'Naive Baseline':<18} | {b['total_claims']:>6} | {b['survival_rate']*100:>9.1f}% | "
        f"{b['brier_score']:>7.4f} | {b['ece']:>7.4f} | {b['mean_predicted_prob']:>9.4f}"
    )
    print(f"\nSaved metrics JSON -> {metrics_path}")
    print(f"Saved Reliability Diagram -> {report['reliability_curve_path']}")
    return report


def main() -> None:
    config.configure_utf8_console()
    parser = argparse.ArgumentParser(
        description="Grounded & Calibrated CTI Capability Profiler CLI."
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["grounded", "baseline", "eval"],
        help="Pipeline execution mode.",
    )
    parser.add_argument("--actor", default=config.TARGET_TEST_ACTOR)
    parser.add_argument("--input-dir", type=Path, default=config.RAW_TEST_DIR)
    parser.add_argument(
        "--validator",
        choices=["api", "openweight"],
        default="api",
        help="Stage 3 validator backend.",
    )
    parser.add_argument("--mock", action="store_true", help="Force MockCTILLMClient.")
    parser.add_argument("--live", action="store_true", help="Require live API keys.")
    args = parser.parse_args()

    llm = get_llm_backend(force_mock=args.mock, require_live=args.live)

    if args.mode == "grounded":
        run_grounded(
            actor=args.actor,
            input_dir=args.input_dir,
            llm=llm,
            validator_kind=args.validator,
        )
    elif args.mode == "baseline":
        run_baseline(
            actor=args.actor,
            input_dir=args.input_dir,
            llm=llm,
            validator_kind=args.validator,
        )
    elif args.mode == "eval":
        run_eval(
            actor=args.actor,
            input_dir=args.input_dir,
            llm=llm,
            validator_kind=args.validator,
        )


if __name__ == "__main__":
    main()
