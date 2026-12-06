"""CLI entrypoint for CTI Receipts (--mode grounded | baseline | eval)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

import numpy as np

import config
from corpus import doc_attribution, doc_meta
from llm_client import LLMBackend, get_llm_backend
from schemas import PipelineRunBundle, VerdictLiteral
from stage0_ingest import ingest_directory, read_raw_advisories_text
from stage1_extract import extract_all_claims_with_stats
from stage2_deterministic import (
    MitreStixIndex,
    audit_and_prune_claim_receipts,
    run_deterministic_checks,
)
from stage2_5_consolidate import consolidate_claims
from stage3_validate import BaseValidator, OpenWeightValidator, ZeroShotAPIValidator
from stage4_synthesize import (
    baseline_citation_report,
    filter_surviving_claims,
    run_naive_baseline,
    synthesize_grounded_profile,
)
from stage4_5_final_check import run_final_check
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


def _run_metadata(llm: LLMBackend, input_dir: Path) -> dict[str, str]:
    """Provenance stamped on every bundle so mock smoke-test output can never be reported."""
    return {
        "backend": "mock" if llm.is_mock else "live",
        "generator_model": config.GENERATOR_MODEL,
        "validator_model": config.VALIDATOR_MODEL,
        "corpus_dir": str(input_dir),
    }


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

    print(f"[Stage 1] Extracting analytical capability claims for '{actor}' ({config.GENERATOR_MODEL}) ...")
    raw_claims, extract_stats = extract_all_claims_with_stats(chunks=chunks, actor=actor, llm=llm)
    print(
        f"  -> Skipped {extract_stats['skipped_chunks']}/{extract_stats['total_chunks']} non-capability chunks; "
        f"extracted {len(raw_claims)} raw claims."
    )

    print("[Stage 2] Auditing every SourceReceipt (quote >=92%, MITRE STIX, actor check) ...")
    mitre_index = MitreStixIndex(allow_seed=llm.is_mock)
    attribution = doc_attribution(input_dir)
    pruned_claims = []
    raw_det_details = {}
    for c in raw_claims:
        pruned_c, det = audit_and_prune_claim_receipts(c, chunks_by_id, mitre_index, attribution)
        pruned_claims.append(pruned_c)
        raw_det_details[pruned_c.claim_id] = det
    det_pass_count = sum(1 for d in raw_det_details.values() if d.deterministic_pass)
    print(f"  -> Deterministic pass: {det_pass_count}/{len(pruned_claims)}.")

    print(f"[Stage 2.5] Merging surviving claims (CTI_MERGE_MODE={config.MERGE_MODE}) ...")
    claims = consolidate_claims(
        claims=pruned_claims,
        det_details=raw_det_details,
        actor=actor,
        llm=llm,
    )
    det_details = run_deterministic_checks(claims, chunks_by_id, mitre_index, attribution)
    print(f"  -> {det_pass_count} claims in, {len(claims)} claims out to the AI checker.")

    print(
        f"[Stage 3] Validating isolated consolidated claims via {validator_kind} validator "
        f"({config.VALIDATOR_MODEL}) ..."
    )
    validator = _select_validator(validator_kind, llm)
    validations = validator.validate_claims(claims, chunks_by_id, det_details)

    print("[Stage 4] Filtering surviving claims and synthesizing 5-section Capability Assessment ...")
    surviving = filter_surviving_claims(claims, validations)
    profile_md = synthesize_grounded_profile(
        actor=actor,
        surviving_pairs=surviving,
        llm=llm,
        det_details=det_details,
        doc_meta=doc_meta(input_dir),
    )
    n_vendor = sum(1 for c, _ in surviving if det_details.get(c.claim_id) and det_details[c.claim_id].vendor_name_only)
    n_flag = sum(1 for d in det_details.values() if d.hedge_check == "flag")
    n_fail = sum(1 for d in det_details.values() if d.hedge_check == "fail")
    print(f"  -> Hedge check: {n_fail} failed, {n_flag} flagged | vendor-name-only surviving claims: {n_vendor} (labelled)")

    print("[Stage 4.5] Final check: does every sentence of the assessment trace to a verified claim? ...")
    profile_md, fc_rows, fc_counts = run_final_check(
        profile_md, [c for c, _ in surviving], det_details, doc_meta(input_dir)
    )
    print(f"  -> {fc_counts.get('ok', 0)}/{fc_counts.get('total', 0)} sentences traced; {fc_counts}")

    profile_path = config.ARTIFACTS_DIR / "grounded_profile.md"
    profile_path.write_text(profile_md, encoding="utf-8")

    ref_labels: dict[str, VerdictLiteral] = {v.claim_id: v.verdict for v in validations}
    bundle = PipelineRunBundle(
        mode="grounded",
        actor=actor,
        **_run_metadata(llm, input_dir),
        total_chunks=extract_stats["total_chunks"],
        skipped_chunks=extract_stats["skipped_chunks"],
        raw_claims_count=len(raw_claims),
        post_stage2_claims_count=det_pass_count,
        consolidated_claims_count=len(claims),
        merge_mode=config.MERGE_MODE,
        final_check=fc_rows,
        final_check_summary=fc_counts,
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

    mitre_index = MitreStixIndex(allow_seed=llm.is_mock)
    det_details = run_deterministic_checks(
        claims, chunks_by_id, mitre_index, attribution_by_doc=doc_attribution(input_dir)
    )
    validator = _select_validator(validator_kind, llm)
    validations = validator.validate_claims(claims, chunks_by_id, det_details)

    cite_checks, cite_summary = baseline_citation_report(claims, chunks)
    print(f"  -> Baseline citations: {cite_summary} (correct = quote found in the cited document)")

    profile_path = config.ARTIFACTS_DIR / "baseline_profile.md"
    profile_path.write_text(profile_md, encoding="utf-8")

    ref_labels: dict[str, VerdictLiteral] = {v.claim_id: v.verdict for v in validations}
    bundle = PipelineRunBundle(
        mode="baseline",
        actor=actor,
        **_run_metadata(llm, input_dir),
        chunks=chunks,
        claims=claims,
        deterministic_details=det_details,
        validations=validations,
        naive_probs=naive_probs,
        reference_labels=ref_labels,
        profile_markdown=profile_md,
        citation_checks=cite_checks,
        citation_summary=cite_summary,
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


def _fit_platt_on_human_labels(grounded: PipelineRunBundle) -> PlattCalibrator | None:
    """Fit Platt scaling on human-labeled grounded claims only (needs both classes, >= 10 labels).

    Fitting and scoring on the same labels is optimistic; report Platt numbers as in-sample.
    """
    from stage5_evaluate import load_human_eval_labels

    labels = load_human_eval_labels(config.HUMAN_EVAL_CSV_PATH)
    val_map = {v.claim_id: v for v in grounded.validations}
    probs, ys = [], []
    for c in grounded.claims:
        hv = labels.get(("grounded", c.claim_id))
        if hv is None or c.claim_id not in val_map:
            continue
        probs.append(val_map[c.claim_id].calibrated_prob)
        ys.append(1 if hv == "SUPPORTED" else 0)
    if len(ys) < 10 or len(set(ys)) < 2:
        return None
    cal = PlattCalibrator()
    cal.fit(np.array(probs, dtype=float), np.array(ys, dtype=int))
    return cal


def _fmt(value: float | None, pct: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%" if pct else f"{value:.4f}"


def run_eval(
    actor: str,
    input_dir: Path,
    llm: LLMBackend,
    validator_kind: Literal["api", "openweight"] = "api",
    allow_mock: bool = False,
) -> dict:
    """Evaluate Grounded Pipeline vs Naive Baseline and plot the reliability curve."""
    grounded = _load_bundle("grounded")
    if grounded is None:
        grounded = run_grounded(actor=actor, input_dir=input_dir, llm=llm, validator_kind=validator_kind)

    baseline = _load_bundle("baseline")
    if baseline is None:
        baseline = run_baseline(actor=actor, input_dir=input_dir, llm=llm, validator_kind=validator_kind)

    not_live = [b.mode for b in (grounded, baseline) if b.backend != "live"]
    if not_live and not allow_mock:
        raise SystemExit(
            f"Refusing to evaluate: the {', '.join(not_live)} bundle(s) came from a mock or unknown "
            "backend, so their numbers are not results. Delete data/artifacts/*_bundle.json, rerun "
            "with --live, or pass --allow-mock for a smoke test."
        )

    report = evaluate_runs(
        grounded=grounded,
        baseline=baseline,
        csv_path=config.HUMAN_EVAL_CSV_PATH,
        plot_path=config.ARTIFACTS_DIR / "reliability_curve.png",
        platt_calibrator=_fit_platt_on_human_labels(grounded),
    )
    if not_live:
        report["WARNING"] = "MOCK BACKEND: smoke-test output, not a result. Do not report these numbers."

    metrics_path = config.ARTIFACTS_DIR / "eval_metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    g = report["grounded"]
    b = report["baseline"]
    print("\n=== Stage 5 Evaluation Summary ===")
    if not_live:
        print("!!! MOCK BACKEND: smoke test only. These numbers are not results. !!!")
    print(f"Labels (Grounded): {g['label_source']}")
    print(f"Labels (Baseline): {b['label_source']}")
    print(
        f"{'Arm':<16} | {'Claims':>6} | {'Survival':>8} | {'Human sup.':>10} | "
        f"{'Brier':>7} | {'ECE':>7} | {'Val-human k':>11}"
    )
    print("-" * 82)
    for name, m in (("Grounded", g), ("Naive baseline", b)):
        print(
            f"{name:<16} | {m['total_claims']:>6} | {_fmt(m['survival_rate'], True):>8} | "
            f"{_fmt(m['human_supported_rate'], True):>10} | {_fmt(m['brier_score']):>7} | "
            f"{_fmt(m['ece']):>7} | {_fmt(m['validator_human_kappa']):>11}"
        )
    print(f"\nSaved metrics JSON -> {metrics_path}")
    if report["reliability_curve_path"]:
        print(f"Saved reliability diagram -> {report['reliability_curve_path']}")
    else:
        print("No reliability diagram yet: label claims in the human_verdict column first.")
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
    parser.add_argument(
        "--allow-mock",
        action="store_true",
        help="Let --mode eval run on mock bundles (smoke test; output is marked NOT a result).",
    )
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
            allow_mock=args.allow_mock,
        )


if __name__ == "__main__":
    main()
