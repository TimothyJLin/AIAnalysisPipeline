"""CLI entrypoint for CTI Receipts (--mode grounded | baseline | eval)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np

import config
from corpus import corpus_files, doc_attribution, doc_meta
from llm_client import LLMBackend, get_llm_backend, set_document_context
from schemas import AtomicClaim, ContextualChunk, PipelineRunBundle, VerdictLiteral
from stage0_ingest import ingest_directory, read_raw_advisories_text
from stage1_extract import extract_all_claims_with_stats
from stage2_deterministic import (
    MitreStixIndex,
    audit_and_prune_claim_receipts,
    normalize_mitre_ids,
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


def _stage0_cache_path() -> Path:
    return config.ARTIFACTS_DIR / "stage0_chunks_cache.json"


def _stage1_cache_path() -> Path:
    return config.ARTIFACTS_DIR / "stage1_raw_claims_cache.json"


def _corpus_signature(input_dir: Path) -> list[dict[str, Any]]:
    sig: list[dict[str, Any]] = []
    for p in sorted(corpus_files(input_dir), key=lambda f: f.name):
        st = p.stat()
        sig.append({"name": p.name, "mtime_ns": int(st.st_mtime_ns), "size": int(st.st_size)})
    return sig


def _checkpoint_matches(
    payload: dict[str, Any],
    actor: str,
    input_dir: Path,
    backend: str,
    require_live: bool,
    sig: list[dict[str, Any]],
) -> bool:
    cached_backend = str(payload.get("backend", ""))
    if (backend == "live" or require_live) and cached_backend != "live":
        return False
    if cached_backend != backend:
        return False
    if payload.get("actor") != actor:
        return False
    if payload.get("corpus_dir") != str(input_dir.resolve()):
        return False
    if payload.get("files") != sig:
        return False
    return True


def _save_stage0_cache(
    actor: str,
    input_dir: Path,
    backend: str,
    chunks: list[ContextualChunk],
) -> Path:
    config.ensure_directories()
    path = _stage0_cache_path()
    payload = {
        "actor": actor,
        "corpus_dir": str(input_dir.resolve()),
        "backend": backend,
        "files": _corpus_signature(input_dir),
        "chunks": [c.model_dump() for c in chunks],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _load_stage0_cache(
    actor: str,
    input_dir: Path,
    backend: str,
    require_live: bool = False,
) -> list[ContextualChunk] | None:
    path = _stage0_cache_path()
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        sig = _corpus_signature(input_dir)
    except Exception:
        return None
    if not _checkpoint_matches(payload, actor, input_dir, backend, require_live, sig):
        return None
    return [ContextualChunk.model_validate(item) for item in payload.get("chunks", [])]


def _save_stage1_cache(
    actor: str,
    input_dir: Path,
    backend: str,
    raw_claims: list[AtomicClaim],
    extract_stats: dict[str, int],
) -> Path:
    config.ensure_directories()
    path = _stage1_cache_path()
    payload = {
        "actor": actor,
        "corpus_dir": str(input_dir.resolve()),
        "backend": backend,
        "generator_model": config.GENERATOR_MODEL,
        "files": _corpus_signature(input_dir),
        "extract_stats": extract_stats,
        "raw_claims": [c.model_dump() for c in raw_claims],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _load_stage1_cache(
    actor: str,
    input_dir: Path,
    backend: str,
    require_live: bool = False,
) -> tuple[list[AtomicClaim], dict[str, int]] | None:
    path = _stage1_cache_path()
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        sig = _corpus_signature(input_dir)
    except Exception:
        return None
    if not _checkpoint_matches(payload, actor, input_dir, backend, require_live, sig):
        return None
    if payload.get("generator_model") != config.GENERATOR_MODEL:
        return None
    claims = [AtomicClaim.model_validate(item) for item in payload.get("raw_claims", [])]
    stats = {str(k): int(v) for k, v in (payload.get("extract_stats") or {}).items()}
    return claims, stats


def run_grounded(
    actor: str,
    input_dir: Path,
    llm: LLMBackend,
    validator_kind: Literal["api", "openweight"] = "api",
    reuse_extractions: bool = False,
    require_live: bool = False,
) -> PipelineRunBundle:
    """Execute Stages 0 -> 1 -> 2 -> 3 -> 4 for the Grounded Receipts pipeline."""
    config.ensure_directories()
    set_document_context(doc_meta(input_dir))
    backend = "mock" if llm.is_mock else "live"

    chunks = _load_stage0_cache(actor, input_dir, backend, require_live=require_live) if reuse_extractions else None
    if chunks is not None:
        print(f"[Stage 0] Reusing {len(chunks)} ContextualChunks from {_stage0_cache_path().name}.")
    else:
        print(f"[Stage 0] Ingesting advisories from {input_dir} ...")
        chunks = ingest_directory(input_dir, llm)
        _save_stage0_cache(actor, input_dir, backend, chunks)
        print(f"  -> Produced {len(chunks)} ContextualChunks.")
    chunks_by_id = {ch.chunk_id: ch for ch in chunks}

    cached_s1 = _load_stage1_cache(actor, input_dir, backend, require_live=require_live) if reuse_extractions else None
    if cached_s1 is not None:
        raw_claims, extract_stats = cached_s1
        print(
            f"[Stage 1] Reusing {len(raw_claims)} raw claims from {_stage1_cache_path().name} "
            f"(skipped {extract_stats.get('skipped_chunks', 0)}/{extract_stats.get('total_chunks', len(chunks))})."
        )
    else:
        print(f"[Stage 1] Extracting analytical capability claims for '{actor}' ({config.GENERATOR_MODEL}) ...")
        raw_claims, extract_stats = extract_all_claims_with_stats(chunks=chunks, actor=actor, llm=llm)
        _save_stage1_cache(actor, input_dir, backend, raw_claims, extract_stats)
        print(
            f"  -> Skipped {extract_stats['skipped_chunks']}/{extract_stats['total_chunks']} non-capability chunks; "
            f"extracted {len(raw_claims)} raw claims."
        )

    print("[Stage 2] Auditing every SourceReceipt (quote >=92%, MITRE STIX, actor check) ...")
    mitre_index = MitreStixIndex(allow_seed=llm.is_mock)
    attribution = doc_attribution(input_dir)
    raw_claims, mitre_actions, mitre_summary = normalize_mitre_ids(raw_claims, mitre_index)
    print(
        f"  -> MITRE IDs: {mitre_summary['remapped']} revoked IDs remapped to their successor, "
        f"{mitre_summary['stripped']} non-existent IDs removed (claims kept, errors counted)."
    )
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

    print("[Stage 4] Deterministically assembling 6-section Threat Capability Report from surviving claims (zero LLM rewriting) ...")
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
        mitre_actions=mitre_actions,
        mitre_summary=mitre_summary,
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
    reuse_extractions: bool = False,
    require_live: bool = False,
) -> PipelineRunBundle:
    """Execute the Naive Single-Prompt Baseline and audit decomposed claims via Stages 2-3."""
    config.ensure_directories()
    set_document_context(doc_meta(input_dir))
    backend = "mock" if llm.is_mock else "live"
    print(f"[Baseline] Reading raw advisories from {input_dir} ...")
    raw_advisories = read_raw_advisories_text(input_dir)
    chunks = _load_stage0_cache(actor, input_dir, backend, require_live=require_live) if reuse_extractions else None
    if chunks is not None:
        print(f"[Baseline] Reusing {len(chunks)} ContextualChunks from {_stage0_cache_path().name}.")
    else:
        chunks = ingest_directory(input_dir, llm)
        _save_stage0_cache(actor, input_dir, backend, chunks)
    chunks_by_id = {ch.chunk_id: ch for ch in chunks}

    print(f"[Baseline] Generating single-prompt profile and decomposing claims ({config.GENERATOR_MODEL}) ...")
    profile_md, claims, naive_probs = run_naive_baseline(
        raw_advisories=raw_advisories,
        chunks=chunks,
        actor=actor,
        llm=llm,
    )

    mitre_index = MitreStixIndex(allow_seed=llm.is_mock)
    claims, mitre_actions, mitre_summary = normalize_mitre_ids(claims, mitre_index)
    print(
        f"  -> MITRE IDs: {mitre_summary['remapped']} remapped, {mitre_summary['stripped']} removed "
        "(same rule as the pipeline)."
    )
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
        mitre_actions=mitre_actions,
        mitre_summary=mitre_summary,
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
    skip_coverage: bool = False,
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
    if not skip_coverage:
        from stage5_coverage import score_coverage

        print("[Stage 5] Scoring coverage of the gold key judgments (cached after the first run) ...")
        report["gold_coverage"] = score_coverage(grounded, baseline, llm)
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
    _print_comparison(report)
    print(f"\nSaved metrics JSON -> {metrics_path}")
    if report["reliability_curve_path"]:
        print(f"Saved reliability diagram -> {report['reliability_curve_path']}")
    else:
        print("No reliability diagram yet: label claims in the human_verdict column first.")
    return report


def _print_comparison(report: dict) -> None:
    """Headline numbers with 95% intervals and tests (pipeline vs baseline)."""
    from stage5_stats import fmt_prop

    comp = report.get("comparison", {})
    print("\n=== Pipeline vs baseline (95% intervals) ===")

    def line(label: str, block: dict | None, test_key: str = "fisher_p") -> None:
        if not block:
            return
        p = block.get(test_key)
        p_txt = f"  p={p:.3f}" if p is not None else ""
        print(f"{label:<34} pipeline {fmt_prop(block['arm1']):<24} baseline {fmt_prop(block['arm2']):<24}{p_txt}")

    line("Checker-graded SUPPORTED", comp.get("checker_supported"))
    line("Survived all gates", comp.get("survival"))
    line("Human-labelled SUPPORTED", comp.get("human_supported"))
    for arm in ("grounded", "baseline"):
        b = comp.get(f"human_brier_{arm}")
        if b and b.get("brier") is not None:
            print(f"{'Human Brier (' + arm + ')':<34} {b['brier']:.3f} [{b['ci95'][0]:.3f}-{b['ci95'][1]:.3f}] (n={b['n']})")
    d = comp.get("human_brier_difference")
    if d and d.get("difference") is not None:
        verdict = "real difference" if d["excludes_zero"] else "not distinguishable"
        print(f"{'Brier pipeline - baseline':<34} {d['difference']:+.3f} [{d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}] -> {verdict}")
    if "human_supported" not in comp:
        print("(Human-label comparison appears once claims from BOTH arms are labelled in human_eval_template.csv.)")

    cov = report.get("gold_coverage")
    if cov and "error" not in cov:
        print(f"\n=== Gold key-judgment coverage ({cov['n_gold']} judgments, judge: {cov['judge_model']}) ===")
        for view, desc in (("stated", "what each arm tells the reader"), ("supported", "checker-SUPPORTED claims only")):
            t = cov[f"paired_test_{view}"]
            print(
                f"{view:<10} pipeline {fmt_prop(cov['grounded_' + view]):<24} baseline "
                f"{fmt_prop(cov['baseline_' + view]):<24} McNemar p={t['mcnemar_exact_p']:.3f} "
                f"(only pipeline {t['only_arm1']}, only baseline {t['only_arm2']})  [{desc}]"
            )
        dims = cov["grounded_stated"]["by_dimension"]
        print("By dimension (stated): " + ", ".join(
            f"{d}: {dims[d]['k']}/{dims[d]['n']} vs {cov['baseline_stated']['by_dimension'][d]['k']}/{dims[d]['n']}"
            for d in dims
        ))
        print(f"Per-judgment table -> {cov['per_judgment_csv']}")
    elif cov:
        print(f"\nGold coverage skipped: {cov['error']}")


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
    parser.add_argument(
        "--skip-coverage",
        action="store_true",
        help="Skip gold key-judgment coverage scoring in --mode eval (it costs ~60 checker calls once).",
    )
    parser.add_argument(
        "--reuse-extractions",
        action="store_true",
        help="Reuse valid Stage 0 chunk and Stage 1 raw-claim checkpoints from data/artifacts.",
    )
    args = parser.parse_args()

    llm = get_llm_backend(force_mock=args.mock, require_live=args.live)

    if args.mode == "grounded":
        run_grounded(
            actor=args.actor,
            input_dir=args.input_dir,
            llm=llm,
            validator_kind=args.validator,
            reuse_extractions=args.reuse_extractions,
            require_live=args.live,
        )
    elif args.mode == "baseline":
        run_baseline(
            actor=args.actor,
            input_dir=args.input_dir,
            llm=llm,
            validator_kind=args.validator,
            reuse_extractions=args.reuse_extractions,
            require_live=args.live,
        )
    elif args.mode == "eval":
        run_eval(
            actor=args.actor,
            input_dir=args.input_dir,
            llm=llm,
            validator_kind=args.validator,
            allow_mock=args.allow_mock,
            skip_coverage=args.skip_coverage,
        )


if __name__ == "__main__":
    main()
