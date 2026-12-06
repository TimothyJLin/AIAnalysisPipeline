"""Streamlit Web UI for Grounded & Calibrated CTI Capability Profiling."""

from __future__ import annotations

import csv
import html
import io
import json
import random
import re
import tempfile
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from rapidfuzz import fuzz

import config
from corpus import corpus_files, doc_attribution
from llm_client import MockCTILLMClient, get_llm_backend, has_live_api_keys
from run_pipeline import run_baseline, run_grounded
from schemas import AtomicClaim, PipelineRunBundle, VerdictLiteral
from stage0_ingest import ingest_directory, read_raw_advisories_text, strip_html_to_plain_text
from stage1_extract import extract_all_claims_with_stats, is_non_capability_chunk
from stage2_deterministic import (
    MitreStixIndex,
    audit_and_prune_claim_receipts,
    run_deterministic_checks,
)
from stage2_5_consolidate import consolidate_claims
from stage3_validate import (
    FrozenNLICrossEncoderValidator,
    OpenWeightValidator,
    ZeroShotAPIValidator,
)
from stage4_synthesize import (
    build_comparison_table_html,
    filter_surviving_claims,
    format_paragraph_with_bold_quote,
    run_naive_baseline,
    synthesize_grounded_profile,
)
from stage5_evaluate import (
    build_side_by_side_reliability_figure,
    build_three_way_calibration_figure,
    compute_brier_score,
    compute_cohen_kappa,
    compute_ece,
    compute_survival_metrics,
    load_human_eval_labels,
    run_brier_calibrator_from_human_csv,
)

# Sync Streamlit secrets -> os.environ with .env fallback on module load
SECRET_STATUS = config.sync_streamlit_secrets()

st.set_page_config(
    page_title="CTI Receipts | Grounded Threat Capability Profiler",
    page_icon="🛡️",
    layout="wide",
)

st.markdown(
    "<style>"
    ".block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1320px; }"
    "[data-testid='stVerticalBlockBorderWrapper'] { border-radius: 12px; padding: 0.85rem 1.1rem; }"
    "[data-testid='stMetricValue'] { font-size: 1.65rem; }"
    "#MainMenu { visibility: hidden; }"
    "footer { visibility: hidden; }"
    "</style>",
    unsafe_allow_html=True,
)

DEFAULT_TEST_PROMPT = (
    f"Assess {config.TARGET_TEST_ACTOR}'s goals, TTPs, infrastructure, and victimology from the "
    "frozen public-source corpus. Preserve all ICD 203 epistemic "
    "qualifiers ('likely', 'assess with high confidence'), keep unconfirmed private-sector "
    "caveats distinct from agency observations, and cite verbatim receipts + MITRE ATT&CK IDs."
)

# Illustrative hand-written snippet for the walkthrough demo only. NOT a real advisory excerpt.
DEFAULT_CUSTOM_EXCERPT = (
    "Joint Cybersecurity Advisory (CISA, NSA, FBI): Volt Typhoon maintains stealthy "
    "persistence using living-off-the-land techniques. Observed commands documented the "
    "actors invoking ntdsutil.exe to dump NTDS.dit (T1003.003). The actors likely route "
    "command-and-control traffic through compromised SOHO routers (T1090.002). Private "
    "sector industry reporting suggests the actors may stage custom web shells (T1505.003) "
    "on unpatched edge appliances, though authoring agencies have not independently confirmed "
    "this activity."
)


# ---------------------------------------------------------------------------
# Pure Helpers (Cache-friendly & Unit-Testable)
# ---------------------------------------------------------------------------


def strip_receipts_appendix(profile_md: str) -> tuple[str, str]:
    """Split a grounded profile into clean prose body and optional receipts table."""
    marker = "## Verified Source Receipts"
    if marker in profile_md:
        body, appendix = profile_md.split(marker, 1)
        return body.strip(), f"{marker}{appendix}".strip()
    return profile_md.strip(), ""


def highlight_quote_in_raw_text(raw_text: str, verbatim_quote: str) -> tuple[str, bool]:
    """Safely HTML-escape raw_text and wrap the verbatim quote span in <mark>...</mark>."""
    if not raw_text:
        return "<em>Source raw_text unavailable.</em>", False

    quote_clean = re.sub(r"\s+", " ", (verbatim_quote or "")).strip()
    if len(quote_clean) >= 8:
        tokens = [re.escape(tok) for tok in quote_clean.split(" ") if tok]
        if tokens:
            pattern = r"\s+".join(tokens)
            match = re.search(pattern, raw_text, flags=re.IGNORECASE)
            if match:
                s, e = match.span()
                highlighted = (
                    f"{html.escape(raw_text[:s])}"
                    f"<mark style='background:#fef08a; padding:2px 4px; border-radius:3px; font-weight:600;'>"
                    f"{html.escape(raw_text[s:e])}</mark>"
                    f"{html.escape(raw_text[e:])}"
                )
                return highlighted, True

        alignment = fuzz.partial_ratio_alignment(quote_clean.lower(), raw_text.lower())
        if alignment is not None and alignment.score >= 75.0:
            s, e = alignment.dest_start, alignment.dest_end
            if 0 <= s < e <= len(raw_text):
                highlighted = (
                    f"{html.escape(raw_text[:s])}"
                    f"<mark style='background:#fef08a; padding:2px 4px; border-radius:3px; font-weight:600;'>"
                    f"{html.escape(raw_text[s:e])}</mark>"
                    f"{html.escape(raw_text[e:])}"
                )
                return highlighted, True

    return html.escape(raw_text), False


def prob_badge_html(verdict: str, prob: float, det_pass: bool) -> str:
    """Return a single-line color-coded HTML pill badge for verdict and 0-100% score."""
    pct = int(round(prob * 100))
    if verdict == "SUPPORTED" and det_pass and prob >= config.SURVIVAL_PROB_THRESHOLD:
        bg, fg, border = "#dcfce7", "#166534", "#86efac"
        status_txt = "PASSED"
    elif verdict == "DISTORTED":
        bg, fg, border = "#fef3c7", "#92400e", "#fcd34d"
        status_txt = "DISTORTED"
    else:
        bg, fg, border = "#fee2e2", "#991b1b", "#fca5a5"
        status_txt = "REJECTED"

    return (
        f"<span style='display:inline-block; background:{bg}; color:{fg}; "
        f"border:1px solid {border}; padding:2px 9px; border-radius:999px; "
        f"font-size:0.80rem; font-weight:600;'>"
        f"{html.escape(status_txt)} &bull; {html.escape(verdict)} &bull; {pct}% (p={prob:.2f})"
        f"</span>"
    )


def prepare_blind_order(rows: list[dict[str, Any]], seed: int = 42) -> list[int]:
    """Return a deterministic shuffled index order so grounded & baseline items are blind."""
    indices = list(range(len(rows)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    return indices


def _render_flow_arrow(label: str = "") -> None:
    """Render a spacious, zero-indent transition arrow and pill between stage cards."""
    label_pill = (
        f"<span style='display:inline-block; background:#f1f5f9; border:1px solid #cbd5e1; "
        f"color:#1e293b; padding:4px 14px; border-radius:999px; font-size:0.90rem; font-weight:600; "
        f"margin-left:10px; vertical-align:middle;'>{html.escape(label)}</span>"
        if label
        else ""
    )
    st.markdown(
        f"<div style='text-align:center; padding:14px 0; margin:4px 0;'>"
        f"<span style='color:#0f4c81; font-size:1.65rem; font-weight:800; vertical-align:middle;'>&darr;</span>"
        f"{label_pill}</div>",
        unsafe_allow_html=True,
    )


def _render_pipeline_section_header(
    badge: str,
    title: str,
    description: str,
    bg: str = "#f8fafc",
    border: str = "#94a3b8",
    accent: str = "#0f4c81",
) -> None:
    """Render a bold, zero-indent stage header card with muted subtitle text."""
    st.markdown(
        f"<div style='background:{bg}; border:1px solid {border}; border-left:6px solid {accent}; "
        f"border-radius:12px; padding:14px 18px; margin-top:1.1rem; margin-bottom:0.65rem;'>"
        "<div style='display:flex; align-items:center; gap:10px; flex-wrap:wrap;'>"
        f"<span style='background:#ffffff; color:{accent}; border:1.5px solid {border}; border-radius:999px; "
        f"padding:3px 11px; font-size:0.82rem; font-weight:800; letter-spacing:0.04em; text-transform:uppercase;'>"
        f"{html.escape(badge)}</span>"
        f"<span style='font-size:1.32rem; font-weight:800; color:#0f172a; line-height:1.25;'>{html.escape(title)}</span>"
        "</div>"
        f"<div style='font-size:0.96rem; color:#334155; line-height:1.5; margin-top:5px;'>"
        f"{html.escape(description)}</div>"
        "</div>",
        unsafe_allow_html=True,
    )


def _render_macro_banner(
    part_badge: str,
    title: str,
    subtitle: str,
    top_margin: str = "2.2rem",
) -> None:
    """Render a high-contrast dark navy macro banner separating major Tab 1 sections."""
    st.markdown(
        f"<div style='background:linear-gradient(90deg, #0f172a 0%, #1e3a5f 100%); color:#ffffff; "
        f"padding:18px 24px; border-radius:12px; margin-top:{top_margin}; margin-bottom:1.0rem; "
        f"box-shadow:0 4px 12px rgba(15,23,42,0.08);'>"
        "<div style='display:flex; align-items:center; gap:12px; flex-wrap:wrap;'>"
        f"<span style='background:#0284c7; color:#ffffff; border-radius:999px; padding:4px 12px; "
        f"font-size:0.80rem; font-weight:800; letter-spacing:0.05em; text-transform:uppercase;'>"
        f"{html.escape(part_badge)}</span>"
        f"<span style='font-size:1.55rem; font-weight:800; color:#ffffff; line-height:1.25;'>"
        f"{html.escape(title)}</span>"
        "</div>"
        f"<div style='font-size:0.98rem; color:#e2e8f0; line-height:1.5; margin-top:6px;'>"
        f"{html.escape(subtitle)}</div>"
        "</div>",
        unsafe_allow_html=True,
    )


def _render_stage_section_card(
    badge: str,
    title: str,
    description: str,
    body_html: str,
    bg: str,
    header_bg: str,
    border: str,
    accent: str,
) -> None:
    """Render a spacious, color-tinted Stage Card with tinted header band and clean inner HTML."""
    safe_body = re.sub(r"\n{2,}", "\n", body_html.replace("\r\n", "\n")).strip()
    card_html = (
        f"<div style='background:{bg}; border:2px solid {border}; border-radius:14px; "
        f"margin:6px 0; overflow:hidden; box-shadow:0 4px 14px rgba(15,23,42,0.06);'>"
        f"<div style='background:{header_bg}; border-bottom:1px solid {border}; padding:16px 24px;'>"
        "<div style='display:flex; align-items:center; gap:12px; flex-wrap:wrap;'>"
        f"<span style='background:#ffffff; color:{accent}; border:1.5px solid {border}; "
        f"padding:4px 12px; border-radius:999px; font-size:0.84rem; font-weight:800; "
        f"text-transform:uppercase; letter-spacing:0.04em;'>{html.escape(badge)}</span>"
        f"<span style='font-size:1.38rem; font-weight:800; color:#0f172a; line-height:1.25;'>"
        f"{html.escape(title)}</span>"
        "</div>"
        f"<div style='font-size:0.98rem; color:#334155; margin-top:6px; line-height:1.5;'>"
        f"{html.escape(description)}</div>"
        "</div>"
        f"<div style='padding:20px 24px; font-size:1.04rem; line-height:1.62; color:#0f172a;'>"
        f"{safe_body}</div>"
        "</div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)


def _format_all_receipts_cell(claim: AtomicClaim) -> str:
    """Format all SourceReceipts attached to a claim for compact table display."""
    receipts = claim.all_receipts()
    if not receipts:
        return f"[{claim.doc_id}] \"{claim.verbatim_quote}\""
    parts = [
        f"[{r.doc_id}, {r.chunk_id} | {r.source_attribution}] \"{r.verbatim_quote}\""
        for r in receipts
    ]
    return " • ".join(parts)


def _compact_chunk_excerpt_html(raw_text: str, quote: str = "", max_chars: int = 340) -> str:
    """Return a concise paragraph excerpt (with bolded quote when available)."""
    if quote and raw_text:
        para_html, matched = format_paragraph_with_bold_quote(
            raw_text, quote, max_window_chars=max_chars
        )
        if matched:
            return para_html
    clean = re.sub(r"\s+", " ", (raw_text or "")).strip()
    if not clean:
        return "<em>Source paragraph unavailable.</em>"
    if len(clean) > max_chars:
        cut = clean[:max_chars].rsplit(" ", 1)[0].strip() or clean[:max_chars]
        return f"{html.escape(cut)} &hellip;"
    return html.escape(clean)


# ---------------------------------------------------------------------------
# Cached Data Loaders (@st.cache_data)
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def get_cached_mitre_lookup(stix_path_str: str) -> dict[str, str]:
    """Load MITRE Enterprise STIX 2.1 JSON once into a plain {id: name} dictionary."""
    index = MitreStixIndex(Path(stix_path_str))
    return dict(index.active_techniques)


@st.cache_data(show_spinner=False)
def load_cached_bundle_dict(bundle_path_str: str, mtime: float) -> dict[str, Any] | None:
    """Load a cached PipelineRunBundle JSON keyed by mtime so reruns stay fast."""
    _ = mtime
    path = Path(bundle_path_str)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_cached_csv_rows(csv_path_str: str, mtime: float) -> list[dict[str, str]]:
    """Load human_eval_template.csv rows keyed by file mtime."""
    _ = mtime
    path = Path(csv_path_str)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def _get_bundle_from_disk(mode: str) -> PipelineRunBundle | None:
    path = config.ARTIFACTS_DIR / f"{mode}_bundle.json"
    if not path.exists():
        return None
    raw = load_cached_bundle_dict(str(path), path.stat().st_mtime)
    return PipelineRunBundle.model_validate(raw) if raw else None


def ensure_default_cached_bundles() -> tuple[PipelineRunBundle | None, PipelineRunBundle | None]:
    """Ensure grounded and baseline cached bundles exist on disk (bootstrapping mock smoke cache if missing)."""
    grounded = _get_bundle_from_disk("grounded")
    baseline = _get_bundle_from_disk("baseline")
    needs_grounded = grounded is None or (grounded.consolidated_claims_count == 0 and len(grounded.claims) > 45)
    needs_baseline = baseline is None
    if not needs_grounded and not needs_baseline:
        return grounded, baseline

    source_dir = (
        config.RAW_TEST_DIR
        if config.RAW_TEST_DIR.exists() and corpus_files(config.RAW_TEST_DIR)
        else config.SYNTHETIC_FIXTURES_DIR
    )
    with st.spinner(f"Initializing cached {config.TARGET_TEST_ACTOR} demo bundles on first launch..."):
        mock_llm = MockCTILLMClient()
        if needs_grounded:
            run_grounded(actor=config.TARGET_TEST_ACTOR, input_dir=source_dir, llm=mock_llm)
            load_cached_bundle_dict.clear()
            load_cached_csv_rows.clear()
        if needs_baseline:
            run_baseline(actor=config.TARGET_TEST_ACTOR, input_dir=source_dir, llm=mock_llm)
            load_cached_bundle_dict.clear()
            load_cached_csv_rows.clear()

    return _get_bundle_from_disk("grounded"), _get_bundle_from_disk("baseline")


def _enrich_csv_rows_with_chunks(
    rows: list[dict[str, str]],
    bundles: list[PipelineRunBundle | None],
) -> list[dict[str, str]]:
    """Backfill situating_header and raw_text from cached bundles if older CSV lacks them."""
    chunk_lookup: dict[tuple[str, str], tuple[str, str]] = {}
    for bundle in bundles:
        if bundle is None:
            continue
        for ch in bundle.chunks:
            chunk_lookup[(bundle.mode, ch.chunk_id)] = (ch.situating_header, ch.raw_text)

    enriched: list[dict[str, str]] = []
    for row in rows:
        item = dict(row)
        mode = item.get("run_mode", "")
        cid = item.get("chunk_id", "")
        if (not item.get("raw_text") or not item.get("situating_header")) and (mode, cid) in chunk_lookup:
            sit, raw = chunk_lookup[(mode, cid)]
            if not item.get("situating_header"):
                item["situating_header"] = sit
            if not item.get("raw_text"):
                item["raw_text"] = raw
        item.setdefault("reviewer", "")
        item.setdefault("human_verdict", "")
        enriched.append(item)
    return enriched


def _save_annotation_rows_to_csv(rows: list[dict[str, str]], csv_path: Path) -> None:
    if not rows:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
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
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _make_stage3_validator(validator_choice: str, llm: Any) -> Any:
    """Instantiate the selected Stage 3 validator."""
    if validator_choice == "nli_cross_encoder":
        return FrozenNLICrossEncoderValidator()
    if validator_choice == "openweight":
        return OpenWeightValidator(llm_fallback=llm)
    return ZeroShotAPIValidator(llm=llm)


def _run_grounded_and_baseline_pair(
    advisory_dir: Path,
    actor: str,
    validator_choice: str,
) -> tuple[PipelineRunBundle, PipelineRunBundle]:
    """Run both Grounded Pipeline (Stages 0-4) and Naive Baseline on advisory_dir."""
    llm = get_llm_backend(force_mock=False, require_live=False)
    mitre_index = MitreStixIndex(allow_seed=llm.is_mock)
    attribution = doc_attribution(advisory_dir)
    run_meta = {
        "backend": "mock" if llm.is_mock else "live",
        "generator_model": config.GENERATOR_MODEL,
        "validator_model": config.VALIDATOR_MODEL,
        "corpus_dir": str(advisory_dir),
    }
    validator = _make_stage3_validator(validator_choice, llm)

    chunks = ingest_directory(advisory_dir, llm)
    chunks_by_id = {ch.chunk_id: ch for ch in chunks}
    raw_claims, extract_stats = extract_all_claims_with_stats(chunks=chunks, actor=actor, llm=llm)
    pruned_claims = []
    raw_det_details = {}
    for c in raw_claims:
        pruned_c, det = audit_and_prune_claim_receipts(c, chunks_by_id, mitre_index, attribution)
        pruned_claims.append(pruned_c)
        raw_det_details[pruned_c.claim_id] = det
    det_pass_count = sum(1 for d in raw_det_details.values() if d.deterministic_pass)

    claims = consolidate_claims(
        claims=pruned_claims,
        det_details=raw_det_details,
        actor=actor,
        llm=llm,
    )
    det_details = run_deterministic_checks(claims, chunks_by_id, mitre_index, attribution)
    validations = validator.validate_claims(claims, chunks_by_id, det_details)
    surviving = filter_surviving_claims(claims, validations)
    grounded_md = synthesize_grounded_profile(actor=actor, surviving_pairs=surviving, llm=llm)

    grounded_bundle = PipelineRunBundle(
        mode="grounded",
        actor=actor,
        total_chunks=extract_stats["total_chunks"],
        skipped_chunks=extract_stats["skipped_chunks"],
        raw_claims_count=len(raw_claims),
        post_stage2_claims_count=det_pass_count,
        consolidated_claims_count=len(claims),
        chunks=chunks,
        claims=claims,
        deterministic_details=det_details,
        validations=validations,
        reference_labels={v.claim_id: v.verdict for v in validations},
        profile_markdown=grounded_md,
        **run_meta,
    )

    raw_advisories = read_raw_advisories_text(advisory_dir)
    base_md, base_claims, naive_probs = run_naive_baseline(
        raw_advisories=raw_advisories,
        chunks=chunks,
        actor=actor,
        llm=llm,
    )
    base_det = run_deterministic_checks(base_claims, chunks_by_id, mitre_index, attribution)
    base_vals = validator.validate_claims(base_claims, chunks_by_id, base_det)
    baseline_bundle = PipelineRunBundle(
        mode="baseline",
        actor=actor,
        chunks=chunks,
        claims=base_claims,
        deterministic_details=base_det,
        validations=base_vals,
        naive_probs=naive_probs,
        reference_labels={v.claim_id: v.verdict for v in base_vals},
        profile_markdown=base_md,
        **run_meta,
    )
    return grounded_bundle, baseline_bundle


def _pick_default_trace_chunk_index(bundle: PipelineRunBundle) -> int:
    """Default to a chunk that demonstrates both a SUPPORTED claim and a caught DISTORTED/UNSUPPORTED one."""
    val_map = {v.claim_id: v for v in bundle.validations}
    chunk_verdicts: dict[str, set[str]] = {}
    for claim in bundle.claims:
        v = val_map.get(claim.claim_id)
        if v:
            chunk_verdicts.setdefault(claim.chunk_id, set()).add(v.verdict)

    for idx, ch in enumerate(bundle.chunks):
        verdicts = chunk_verdicts.get(ch.chunk_id, set())
        if "SUPPORTED" in verdicts and ("DISTORTED" in verdicts or "UNSUPPORTED" in verdicts):
            return idx
    return 0


# ---------------------------------------------------------------------------
# Minimal, Uncluttered Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🛡️ CTI Receipts")
    st.caption("Receipts Without Overconfidence")

    live_ready = has_live_api_keys(config.GENERATOR_MODEL, config.VALIDATOR_MODEL)
    mode_badge = "🟢 Live LiteLLM APIs" if live_ready else "🟡 Offline MockCTILLMClient"
    st.markdown(f"**Backend:** {mode_badge}")
    mitre_lookup = get_cached_mitre_lookup(str(config.MITRE_STIX_PATH))
    st.caption(f"MITRE STIX cache: **{len(mitre_lookup)}** active techniques")

    validator_choice = "api" if live_ready else "nli_cross_encoder"
    with st.expander("Model & API Settings", expanded=False):
        st.markdown(
            f"- **Generator:** `{config.GENERATOR_MODEL}`\n"
            f"- **Validator:** `{config.VALIDATOR_MODEL}`"
        )
        validator_labels = {
            "api": "ZeroShotAPIValidator (K=5)",
            "nli_cross_encoder": "Frozen DeBERTa NLI + Det (Offline)",
            "openweight": "OpenWeightValidator (RLCR)",
        }
        validator_choice = st.radio(
            "Stage 3 Validator",
            options=["api", "nli_cross_encoder", "openweight"],
            format_func=lambda v: validator_labels[v],
            index=0 if live_ready else 1,
        )
        openai_in = st.text_input("OPENAI_API_KEY", type="password", key="ui_openai_key")
        anthropic_in = st.text_input("ANTHROPIC_API_KEY", type="password", key="ui_anthropic_key")
        gemini_in = st.text_input("GEMINI_API_KEY", type="password", key="ui_gemini_key")
        if st.button("Apply Session Keys", use_container_width=True):
            import os

            if openai_in.strip():
                os.environ["OPENAI_API_KEY"] = openai_in.strip()
            if anthropic_in.strip():
                os.environ["ANTHROPIC_API_KEY"] = anthropic_in.strip()
            if gemini_in.strip():
                os.environ["GEMINI_API_KEY"] = gemini_in.strip()
            st.rerun()


cached_grounded, cached_baseline = ensure_default_cached_bundles()

if "custom_bundles" not in st.session_state:
    st.session_state["custom_bundles"] = {}

# ---------------------------------------------------------------------------
# Main 4-Tab Interface (Default Tab = Pipeline Walkthrough)
# ---------------------------------------------------------------------------

st.title("Grounded & Calibrated CTI Capability Profiler")

tab_walkthrough, tab_inspector, tab_blind, tab_metrics = st.tabs(
    [
        "Pipeline Walkthrough",
        "Receipt Inspector & Upload",
        "Blind Human Annotation",
        "Calibration Metrics",
    ]
)


# ===========================================================================
# TAB 1: Pipeline Walkthrough (1. Test Prompt, 2. Box Flowchart, 3. Outputs)
# ===========================================================================

with tab_walkthrough:
    _render_macro_banner(
        "Part 1 · Input",
        "1. Threat Advisory Corpus & Assessment Prompt",
        "Loads raw public threat advisories (stripping HTML/PDF boilerplate to plain text) and defines the intelligence question for the target actor.",
        top_margin="0.4rem",
    )
    walk_mode = st.radio(
        "Walkthrough Source",
        options=[f"Cached {config.TARGET_TEST_ACTOR} Run", "Run Custom Plain-Text Snippet"],
        horizontal=True,
        label_visibility="collapsed",
    )

    walk_grounded = cached_grounded
    walk_baseline = cached_baseline

    if walk_mode == f"Cached {config.TARGET_TEST_ACTOR} Run":
        st.caption(
            f"Target: **{config.TARGET_TEST_ACTOR}** &nbsp;|&nbsp; Corpus: `{config.RAW_TEST_DIR.name}` "
            "&nbsp;|&nbsp; Preserving ICD 203 epistemic qualifiers & verbatim receipts"
        )
        with st.expander("Test Prompt & Input Corpus Preview", expanded=False):
            st.info(DEFAULT_TEST_PROMPT)
            advisories_preview = read_raw_advisories_text(config.RAW_TEST_DIR)
            for doc_id, text in advisories_preview.items():
                st.markdown(f"**`{doc_id}`**")
                st.text(text[:1200] + ("..." if len(text) > 1200 else ""))
    else:
        with st.form("walkthrough_custom_form"):
            custom_actor = st.text_input("Threat Actor (example snippet is illustrative)", value="Volt Typhoon")
            custom_prompt = st.text_area("Test Prompt", value=DEFAULT_TEST_PROMPT, height=80)
            custom_excerpt = st.text_area(
                "Advisory Text (any HTML/CSS is stripped automatically to plain text)",
                value=DEFAULT_CUSTOM_EXCERPT,
                height=125,
            )
            run_walk_btn = st.form_submit_button("Run Walkthrough", type="primary")

        if run_walk_btn and custom_excerpt.strip():
            plain_excerpt = strip_html_to_plain_text(custom_excerpt)
            with st.status("Running Pipeline Walkthrough (Grounded vs. Naive)...", expanded=True) as status:
                with tempfile.TemporaryDirectory() as tmp_dir:
                    tmp_path = Path(tmp_dir)
                    txt_doc = (
                        f"# {custom_actor} Test Advisory\n"
                        f"Plain-text advisory excerpt.\n\n"
                        f"## Technical Observations\n"
                        f"{plain_excerpt}\n"
                    )
                    (tmp_path / "custom_advisory.txt").write_text(txt_doc, encoding="utf-8")
                    st.write("Executing Stages 0–4 and Naive Baseline...")
                    cg, cb = _run_grounded_and_baseline_pair(tmp_path, custom_actor, validator_choice)
                st.session_state["walkthrough_custom_pair"] = (cg.model_dump(), cb.model_dump(), custom_prompt)
                status.update(label="Walkthrough Complete", state="complete", expanded=False)

        if "walkthrough_custom_pair" in st.session_state:
            cg_raw, cb_raw, _ = st.session_state["walkthrough_custom_pair"]
            walk_grounded = PipelineRunBundle.model_validate(cg_raw)
            walk_baseline = PipelineRunBundle.model_validate(cb_raw)

    if walk_grounded is None or walk_baseline is None:
        st.warning("Cached bundles not found. Run `python run_pipeline.py --mode eval` or run a custom snippet above.")
    else:
        g_surv = compute_survival_metrics(walk_grounded.claims, walk_grounded.validations)
        b_surv = compute_survival_metrics(walk_baseline.claims, walk_baseline.validations)
        g_val_map = {v.claim_id: v for v in walk_grounded.validations}
        b_val_map = {v.claim_id: v for v in walk_baseline.validations}
        g_det_map = walk_grounded.deterministic_details

        _render_macro_banner(
            "Part 2 · Pipeline",
            "2. Step-by-Step Pipeline Flowchart",
            "Tracks how source paragraphs move through relevance classification, verbatim claim extraction, deterministic fact-checking, consolidation, entailment calibration, and synthesis.",
        )

        # 5-step Funnel Metrics
        total_chunks = walk_grounded.total_chunks or len(walk_grounded.chunks)
        skipped_chunks = walk_grounded.skipped_chunks
        raw_claims_n = walk_grounded.raw_claims_count or len(walk_grounded.claims)
        consolidated_n = walk_grounded.consolidated_claims_count or len(walk_grounded.claims)
        fn1, fn2, fn3, fn4, fn5 = st.columns(5)
        fn1.metric("Raw Chunks", total_chunks)
        fn2.metric("Chunks Skipped", skipped_chunks, help="Boilerplate, disclaimers, mitigations, IoCs, other actors")
        fn3.metric("Raw Claims (0-3/chunk)", raw_claims_n)
        fn4.metric("Consolidated Claims", consolidated_n)
        fn5.metric("Verified Surviving", g_surv["surviving_count"])

        default_idx = _pick_default_trace_chunk_index(walk_grounded)
        chunk_labels = [
            f"{ch.doc_id} — {ch.section_title} ({ch.chunk_id})" for ch in walk_grounded.chunks
        ]
        selected_chunk_idx = st.selectbox(
            "Paragraph Example to Trace Through Each Pipeline Section",
            options=list(range(len(walk_grounded.chunks))),
            index=default_idx,
            format_func=lambda i: chunk_labels[i],
        )
        traced_chunk = walk_grounded.chunks[selected_chunk_idx]
        direct_claims = [
            c
            for c in walk_grounded.claims
            if c.chunk_id == traced_chunk.chunk_id
            or any(r.chunk_id == traced_chunk.chunk_id for r in c.all_receipts())
        ]
        is_skipped_chunk, skip_reason = is_non_capability_chunk(traced_chunk, walk_grounded.actor)
        if direct_claims:
            traced_claims = direct_claims
        elif walk_grounded.claims:
            traced_claims = [max(walk_grounded.claims, key=lambda c: len(c.all_receipts()))]
        else:
            traced_claims = []

        # Compute Brier comparison early so Stage 5 cards & Final Output Comparisons share exact numbers
        _walk_labels = load_human_eval_labels(config.HUMAN_EVAL_CSV_PATH)
        g_human_pairs = [
            (
                1 if _walk_labels[(walk_grounded.mode, c.claim_id)] == "SUPPORTED" else 0,
                g_val_map[c.claim_id].calibrated_prob if c.claim_id in g_val_map else 0.0,
            )
            for c in walk_grounded.claims
            if (walk_grounded.mode, c.claim_id) in _walk_labels
        ]
        b_human_pairs = [
            (
                1 if _walk_labels[(walk_baseline.mode, c.claim_id)] == "SUPPORTED" else 0,
                walk_baseline.naive_probs.get(c.claim_id, 0.90),
            )
            for c in walk_baseline.claims
            if (walk_baseline.mode, c.claim_id) in _walk_labels
        ]

        if g_human_pairs and b_human_pairs:
            gy_arr, gp_arr = zip(*g_human_pairs)
            by_arr, bp_arr = zip(*b_human_pairs)
            g_brier_val = compute_brier_score(np.array(gy_arr, dtype=int), np.array(gp_arr, dtype=float))
            b_brier_val = compute_brier_score(np.array(by_arr, dtype=int), np.array(bp_arr, dtype=float))
            brier_basis = f"Scored against human labels ({len(g_human_pairs)} grounded, {len(b_human_pairs)} baseline)."
        else:
            gy_arr = np.array(
                [
                    1
                    if (
                        c.claim_id in g_val_map
                        and g_val_map[c.claim_id].deterministic_pass
                        and g_val_map[c.claim_id].verdict == "SUPPORTED"
                    )
                    else 0
                    for c in walk_grounded.claims
                ],
                dtype=int,
            )
            gp_arr = np.array(
                [
                    g_val_map[c.claim_id].calibrated_prob if c.claim_id in g_val_map else 0.0
                    for c in walk_grounded.claims
                ],
                dtype=float,
            )
            by_arr = np.array(
                [
                    1
                    if (
                        c.claim_id in b_val_map
                        and b_val_map[c.claim_id].deterministic_pass
                        and b_val_map[c.claim_id].verdict == "SUPPORTED"
                    )
                    else 0
                    for c in walk_baseline.claims
                ],
                dtype=int,
            )
            bp_arr = np.array(
                [walk_baseline.naive_probs.get(c.claim_id, 0.90) for c in walk_baseline.claims],
                dtype=float,
            )
            g_brier_val = compute_brier_score(gy_arr, gp_arr)
            b_brier_val = compute_brier_score(by_arr, bp_arr)
            brier_basis = "Scored against Stage 2–3 audit verdicts (add human labels in Blind Human Annotation tab to score against human ground truth)."

        stage_layout_mode = st.radio(
            "Pipeline Walkthrough Layout",
            options=["All Stages Separated (Recommended)", "Single-Stage Split View"],
            horizontal=True,
            label_visibility="collapsed",
        )

        if stage_layout_mode == "All Stages Separated (Recommended)":
            def _clean_text(text: str) -> str:
                return re.sub(r"\s+", " ", (text or "")).strip()

            inner_card_style = (
                "background:#ffffff; border:1px solid #cbd5e1; border-radius:10px; "
                "padding:14px 18px; margin-top:10px; font-size:1.04rem; line-height:1.58; color:#0f172a;"
            )
            pill_style = (
                "display:inline-block; background:#f1f5f9; border:1px solid #cbd5e1; color:#334155; "
                "border-radius:999px; padding:2px 10px; font-size:0.84rem; font-weight:600; margin-right:6px;"
            )

            # STAGE 0: Sky palette
            raw_disp_safe = _compact_chunk_excerpt_html(
                traced_chunk.raw_text,
                direct_claims[0].primary_quote if direct_claims else "",
                max_chars=340,
            )
            stage0_body = (
                f"<div style='font-size:0.92rem; color:#334155; margin-bottom:10px;'>"
                f"<strong>Document:</strong> <code>{html.escape(traced_chunk.doc_id)}</code> &bull; "
                f"<strong>Section:</strong> {html.escape(traced_chunk.section_title)} &bull; "
                f"<strong>Chunk:</strong> <code>{html.escape(traced_chunk.chunk_id)}</code> &bull; "
                f"{len(traced_chunk.raw_text)} chars</div>"
                f"<div style='background:#ffffff; border-left:4px solid #0369a1; border-radius:8px; "
                f"padding:12px 16px; margin-bottom:12px; font-size:1.02rem; color:#0f172a;'>"
                f"<strong>2-Sentence Context Note:</strong> {html.escape(_clean_text(traced_chunk.situating_header))}</div>"
                f"<div style='{inner_card_style} font-size:0.95rem; max-height:175px; overflow-y:auto;'>{raw_disp_safe}</div>"
            )
            _render_stage_section_card(
                badge="Stage 0",
                title="Document Parser & Context Situator — Split Reports (Stage 0)",
                description="Breaks advisories into section-aware plain-text paragraphs and attaches a 2-sentence context note so pronouns and confidence caveats stay intact.",
                body_html=stage0_body,
                bg="#f0f9ff",
                header_bg="#e0f2fe",
                border="#7dd3fc",
                accent="#0369a1",
            )

            _render_flow_arrow("filter non-capability chunks & extract 0-3 claims with receipts")

            # STAGE 1: Indigo palette
            stage1_parts = [
                f"<div style='font-size:0.94rem; color:#334155; margin-bottom:6px;'>"
                f"Corpus totals: <strong>{skipped_chunks}/{total_chunks}</strong> non-capability chunks skipped &bull; "
                f"<strong>{raw_claims_n}</strong> raw claims extracted.</div>"
            ]
            if not direct_claims:
                reason_txt = skip_reason or "no_capability_claims_or_pruned"
                stage1_parts.append(
                    f"<div style='background:#fef3c7; border:1px solid #fcd34d; border-left:5px solid #d97706; "
                    f"border-radius:10px; padding:14px 18px; margin-top:8px; color:#78350f; font-size:1.02rem;'>"
                    f"<strong>Classifier Decision: SKIPPED (<code>{html.escape(reason_txt)}</code>)</strong> — Returned <code>claims: []</code>. "
                    f"Downstream stages below illustrate the top corroborated claim across the corpus.</div>"
                )
            else:
                for claim in traced_claims[:3]:
                    mitre_str = claim.mitre_id or "None"
                    stage1_parts.append(
                        f"<div style='{inner_card_style}'>"
                        f"<div style='font-size:1.05rem; font-weight:700; color:#0f172a; margin-bottom:8px;'>"
                        f"{html.escape(_clean_text(claim.claim_text))}</div>"
                        f"<div style='margin-bottom:8px;'>"
                        f"<span style='{pill_style}'>Category: {html.escape(claim.category)}</span>"
                        f"<span style='{pill_style}'>Hedging: {html.escape(claim.source_hedging)}</span>"
                        f"<span style='{pill_style}'>MITRE: {html.escape(mitre_str)}</span>"
                        f"</div>"
                        f"<div style='color:#334155; font-size:0.96rem;'>"
                        f"<em>Verbatim Receipt:</em> &ldquo;{html.escape(_clean_text(claim.primary_quote))}&rdquo;</div>"
                        f"</div>"
                    )
            _render_stage_section_card(
                badge="Stage 1",
                title="Relevance Classifier & Claim Extractor — Pull Claims + Receipts (Stage 1)",
                description="Classifies whether a paragraph contains actor capabilities (filtering out boilerplate, defensive mitigations, and IoC tables) and extracts 0–3 claims with verbatim quotes.",
                body_html="".join(stage1_parts),
                bg="#f5f3ff",
                header_bg="#ede9fe",
                border="#c4b5fd",
                accent="#5b21b6",
            )

            _render_flow_arrow("fact-check quotes (>=92%) & MITRE STIX IDs")

            # STAGE 2: Amber palette
            stage2_passed = walk_grounded.post_stage2_claims_count or g_surv["deterministic_pass_count"]
            stage2_parts = [
                f"<div style='font-size:0.94rem; color:#334155; margin-bottom:6px;'>"
                f"<strong>{stage2_passed}</strong> of <strong>{raw_claims_n}</strong> raw claims survived deterministic verification.</div>"
            ]
            for claim in traced_claims[:3]:
                det = g_det_map[claim.claim_id]
                gate_bg, gate_fg, gate_border = (
                    ("#dcfce7", "#166534", "#86efac")
                    if det.deterministic_pass
                    else ("#fee2e2", "#991b1b", "#fca5a5")
                )
                gate_txt = "✅ PASS" if det.deterministic_pass else "❌ BLOCKED"
                valid_cnt = det.valid_receipt_count or 1
                total_cnt = det.total_receipt_count or 1
                stage2_parts.append(
                    f"<div style='{inner_card_style}'>"
                    f"<div style='font-size:1.05rem; font-weight:700; color:#0f172a; margin-bottom:8px;'>"
                    f"<span style='display:inline-block; background:{gate_bg}; color:{gate_fg}; border:1px solid {gate_border}; "
                    f"padding:2px 10px; border-radius:999px; font-size:0.86rem; font-weight:800; margin-right:8px;'>{gate_txt}</span>"
                    f"{html.escape(_clean_text(claim.claim_text))}</div>"
                    f"<div>"
                    f"<span style='{pill_style}'>Valid Receipts: {valid_cnt}/{total_cnt}</span>"
                    f"<span style='{pill_style}'>Quote Match: {det.quote_partial_ratio:.0f}%</span>"
                    f"<span style='{pill_style}'>MITRE Valid: {det.mitre_valid}</span>"
                    f"</div></div>"
                )
            _render_stage_section_card(
                badge="Stage 2",
                title="Deterministic Quote & MITRE Verifier — Fact-Check Quotes & IDs (Stage 2)",
                description="Runs deterministic Python checks—fuzzy substring match (RapidFuzz >= 92%), MITRE ATT&CK STIX lookup, and actor-alias check—to drop fabricated receipts.",
                body_html="".join(stage2_parts),
                bg="#fffbeb",
                header_bg="#fef3c7",
                border="#fcd34d",
                accent="#b45309",
            )

            _render_flow_arrow("cluster overlapping claims & merge top source receipts")

            # STAGE 2.5: Teal palette
            stage25_parts = [
                f"<div style='font-size:0.94rem; color:#334155; margin-bottom:6px;'>"
                f"Merged across chunks into <strong>{consolidated_n}</strong> distinct multi-receipt capability claims.</div>"
            ]
            for claim in traced_claims[:3]:
                receipts = claim.all_receipts()
                rec_items = "".join(
                    f"<li style='margin-top:6px; color:#334155; font-size:0.95rem;'>"
                    f"<strong>[{html.escape(r.doc_id)}, {html.escape(r.chunk_id)} | {html.escape(r.source_attribution)}]</strong> "
                    f"&ldquo;{html.escape(_clean_text(r.verbatim_quote))}&rdquo;</li>"
                    for r in receipts
                )
                stage25_parts.append(
                    f"<div style='{inner_card_style}'>"
                    f"<div style='font-size:1.05rem; font-weight:700; color:#0f172a;'>"
                    f"<span style='{pill_style}'>{len(receipts)} Receipt(s)</span>"
                    f"{html.escape(_clean_text(claim.claim_text))}</div>"
                    f"<ul style='margin:6px 0 0 18px; padding:0;'>{rec_items}</ul>"
                    f"</div>"
                )
            _render_stage_section_card(
                badge="Stage 2.5",
                title="Cross-Chunk Claim Consolidator — Consolidate Across Chunks (Stage 2.5)",
                description="Clusters overlapping claims across paragraphs and merges duplicates into 25–40 dossier-grade capabilities backed by up to 3 corroborating source receipts.",
                body_html="".join(stage25_parts),
                bg="#f0fdfa",
                header_bg="#ccfbf1",
                border="#5eead4",
                accent="#0f766e",
            )

            _render_flow_arrow("classify entailment & calibrate support probability")

            # STAGE 3: Emerald/Mint palette
            stage3_parts = []
            for claim in traced_claims[:3]:
                val = g_val_map[claim.claim_id]
                det = g_det_map[claim.claim_id]
                badge = prob_badge_html(val.verdict, val.calibrated_prob, det.deterministic_pass)
                stage3_parts.append(
                    f"<div style='{inner_card_style}'>"
                    f"<div style='margin-bottom:8px;'>{badge}</div>"
                    f"<div style='font-size:1.05rem; font-weight:700; color:#0f172a; margin-bottom:6px;'>"
                    f"{html.escape(_clean_text(claim.claim_text))}</div>"
                    f"<div style='font-size:0.94rem; color:#475569;'>"
                    f"<strong>Validator Note:</strong> {html.escape(_clean_text(val.rationale))}</div>"
                    f"</div>"
                )
            if not stage3_parts:
                stage3_parts.append(f"<div style='{inner_card_style}'>No claims available to score.</div>")
            _render_stage_section_card(
                badge="Stage 3",
                title="Entailment Classifier & Confidence Calibrator — Score Confidence (Stage 3)",
                description="Classifies each consolidated claim as SUPPORTED, DISTORTED, or UNSUPPORTED against its cited paragraphs (catching hedging upgrades and scope inflation) and assigns a calibrated probability.",
                body_html="".join(stage3_parts),
                bg="#f0fdf4",
                header_bg="#dcfce7",
                border="#86efac",
                accent="#15803d",
            )

            _render_flow_arrow("filter to surviving claims & write cited capability assessment")

            # STAGE 4: Royal Blue palette
            distorted_cnt = g_surv["verdict_counts"].get("DISTORTED", 0)
            unsup_cnt = g_surv["verdict_counts"].get("UNSUPPORTED", 0)
            stage4_parts = [
                f"<div style='font-size:0.94rem; color:#334155; margin-bottom:6px;'>"
                f"Surviving claims included: <strong>{g_surv['surviving_count']}/{g_surv['total_claims']}</strong> "
                f"(<strong>{distorted_cnt}</strong> distorted &amp; <strong>{unsup_cnt}</strong> unsupported excluded).</div>"
            ]
            kept_here = [
                (c, g_val_map[c.claim_id])
                for c in traced_claims[:3]
                if g_val_map[c.claim_id].deterministic_pass
                and g_val_map[c.claim_id].verdict == "SUPPORTED"
                and g_val_map[c.claim_id].calibrated_prob >= config.SURVIVAL_PROB_THRESHOLD
            ]
            if kept_here:
                bullets = "".join(
                    f"<li style='margin-bottom:8px;'>"
                    f"<strong>{html.escape(_clean_text(c.claim_text))}</strong> "
                    f"<span style='color:#1d4ed8;'>{html.escape(', '.join(f'[{r.doc_id}, {r.chunk_id}]' for r in c.all_receipts()))}</span> "
                    f"<span style='{pill_style}'>{html.escape(c.source_hedging)} | {int(round(v.calibrated_prob * 100))}%</span></li>"
                    for c, v in kept_here
                )
                stage4_parts.append(f"<div style='{inner_card_style}'><ul style='margin:0 0 0 18px; padding:0;'>{bullets}</ul></div>")
            else:
                stage4_parts.append(
                    f"<div style='{inner_card_style}'>No claims from this selection survived verification (quarantined before synthesis).</div>"
                )
            _render_stage_section_card(
                badge="Stage 4",
                title="Grounded Dossier Synthesizer — Write the Profile (Stage 4)",
                description="Synthesizes the 5-section executive capability assessment using ONLY verified claims that pass the confidence gate, preserving explicit hedging.",
                body_html="".join(stage4_parts),
                bg="#eff6ff",
                header_bg="#dbeafe",
                border="#93c5fd",
                accent="#1d4ed8",
            )

            _render_flow_arrow("benchmark survival & Brier score against one-shot baseline")

            # STAGE 5: Warm Indigo/Slate palette
            stage5_body = (
                f"<div style='{inner_card_style}'>"
                f"<div style='font-size:1.06rem; font-weight:700; color:#0f172a; margin-bottom:8px;'>"
                f"Grounded Survival vs. Single-Prompt Baseline</div>"
                f"<div>"
                f"<span style='{pill_style}'>Grounded Verified: {g_surv['surviving_count']}/{g_surv['total_claims']} ({g_surv['survival_rate'] * 100:.1f}%)</span>"
                f"<span style='{pill_style}'>Baseline Verified: {b_surv['surviving_count']}/{b_surv['total_claims']} ({b_surv['survival_rate'] * 100:.1f}%)</span>"
                f"<span style='{pill_style}'>Grounded Brier: {g_brier_val:.4f}</span>"
                f"<span style='{pill_style}'>Baseline Brier: {b_brier_val:.4f}</span>"
                f"</div></div>"
            )
            _render_stage_section_card(
                badge="Stage 5",
                title="Calibration & Brier Score Evaluator — Measure Results (Stage 5)",
                description="Evaluates claim survival rate, blind human grading agreement, and Brier calibration error against a single-prompt LLM baseline.",
                body_html=stage5_body,
                bg="#eef2ff",
                header_bg="#e0e7ff",
                border="#a5b4fc",
                accent="#3730a3",
            )
        else:
            stage_options = [
                "Stage 0: Contextual Chunk",
                "Stage 1: Extract (0–3/chunk)",
                "Stage 2: Deterministic Gate",
                "Stage 2.5: Consolidate",
                "Stage 3: Validate & Score",
                "Stage 4–5: Synthesize & Eval",
            ]
            if hasattr(st, "segmented_control"):
                selected_stage = st.segmented_control(
                    "Pipeline Stage",
                    options=stage_options,
                    default=stage_options[0],
                    label_visibility="collapsed",
                )
                if selected_stage is None:
                    selected_stage = stage_options[0]
            else:
                selected_stage = st.radio(
                    "Pipeline Stage",
                    options=stage_options,
                    horizontal=True,
                    label_visibility="collapsed",
                )

            with st.container(border=True):
                left_col, right_col = st.columns([1, 1.15], gap="large")
                with left_col:
                    st.markdown("**Stage Input / Source Context**")
                    st.caption(
                        f"`{traced_chunk.doc_id}` &bull; Section: **{traced_chunk.section_title}** "
                        f"&bull; `{traced_chunk.chunk_id}`"
                    )
                    st.info(f"**2-Sentence Context Note:** {traced_chunk.situating_header}")

                    if not direct_claims:
                        reason_txt = skip_reason or "no_capability_claims_or_pruned"
                        st.warning(
                            f"**Stage 1 Skipped / 0 Claims Kept (`{reason_txt}`):** "
                            "Boilerplate, defensive mitigations, raw IoC tables, or non-capability text yield `[]`."
                        )

                    raw_disp = _compact_chunk_excerpt_html(
                        traced_chunk.raw_text,
                        direct_claims[0].primary_quote
                        if (
                            direct_claims
                            and selected_stage
                            in (
                                "Stage 1: Extract (0–3/chunk)",
                                "Stage 2: Deterministic Gate",
                                "Stage 2.5: Consolidate",
                                "Stage 3: Validate & Score",
                            )
                        )
                        else "",
                        max_chars=340,
                    )
                    st.markdown(
                        f"<div style='background:#f8fafc; border:1px solid #e2e8f0; border-radius:6px; "
                        f"padding:10px 12px; font-size:0.95rem; line-height:1.55; max-height:200px; overflow-y:auto;'>"
                        f"{raw_disp}</div>",
                        unsafe_allow_html=True,
                    )

                with right_col:
                    stage_meta = {
                        "Stage 0: Contextual Chunk": (
                            "Stage 0",
                            "Document Parser & Context Situator",
                            "Strips HTML/PDF into clean paragraphs and adds a 2-sentence context note.",
                        ),
                        "Stage 1: Extract (0–3/chunk)": (
                            "Stage 1",
                            "Relevance Classifier & Claim Extractor",
                            "Skips non-capability paragraphs and extracts 0–3 claims with verbatim quotes.",
                        ),
                        "Stage 2: Deterministic Gate": (
                            "Stage 2",
                            "Deterministic Quote & MITRE Verifier",
                            "Verifies >=92% RapidFuzz quote matches, valid MITRE IDs, and actor checks.",
                        ),
                        "Stage 2.5: Consolidate": (
                            "Stage 2.5",
                            "Cross-Chunk Claim Consolidator",
                            "Merges overlapping claims across chunks with up to 3 source receipts each.",
                        ),
                        "Stage 3: Validate & Score": (
                            "Stage 3",
                            "Entailment Classifier & Confidence Calibrator",
                            "Grades SUPPORTED/DISTORTED/UNSUPPORTED and assigns calibrated probabilities.",
                        ),
                        "Stage 4–5: Synthesize & Eval": (
                            "Stage 4–5",
                            "Grounded Dossier Synthesizer & Brier Evaluator",
                            "Writes the cited assessment from verified claims only and scores Brier error.",
                        ),
                    }
                    b_lbl, t_lbl, d_lbl = stage_meta[selected_stage]
                    _render_pipeline_section_header(b_lbl, t_lbl, d_lbl)
                    if not direct_claims and traced_claims:
                        st.caption(
                            "This paragraph yielded **0** claims directly; showing the top corroborated claim "
                            "below to illustrate downstream stages."
                        )

                    if selected_stage == "Stage 0: Contextual Chunk":
                        with st.container(border=True):
                            st.markdown(f"- **Document:** `{traced_chunk.doc_id}`")
                            st.markdown(f"- **Section:** `{traced_chunk.section_title}`")
                            st.markdown(f"- **Characters:** `{len(traced_chunk.raw_text)}`")
                    elif selected_stage == "Stage 1: Extract (0–3/chunk)":
                        if not direct_claims:
                            with st.container(border=True):
                                st.markdown(
                                    f"Returned `claims: []` (`{skipped_chunks}/{total_chunks}` non-capability chunks filtered)."
                                )
                        else:
                            for claim in traced_claims[:3]:
                                with st.container(border=True):
                                    mitre_str = f"`{claim.mitre_id}`" if claim.mitre_id else "`None`"
                                    st.markdown(f"**Capability Claim (`{claim.category}`):** {claim.claim_text}")
                                    st.caption(f"Hedging: `{claim.source_hedging}` | MITRE: {mitre_str}")
                                    st.markdown(f"*Quote:* \"{claim.primary_quote}\"")
                    elif selected_stage == "Stage 2: Deterministic Gate":
                        st.caption(
                            f"`{walk_grounded.post_stage2_claims_count or g_surv['deterministic_pass_count']}` "
                            f"of `{raw_claims_n}` raw claims survived RapidFuzz >= 92%, MITRE STIX, & actor checks."
                        )
                        for claim in traced_claims[:3]:
                            det = g_det_map[claim.claim_id]
                            gate_icon = "✅ PASS" if det.deterministic_pass else "❌ BLOCKED"
                            with st.container(border=True):
                                st.markdown(f"**{gate_icon}** — {claim.claim_text[:110]}")
                                st.caption(
                                    f"Valid receipts: `{det.valid_receipt_count or 1}/{det.total_receipt_count or 1}` | "
                                    f"Quote match: `{det.quote_partial_ratio:.0f}%` | MITRE valid: `{det.mitre_valid}`"
                                )
                    elif selected_stage == "Stage 2.5: Consolidate":
                        st.caption(
                            f"Merged overlapping raw claims across chunks into `{consolidated_n}` "
                            f"multi-receipt capability claims (up to `{config.MAX_RECEIPTS_PER_CLAIM}` receipts each)."
                        )
                        for claim in traced_claims[:3]:
                            receipts = claim.all_receipts()
                            with st.container(border=True):
                                st.markdown(f"**Consolidated ({len(receipts)} receipt(s)):** {claim.claim_text}")
                                for r in receipts:
                                    st.caption(f"• [{r.doc_id}, {r.chunk_id} | {r.source_attribution}] \"{r.verbatim_quote}\"")
                    elif selected_stage == "Stage 3: Validate & Score":
                        for claim in traced_claims[:3]:
                            val = g_val_map[claim.claim_id]
                            det = g_det_map[claim.claim_id]
                            badge = prob_badge_html(val.verdict, val.calibrated_prob, det.deterministic_pass)
                            with st.container(border=True):
                                st.markdown(badge, unsafe_allow_html=True)
                                st.markdown(claim.claim_text)
                                st.caption(f"Validator note: {val.rationale}")
                    else:
                        kept_here = [
                            (c, g_val_map[c.claim_id])
                            for c in traced_claims[:3]
                            if g_val_map[c.claim_id].deterministic_pass
                            and g_val_map[c.claim_id].verdict == "SUPPORTED"
                            and g_val_map[c.claim_id].calibrated_prob >= config.SURVIVAL_PROB_THRESHOLD
                        ]
                        if kept_here:
                            for c, v in kept_here:
                                pct = int(round(v.calibrated_prob * 100))
                                refs = ", ".join(f"[{r.doc_id}, {r.chunk_id}]" for r in c.all_receipts())
                                with st.container(border=True):
                                    st.markdown(f"- {c.claim_text} {refs} `({c.source_hedging} | {pct}%)`")
                        else:
                            with st.container(border=True):
                                st.write("No claims from this paragraph survived verification.")
                        st.info(
                            f"**Stage 5 Benchmark:** Grounded `{g_surv['surviving_count']}/{g_surv['total_claims']}` "
                            f"vs. Baseline `{b_surv['surviving_count']}/{b_surv['total_claims']}` | "
                            f"Brier `{g_brier_val:.4f}` vs. `{b_brier_val:.4f}`"
                        )

        _render_macro_banner(
            "Part 3 · Outputs",
            "3. Final Output Comparisons",
            "Compares the verified, calibrated capability profile against a single-prompt LLM baseline using full wrapped claims, bolded source paragraphs, and Brier calibration error.",
        )
        c_kpi1, c_kpi2, c_kpi3, c_kpi4 = st.columns(4)
        c_kpi1.metric(
            "Grounded Survival",
            f"{g_surv['surviving_count']}/{g_surv['total_claims']}",
            delta=f"{g_surv['survival_rate'] * 100:.1f}% verified",
        )
        c_kpi2.metric(
            "Baseline Survival",
            f"{b_surv['surviving_count']}/{b_surv['total_claims']}",
            delta=f"{b_surv['survival_rate'] * 100:.1f}% verified",
        )
        c_kpi3.metric(
            "Grounded Brier Score",
            f"{g_brier_val:.4f}",
            delta=f"{g_brier_val - b_brier_val:+.4f} vs Baseline",
            delta_color="inverse",
        )
        c_kpi4.metric("One-Shot Baseline Brier Score", f"{b_brier_val:.4f}")
        st.caption(
            f"{brier_basis} Tables compare each wrapped Claim, quoting Source / Quote paragraph, and Probability True."
        )
        if walk_grounded.backend != "live":
            st.caption("Previewing mock smoke-test run (configure live API keys in sidebar for live LLM results).")

        comp_view = st.radio(
            "Comparison View",
            options=[
                "Grounded Verified Claims",
                "One-Shot Baseline Claims (Audit)",
                "Side-by-Side Written Profiles",
            ],
            horizontal=True,
            label_visibility="collapsed",
        )

        if comp_view == "Grounded Verified Claims":
            grounded_html, grounded_n = build_comparison_table_html(walk_grounded, only_surviving=True)
            with st.container(border=True):
                st.markdown(f"**Grounded & Calibrated Output** ({grounded_n} verified claims)")
                st.markdown(grounded_html, unsafe_allow_html=True)
        elif comp_view == "One-Shot Baseline Claims (Audit)":
            baseline_html, baseline_n = build_comparison_table_html(walk_baseline, only_surviving=False)
            with st.container(border=True):
                st.markdown(
                    f"**One-Shot Baseline Output** ({baseline_n} claims — "
                    f"{b_surv['surviving_count']} verified, "
                    f"{len(walk_baseline.claims) - b_surv['surviving_count']} exaggerated or unsupported)"
                )
                st.markdown(baseline_html, unsafe_allow_html=True)
        else:
            p_left, p_right = st.columns(2, gap="large")
            clean_body, receipts_appendix = strip_receipts_appendix(walk_grounded.profile_markdown)
            with p_left:
                with st.container(border=True):
                    st.markdown("#### Grounded Capability Profile")
                    st.markdown(clean_body)
                    if receipts_appendix:
                        with st.expander("Verified Source Receipts Appendix", expanded=False):
                            st.markdown(receipts_appendix)
            with p_right:
                with st.container(border=True):
                    st.markdown("#### One-Shot Baseline Summary")
                    st.markdown(walk_baseline.profile_markdown)


# ===========================================================================
# TAB 2: Receipt Inspector & Upload (Decluttered)
# ===========================================================================

with tab_inspector:
    source_options: list[str] = []
    if cached_grounded is not None:
        source_options.append(f"Cached Run: {cached_grounded.actor} ({cached_grounded.backend})")
    for run_label in st.session_state["custom_bundles"]:
        source_options.append(run_label)
    source_options.append("Upload CISA Advisory Files (.txt, .md, .pdf, .html)")

    selected_source = st.selectbox("Advisory Source", options=source_options, index=0)
    active_bundle: PipelineRunBundle | None = None

    if selected_source == "Upload CISA Advisory Files (.txt, .md, .pdf, .html)":
        with st.form("upload_pipeline_form"):
            actor_input = st.text_input("Target Threat Actor", value=config.TARGET_TEST_ACTOR)
            uploaded_files = st.file_uploader(
                "Upload CISA/FBI Advisory files (plain text extracted automatically)",
                type=["txt", "md", "pdf", "html", "htm"],
                accept_multiple_files=True,
            )
            submitted = st.form_submit_button("Run Grounded Profiler", type="primary")

        if submitted:
            if not uploaded_files:
                st.warning("Please upload at least one `.txt`, `.md`, `.pdf`, or `.html` advisory.")
            else:
                llm = get_llm_backend(force_mock=False, require_live=False)
                with st.status("Executing Grounded CTI Pipeline...", expanded=True) as status:
                    with tempfile.TemporaryDirectory() as tmp_dir:
                        tmp_path = Path(tmp_dir)
                        for uf in uploaded_files:
                            (tmp_path / uf.name).write_bytes(uf.getvalue())

                        st.write("Stage 0: Parsing sections & generating 2-sentence context notes...")
                        chunks = ingest_directory(tmp_path, llm)
                        chunks_by_id = {ch.chunk_id: ch for ch in chunks}

                        st.write(f"Stage 1: Extracting 0–3 capability claims per chunk for **{actor_input}**...")
                        raw_claims, extract_stats = extract_all_claims_with_stats(chunks=chunks, actor=actor_input, llm=llm)

                        st.write("Stage 2: Fact-checking every SourceReceipt (>=92%) & MITRE STIX ID...")
                        mitre_index = MitreStixIndex(allow_seed=llm.is_mock)
                        pruned_claims = []
                        raw_det_details = {}
                        for c in raw_claims:
                            pruned_c, det = audit_and_prune_claim_receipts(c, chunks_by_id, mitre_index)
                            pruned_claims.append(pruned_c)
                            raw_det_details[pruned_c.claim_id] = det
                        det_pass_count = sum(1 for d in raw_det_details.values() if d.deterministic_pass)

                        st.write("Stage 2.5: Consolidating overlapping claims across chunks...")
                        claims = consolidate_claims(
                            claims=pruned_claims,
                            det_details=raw_det_details,
                            actor=actor_input,
                            llm=llm,
                        )
                        det_details = run_deterministic_checks(claims, chunks_by_id, mitre_index)

                        st.write(f"Stage 3: Scoring confidence via isolated `{validator_choice}` validator...")
                        validator = _make_stage3_validator(validator_choice, llm)
                        validations = validator.validate_claims(claims, chunks_by_id, det_details)

                        st.write("Stage 4: Writing 5-section Capability Assessment from surviving claims ONLY...")
                        surviving = filter_surviving_claims(claims, validations)
                        profile_md = synthesize_grounded_profile(
                            actor=actor_input,
                            surviving_pairs=surviving,
                            llm=llm,
                        )

                    run_key = f"Uploaded Run: {actor_input} ({len(uploaded_files)} files)"
                    new_bundle = PipelineRunBundle(
                        mode="grounded",
                        actor=actor_input,
                        total_chunks=extract_stats["total_chunks"],
                        skipped_chunks=extract_stats["skipped_chunks"],
                        raw_claims_count=len(raw_claims),
                        post_stage2_claims_count=det_pass_count,
                        consolidated_claims_count=len(claims),
                        chunks=chunks,
                        claims=claims,
                        deterministic_details=det_details,
                        validations=validations,
                        reference_labels={v.claim_id: v.verdict for v in validations},
                        profile_markdown=profile_md,
                        backend="mock" if llm.is_mock else "live",
                        generator_model=config.GENERATOR_MODEL,
                        validator_model=config.VALIDATOR_MODEL,
                    )
                    st.session_state["custom_bundles"][run_key] = new_bundle.model_dump()
                    st.session_state["last_uploaded_key"] = run_key
                    status.update(
                        label=f"Completed: {len(surviving)}/{len(claims)} claims survived",
                        state="complete",
                        expanded=False,
                    )
                    active_bundle = new_bundle

        if active_bundle is None and "last_uploaded_key" in st.session_state:
            key = st.session_state["last_uploaded_key"]
            if key in st.session_state["custom_bundles"]:
                active_bundle = PipelineRunBundle.model_validate(
                    st.session_state["custom_bundles"][key]
                )
    elif selected_source.startswith("Uploaded Run:") and selected_source in st.session_state["custom_bundles"]:
        active_bundle = PipelineRunBundle.model_validate(
            st.session_state["custom_bundles"][selected_source]
        )
    else:
        active_bundle = cached_grounded

    if active_bundle is None:
        st.info("No cached run found yet. Run `python run_pipeline.py --mode grounded` or upload advisories above.")
    else:
        metrics = compute_survival_metrics(active_bundle.claims, active_bundle.validations)
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Raw Chunks", active_bundle.total_chunks or len(active_bundle.chunks))
        m2.metric("Chunks Skipped", active_bundle.skipped_chunks)
        m3.metric("Raw Claims", active_bundle.raw_claims_count or metrics["total_claims"])
        m4.metric("Consolidated Claims", active_bundle.consolidated_claims_count or metrics["total_claims"])
        m5.metric(
            "Verified Surviving",
            f"{metrics['surviving_count']}",
            delta=f"{metrics['survival_rate']*100:.1f}% survival",
        )

        val_map = {v.claim_id: v for v in active_bundle.validations}
        chunk_map = {ch.chunk_id: ch for ch in active_bundle.chunks}
        det_map = active_bundle.deterministic_details

        col_profile, col_inspector = st.columns([1.0, 1.25], gap="large")
        with col_profile:
            st.subheader("Sourced Capability Profile")
            st.download_button(
                "Download Profile (.md)",
                data=active_bundle.profile_markdown,
                file_name=f"{active_bundle.actor.lower().replace(' ', '_')}_grounded_profile.md",
                mime="text/markdown",
            )
            clean_body, _ = strip_receipts_appendix(active_bundle.profile_markdown)
            with st.expander("Read Full Written Capability Profile", expanded=False):
                st.markdown(clean_body)

        with col_inspector:
            st.subheader("Claim & Receipt Inspector")
            f1, f2, f3 = st.columns([1.1, 1.0, 1.0])
            status_filter = f1.selectbox(
                "Filter Status",
                options=["All Claims", "Passed (Surviving)", "Rejected: DISTORTED", "Rejected: UNSUPPORTED"],
            )
            all_cats = sorted({c.category for c in active_bundle.claims})
            cat_filter = f2.multiselect("Category", options=all_cats, default=all_cats)
            search_q = f3.text_input("Search Quote / Claim", value="")

            rows_for_table: list[dict[str, Any]] = []
            filtered_cards: list[tuple[Any, Any, Any, Any]] = []
            for claim in active_bundle.claims:
                val = val_map.get(claim.claim_id)
                det = det_map.get(claim.claim_id)
                chunk = chunk_map.get(claim.chunk_id)
                if val is None:
                    continue
                is_passed = (
                    val.deterministic_pass
                    and val.verdict == "SUPPORTED"
                    and val.calibrated_prob >= config.SURVIVAL_PROB_THRESHOLD
                )
                if status_filter == "Passed (Surviving)" and not is_passed:
                    continue
                if status_filter == "Rejected: DISTORTED" and val.verdict != "DISTORTED":
                    continue
                if status_filter == "Rejected: UNSUPPORTED" and val.verdict != "UNSUPPORTED":
                    continue
                if claim.category not in cat_filter:
                    continue
                if search_q.strip():
                    q = search_q.strip().lower()
                    if q not in claim.claim_text.lower() and q not in claim.verbatim_quote.lower():
                        continue

                mitre_label = claim.mitre_id or "-"
                if claim.mitre_id and claim.mitre_id in mitre_lookup:
                    mitre_label = f"{claim.mitre_id} ({mitre_lookup[claim.mitre_id]})"

                rows_for_table.append(
                    {
                        "Status": "PASS" if is_passed else "REJECT",
                        "Verdict": val.verdict,
                        "Calibrated Prob": float(val.calibrated_prob),
                        "Receipts": len(claim.all_receipts()),
                        "Hedging": claim.source_hedging,
                        "MITRE ID": mitre_label,
                        "Claim": claim.claim_text,
                        "Source Quotes": _format_all_receipts_cell(claim),
                    }
                )
                filtered_cards.append((claim, val, det, chunk))

            if rows_for_table:
                inspector_view = st.radio(
                    "View Mode",
                    options=["Receipt Cards (Recommended)", "Compact Table"],
                    horizontal=True,
                )
                if inspector_view == "Compact Table":
                    df_claims = pd.DataFrame(rows_for_table)
                    st.dataframe(
                        df_claims,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Calibrated Prob": st.column_config.ProgressColumn(
                                "Calibrated Prob",
                                min_value=0.0,
                                max_value=1.0,
                                format="%.2f",
                            ),
                        },
                    )
                else:
                    st.markdown("#### Detailed Receipt Cards")
                    for claim, val, det, chunk in filtered_cards:
                        badge = prob_badge_html(val.verdict, val.calibrated_prob, val.deterministic_pass)
                        receipts = claim.all_receipts()
                        expander_title = f"[{val.verdict} | {int(round(val.calibrated_prob * 100))}% | {len(receipts)} receipt(s)] {claim.claim_text[:90]}"
                        with st.expander(expander_title, expanded=False):
                            st.markdown(badge, unsafe_allow_html=True)
                            st.markdown(
                                f"**Hedging:** `{claim.source_hedging}` &nbsp;|&nbsp; "
                                f"**Category:** `{claim.category}` &nbsp;|&nbsp; "
                                f"**MITRE:** `{claim.mitre_id or 'None'}` &nbsp;|&nbsp; "
                                f"**Quote Fuzzy Score:** `{det.quote_partial_ratio if det else 0.0:.1f}%`"
                            )
                            st.markdown(f"**Validator Rationale:** {val.rationale}")
                            st.markdown(f"**Attached SourceReceipts ({len(receipts)}):**")
                            for r_idx, r in enumerate(receipts, start=1):
                                st.markdown(
                                    f"{r_idx}. `{r.doc_id}, {r.chunk_id}` &bull; attribution=`{r.source_attribution}`"
                                )
                                st.code(r.verbatim_quote, language=None)
                                r_chunk = chunk_map.get(r.chunk_id)
                                if r_chunk is not None:
                                    highlighted_html, _ = format_paragraph_with_bold_quote(
                                        r_chunk.raw_text, r.verbatim_quote, max_window_chars=340
                                    )
                                    st.markdown(
                                        f"<div style='background:#f8fafc; border-left:3px solid #0f4c81; "
                                        f"padding:10px 12px; border-radius:4px; font-size:0.9rem; margin-bottom:8px;'>"
                                        f"<strong>Source Excerpt ({html.escape(r_chunk.doc_id)} / {html.escape(r_chunk.chunk_id)}):</strong><br/>"
                                        f"{highlighted_html}</div>",
                                        unsafe_allow_html=True,
                                    )
            else:
                st.info("No claims match the active filters.")


# ===========================================================================
# TAB 3: Blind Human Annotation Studio
# ===========================================================================

with tab_blind:
    st.subheader("Blind Human Annotation Studio")
    st.caption(
        "Source system (`grounded` vs `baseline`), raw `claim_id`, and validator predictions are hidden "
        "and shuffled to prevent grading bias."
    )

    csv_path = config.HUMAN_EVAL_CSV_PATH
    if "annotation_rows" not in st.session_state:
        mtime = csv_path.stat().st_mtime if csv_path.exists() else 0.0
        raw_rows = load_cached_csv_rows(str(csv_path), mtime)
        st.session_state["annotation_rows"] = _enrich_csv_rows_with_chunks(
            raw_rows, [cached_grounded, cached_baseline]
        )

    ann_rows: list[dict[str, str]] = st.session_state["annotation_rows"]

    if not ann_rows:
        st.info(
            "No rows found in `data/human_eval_template.csv`. "
            "Run `python run_pipeline.py --mode grounded` and `--mode baseline` first."
        )
    else:
        blind_order = prepare_blind_order(ann_rows, seed=42)
        graded_count = sum(
            1
            for r in ann_rows
            if (r.get("human_verdict") or "").strip().upper()
            in ("SUPPORTED", "DISTORTED", "UNSUPPORTED")
        )

        c_rev, c_prog, c_filt = st.columns([1.2, 1.3, 1.0])
        with c_rev:
            reviewer_name = st.text_input(
                "Reviewer Name",
                value=st.session_state.get("reviewer_name", "analyst_1"),
                key="blind_reviewer_input",
            )
            st.session_state["reviewer_name"] = reviewer_name
        with c_prog:
            st.markdown(f"**Grading Progress:** {graded_count} / {len(ann_rows)} items completed")
            st.progress(graded_count / max(1, len(ann_rows)))
        with c_filt:
            show_ungraded_only = st.checkbox("Show ungraded items only", value=False)

        visible_positions = [
            pos
            for pos in range(len(blind_order))
            if not show_ungraded_only
            or (ann_rows[blind_order[pos]].get("human_verdict") or "").strip().upper()
            not in ("SUPPORTED", "DISTORTED", "UNSUPPORTED")
        ]

        if not visible_positions:
            st.success("All blind evaluation items have been graded! Head to Calibration Metrics or export your CSV below.")
        else:
            if "blind_cursor" not in st.session_state:
                st.session_state["blind_cursor"] = 0
            cursor = min(max(0, st.session_state["blind_cursor"]), len(visible_positions) - 1)
            st.session_state["blind_cursor"] = cursor

            nav_prev, nav_lbl, nav_next = st.columns([1, 2, 1])
            with nav_prev:
                if st.button("⬅ Previous", use_container_width=True, disabled=(cursor == 0)):
                    st.session_state["blind_cursor"] = max(0, cursor - 1)
                    st.rerun()
            with nav_next:
                if st.button(
                    "Next ➡",
                    use_container_width=True,
                    disabled=(cursor >= len(visible_positions) - 1),
                ):
                    st.session_state["blind_cursor"] = min(len(visible_positions) - 1, cursor + 1)
                    st.rerun()

            blind_pos = visible_positions[cursor]
            row_idx = blind_order[blind_pos]
            item = ann_rows[row_idx]
            with nav_lbl:
                current_grade = (item.get("human_verdict") or "").strip().upper() or "UNGRADED"
                st.markdown(
                    f"<div style='text-align:center; padding-top:6px;'>"
                    f"<strong>Blind Item #{blind_pos + 1} of {len(ann_rows)}</strong> "
                    f"&nbsp;|&nbsp; Status: <code>{html.escape(current_grade)}</code>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            with st.container(border=True):
                st.markdown(f"**Claim Text:** {item.get('claim_text', '')}")
                st.markdown(
                    f"**Claimed Source Hedging:** `{item.get('source_hedging', 'unspecified')}` "
                    f"&nbsp;|&nbsp; **Category:** `{item.get('category', '')}` "
                    f"&nbsp;|&nbsp; **MITRE ID:** `{item.get('mitre_id') or 'None'}`"
                )
                if item.get("situating_header"):
                    st.markdown(f"**Context Note:** {item['situating_header']}")

                quotes_to_highlight: list[str] = []
                if item.get("all_receipts_json"):
                    try:
                        parsed_recs = json.loads(item["all_receipts_json"])
                        quotes_to_highlight = [
                            str(r.get("verbatim_quote", "")).strip()
                            for r in parsed_recs
                            if r.get("verbatim_quote")
                        ]
                    except Exception:
                        quotes_to_highlight = []
                if not quotes_to_highlight and item.get("verbatim_quote"):
                    quotes_to_highlight = [item["verbatim_quote"]]

                raw_block = item.get("raw_text", "")
                highlighted_src = html.escape(raw_block) if raw_block else "<em>Source raw_text unavailable.</em>"
                any_found = False
                for q_text in quotes_to_highlight:
                    # Highlight on raw text segments sequentially if single quote or mark each match
                    h_attempt, q_found = highlight_quote_in_raw_text(raw_block, q_text)
                    if q_found:
                        any_found = True
                        if len(quotes_to_highlight) == 1:
                            highlighted_src = h_attempt
                        else:
                            # Append concise highlighted quote badge when multiple chunks are concatenated
                            st.caption(f"Receipt Quote: \"{q_text}\"")
                if len(quotes_to_highlight) > 1 and quotes_to_highlight:
                    highlighted_src, any_found = highlight_quote_in_raw_text(
                        raw_block, quotes_to_highlight[0]
                    )
                if not any_found:
                    st.warning("Verbatim quote did not match strongly inside source paragraph (likely fabricated or paraphrased).")
                st.markdown(
                    f"<div style='background:#f8fafc; border:1px solid #e2e8f0; border-radius:6px; "
                    f"padding:12px 14px; line-height:1.55;'>"
                    f"<strong>Source Paragraph (Highlighted Receipt):</strong><br/>{highlighted_src}"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            b1, b2, b3 = st.columns(3)

            def _record_blind_verdict(verdict: VerdictLiteral) -> None:
                ann_rows[row_idx]["human_verdict"] = verdict
                ann_rows[row_idx]["reviewer"] = reviewer_name.strip() or "anonymous"
                _save_annotation_rows_to_csv(ann_rows, csv_path)
                load_cached_csv_rows.clear()
                if cursor < len(visible_positions) - 1:
                    st.session_state["blind_cursor"] = cursor + 1

            if b1.button("✅ SUPPORTED", use_container_width=True, type="primary"):
                _record_blind_verdict("SUPPORTED")
                st.rerun()
            if b2.button("⚠️ DISTORTED", use_container_width=True):
                _record_blind_verdict("DISTORTED")
                st.rerun()
            if b3.button("❌ UNSUPPORTED", use_container_width=True):
                _record_blind_verdict("UNSUPPORTED")
                st.rerun()

        csv_buffer = io.StringIO()
        if ann_rows:
            fieldnames = list(ann_rows[0].keys())
            writer = csv.DictWriter(csv_buffer, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(ann_rows)
        safe_rev = re.sub(r"[^a-zA-Z0-9_-]+", "_", reviewer_name.strip() or "analyst")
        st.download_button(
            "Export Graded Annotations CSV",
            data=csv_buffer.getvalue(),
            file_name=f"human_eval_graded_{safe_rev}.csv",
            mime="text/csv",
        )


# ===========================================================================
# TAB 4: Calibration & Ablation Metrics
# ===========================================================================

with tab_metrics:
    st.subheader("Calibration & Ablation Metrics (Naive Baseline vs. Grounded Validator)")

    if cached_grounded is None or cached_baseline is None:
        st.info(
            "Both cached Grounded and Baseline bundles are required. "
            "Run `python run_pipeline.py --mode grounded` and `python run_pipeline.py --mode baseline`."
        )
    else:
        ann_rows_live: list[dict[str, str]] = st.session_state.get("annotation_rows", [])
        human_map: dict[tuple[str, str], VerdictLiteral] = {}
        for row in ann_rows_live:
            hv = (row.get("human_verdict") or "").strip().upper()
            mode = (row.get("run_mode") or "").strip()
            cid = (row.get("claim_id") or "").strip()
            if hv in ("SUPPORTED", "DISTORTED", "UNSUPPORTED") and mode and cid:
                human_map[(mode, cid)] = hv  # type: ignore[assignment]

        def _extract_eval_arrays(
            bundle: PipelineRunBundle,
        ) -> tuple[np.ndarray, np.ndarray, list[str], list[str], int]:
            val_map = {v.claim_id: v for v in bundle.validations}
            y_bin: list[int] = []
            probs: list[float] = []
            true_verdicts: list[str] = []
            pred_verdicts: list[str] = []
            human_used = 0
            for claim in bundle.claims:
                # Calibration is scored ONLY on human-labeled claims; the validator's own
                # verdicts are never used as ground truth (that would be circular).
                hv = human_map.get((bundle.mode, claim.claim_id))
                if hv is None:
                    continue
                v = val_map.get(claim.claim_id)
                pred_v = v.verdict if v else "UNSUPPORTED"
                pred_verdicts.append(pred_v)
                true_v = hv
                human_used += 1
                true_verdicts.append(true_v)
                y_bin.append(1 if true_v == "SUPPORTED" else 0)

                if bundle.mode == "baseline":
                    probs.append(float(bundle.naive_probs.get(claim.claim_id, 0.90)))
                else:
                    probs.append(float(v.calibrated_prob if v else 0.0))

            return (
                np.array(y_bin, dtype=int),
                np.array(probs, dtype=float),
                true_verdicts,
                pred_verdicts,
                human_used,
            )

        g_y, g_probs, g_true_v, g_pred_v, g_hum = _extract_eval_arrays(cached_grounded)
        b_y, b_probs, b_true_v, b_pred_v, b_hum = _extract_eval_arrays(cached_baseline)

        g_surv = compute_survival_metrics(cached_grounded.claims, cached_grounded.validations)
        b_surv = compute_survival_metrics(cached_baseline.claims, cached_baseline.validations)

        g_brier = compute_brier_score(g_y, g_probs)
        b_brier = compute_brier_score(b_y, b_probs)
        g_ece = compute_ece(g_y, g_probs)
        b_ece = compute_ece(b_y, b_probs)

        if g_hum + b_hum >= 2:
            human_true_list: list[str] = []
            validator_pred_list: list[str] = []
            for bundle in (cached_grounded, cached_baseline):
                vmap = {v.claim_id: v for v in bundle.validations}
                for claim in bundle.claims:
                    hv = human_map.get((bundle.mode, claim.claim_id))
                    if hv is not None and claim.claim_id in vmap:
                        human_true_list.append(hv)
                        validator_pred_list.append(vmap[claim.claim_id].verdict)
            kappa = compute_cohen_kappa(human_true_list, validator_pred_list)
            kappa_caption = f"Human vs. Validator ({len(human_true_list)} graded items)"
        else:
            kappa = float("nan")
            kappa_caption = "not available: grade at least 2 cards in Blind Human Annotation"

        if cached_grounded.backend != "live" or cached_baseline.backend != "live":
            st.error(
                "These bundles came from the MOCK backend (or predate backend tagging). "
                "They are smoke-test output, not results. Rerun with --live before reporting."
            )
        if g_hum == 0 or b_hum == 0:
            st.warning(
                f"Brier, ECE and kappa need human labels for both arms "
                f"(grounded: {g_hum}, baseline: {b_hum}). Until then they are shown as 0 and mean nothing."
            )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Claim Survival Rate (Grounded)",
            f"{g_surv['survival_rate']*100:.1f}%",
            delta=f"{(g_surv['survival_rate'] - b_surv['survival_rate'])*100:+.1f}% vs Baseline",
        )
        k2.metric(
            "Brier Score (Lower is Better)",
            f"{g_brier:.4f}",
            delta=f"{g_brier - b_brier:+.4f} vs Baseline ({b_brier:.4f})",
            delta_color="inverse",
        )
        k3.metric(
            "Expected Calibration Error (ECE)",
            f"{g_ece:.4f}",
            delta=f"{g_ece - b_ece:+.4f} vs Baseline ({b_ece:.4f})",
            delta_color="inverse",
        )
        k4.metric("Cohen's Kappa (κ)", "n/a" if np.isnan(kappa) else f"{kappa:.4f}")
        st.caption(
            f"**Label source:** `{g_hum + b_hum}` human annotations; unlabeled claims are excluded from calibration. "
            f"**Kappa basis:** {kappa_caption}."
        )

        fig = build_side_by_side_reliability_figure(
            grounded_y=g_y,
            grounded_probs=g_probs,
            baseline_y=b_y,
            baseline_probs=b_probs,
        )
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)

        ablation_df = pd.DataFrame(
            [
                {
                    "Pipeline": "Naive Single-Prompt Baseline",
                    "Total Claims": b_surv["total_claims"],
                    "Det Pass %": f"{b_surv['deterministic_pass_rate']*100:.1f}%",
                    "Survival %": f"{b_surv['survival_rate']*100:.1f}%",
                    "SUPPORTED": b_surv["verdict_counts"]["SUPPORTED"],
                    "DISTORTED": b_surv["verdict_counts"]["DISTORTED"],
                    "UNSUPPORTED": b_surv["verdict_counts"]["UNSUPPORTED"],
                    "Mean Conf": round(float(np.mean(b_probs)) if len(b_probs) else 0.0, 4),
                    "Empirical Support": round(float(np.mean(b_y)) if len(b_y) else 0.0, 4),
                    "Brier Score": round(b_brier, 4),
                    "ECE": round(b_ece, 4),
                },
                {
                    "Pipeline": "Grounded & Calibrated Validator",
                    "Total Claims": g_surv["total_claims"],
                    "Det Pass %": f"{g_surv['deterministic_pass_rate']*100:.1f}%",
                    "Survival %": f"{g_surv['survival_rate']*100:.1f}%",
                    "SUPPORTED": g_surv["verdict_counts"]["SUPPORTED"],
                    "DISTORTED": g_surv["verdict_counts"]["DISTORTED"],
                    "UNSUPPORTED": g_surv["verdict_counts"]["UNSUPPORTED"],
                    "Mean Conf": round(float(np.mean(g_probs)) if len(g_probs) else 0.0, 4),
                    "Empirical Support": round(float(np.mean(g_y)) if len(g_y) else 0.0, 4),
                    "Brier Score": round(g_brier, 4),
                    "ECE": round(g_ece, 4),
                },
            ]
        )
        st.dataframe(ablation_df, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Post-Hoc Out-of-Fold Brier Calibration (Frozen DeBERTa NLI + Deterministic Features)")
        cal_result = run_brier_calibrator_from_human_csv(
            [cached_grounded, cached_baseline],
            config.HUMAN_EVAL_CSV_PATH,
        )
        if cal_result is None:
            st.info(
                "Grade at least 2 `SUPPORTED` and 2 `DISTORTED` or `UNSUPPORTED` claims in the "
                "**Blind Human Annotation** tab to run Stratified 5-Fold Out-of-Fold Brier calibration "
                "automatically here with zero API keys."
            )
        else:
            raw_est = cal_result["raw_llm_prob"]
            nli_est = cal_result["zero_shot_nli_prob"]
            cal_est = cal_result["brier_calibrated_prob"]

            c_est1, c_est2, c_est3 = st.columns(3)
            c_est1.metric(
                "Uncalibrated Raw LLM Brier",
                f"{raw_est['brier_score']:.4f}",
                delta=f"ECE {raw_est['ece']:.4f}",
                delta_color="off",
            )
            c_est2.metric(
                "Zero-Shot Frozen NLI Brier",
                f"{nli_est['brier_score']:.4f}",
                delta=f"{nli_est['brier_score'] - raw_est['brier_score']:+.4f} vs Raw LLM (ECE {nli_est['ece']:.4f})",
                delta_color="inverse",
            )
            c_est3.metric(
                "Out-of-Fold Brier Calibrator",
                f"{cal_est['brier_score']:.4f}",
                delta=f"{cal_est['brier_score'] - raw_est['brier_score']:+.4f} vs Raw LLM (ECE {cal_est['ece']:.4f})",
                delta_color="inverse",
            )

            cal_left, cal_right = st.columns([1.15, 1], gap="large")
            with cal_left:
                fig_three = build_three_way_calibration_figure(cal_result)
                st.pyplot(fig_three, clear_figure=True)
                plt.close(fig_three)
            with cal_right:
                est_df = pd.DataFrame(
                    [
                        {
                            "Estimator": est["label"],
                            "Accuracy (@0.5)": round(float(est["accuracy"]), 4),
                            "Brier Score": round(float(est["brier_score"]), 4),
                            "ECE (5-bin)": round(float(est["ece"]), 4),
                        }
                        for est in (raw_est, nli_est, cal_est)
                    ]
                )
                st.dataframe(est_df, use_container_width=True, hide_index=True)
                st.caption(
                    f"Evaluated strictly out-of-fold across `{cal_result['n_samples']}` human-graded claims "
                    f"(`{cal_result['n_splits']}`-fold stratified CV)."
                )
