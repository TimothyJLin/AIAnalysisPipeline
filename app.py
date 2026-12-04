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
from llm_client import get_llm_backend, has_live_api_keys
from schemas import PipelineRunBundle, VerdictLiteral
from stage0_ingest import ingest_directory
from stage1_extract import extract_all_claims
from stage2_deterministic import MitreStixIndex, run_deterministic_checks
from stage3_validate import OpenWeightValidator, ZeroShotAPIValidator
from stage4_synthesize import filter_surviving_claims, synthesize_grounded_profile
from stage5_evaluate import (
    build_side_by_side_reliability_figure,
    compute_brier_score,
    compute_cohen_kappa,
    compute_ece,
    compute_survival_metrics,
)

# Sync Streamlit secrets -> os.environ with .env fallback on module load
SECRET_STATUS = config.sync_streamlit_secrets()

st.set_page_config(
    page_title="CTI Receipts | Grounded Threat Capability Profiler",
    page_icon="🛡️",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Pure Helpers (Cache-friendly & Unit-Testable)
# ---------------------------------------------------------------------------


def highlight_quote_in_raw_text(raw_text: str, verbatim_quote: str) -> tuple[str, bool]:
    """Safely HTML-escape raw_text and wrap the verbatim quote span in <mark>...</mark>."""
    if not raw_text:
        return "<em>Source raw_text unavailable.</em>", False

    quote_clean = re.sub(r"\s+", " ", (verbatim_quote or "")).strip()
    if len(quote_clean) >= 8:
        # 1. Whitespace-tolerant regex match on raw_text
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

        # 2. Fuzzy alignment fallback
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
    """Return a color-coded HTML pill badge for verdict and calibrated_prob."""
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
        f"{html.escape(status_txt)} &bull; {html.escape(verdict)} &bull; p={prob:.2f}"
        f"</span>"
    )


def prepare_blind_order(rows: list[dict[str, Any]], seed: int = 42) -> list[int]:
    """Return a deterministic shuffled index order so grounded & baseline items are blind."""
    indices = list(range(len(rows)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    return indices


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
            item.setdefault("situating_header", sit)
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


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🛡️ CTI Receipts")
    st.caption("Receipts Without Overconfidence")

    live_ready = has_live_api_keys(config.GENERATOR_MODEL, config.VALIDATOR_MODEL)
    mode_badge = "🟢 Live LiteLLM APIs" if live_ready else "🟡 Offline MockCTILLMClient"
    st.markdown(f"**Backend:** {mode_badge}")
    st.markdown(
        f"- **Generator:** `{config.GENERATOR_MODEL}`\n"
        f"- **Validator:** `{config.VALIDATOR_MODEL}`"
    )

    validator_choice = st.radio(
        "Stage 3 Validator",
        options=["api", "openweight"],
        format_func=lambda v: "ZeroShotAPIValidator (K=5)" if v == "api" else "OpenWeightValidator (RLCR)",
        index=0,
    )

    with st.expander("Session API Keys (Optional)", expanded=False):
        st.caption("Reads `st.secrets` first, then `.env`. Override temporarily for this session:")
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

    mitre_lookup = get_cached_mitre_lookup(str(config.MITRE_STIX_PATH))
    st.caption(f"MITRE ATT&CK STIX cache: **{len(mitre_lookup)}** active techniques")


# Load cached runs once per rerun via @st.cache_data
cached_grounded = _get_bundle_from_disk("grounded")
cached_baseline = _get_bundle_from_disk("baseline")

if "custom_bundles" not in st.session_state:
    st.session_state["custom_bundles"] = {}

# ---------------------------------------------------------------------------
# Main 3-Tab Interface
# ---------------------------------------------------------------------------

st.title("Grounded & Calibrated CTI Capability Profiler")
tab1, tab2, tab3 = st.tabs(
    [
        "1. Capability Profile & Receipt Inspector",
        "2. Blind Human Annotation Studio",
        "3. Calibration & Ablation Metrics",
    ]
)


# ===========================================================================
# TAB 1: Capability Profile & Receipt Inspector
# ===========================================================================

with tab1:
    source_options: list[str] = []
    if cached_grounded is not None:
        source_options.append(f"Cached Run: {cached_grounded.actor} (raw_test)")
    for run_label in st.session_state["custom_bundles"]:
        source_options.append(run_label)
    source_options.append("Upload New CISA HTML/PDF Advisories")

    col_sel, col_info = st.columns([1.4, 1.0])
    with col_sel:
        selected_source = st.selectbox("Advisory Source", options=source_options, index=0)

    active_bundle: PipelineRunBundle | None = None

    if selected_source == "Upload New CISA HTML/PDF Advisories":
        with st.form("upload_pipeline_form"):
            actor_input = st.text_input("Target Threat Actor", value=config.TARGET_TEST_ACTOR)
            uploaded_files = st.file_uploader(
                "Upload CISA/FBI Advisory HTML or PDF files",
                type=["html", "htm", "pdf"],
                accept_multiple_files=True,
            )
            submitted = st.form_submit_button("Run Grounded Profiler", type="primary")

        if submitted:
            if not uploaded_files:
                st.warning("Please upload at least one `.html`, `.htm`, or `.pdf` advisory.")
            else:
                llm = get_llm_backend(force_mock=False, require_live=False)
                with st.status("Executing Grounded CTI Pipeline...", expanded=True) as status:
                    with tempfile.TemporaryDirectory() as tmp_dir:
                        tmp_path = Path(tmp_dir)
                        for uf in uploaded_files:
                            (tmp_path / uf.name).write_bytes(uf.getvalue())

                        st.write("Stage 0: Parsing HTML/PDF sections & generating 2-sentence situating headers...")
                        chunks = ingest_directory(tmp_path, llm)
                        chunks_by_id = {ch.chunk_id: ch for ch in chunks}

                        st.write(f"Stage 1: Extracting atomic claims for **{actor_input}**...")
                        claims = extract_all_claims(chunks=chunks, actor=actor_input, llm=llm)

                        st.write("Stage 2: Running deterministic RapidFuzz (>=92%) & MITRE STIX checks...")
                        mitre_index = MitreStixIndex()
                        det_details = run_deterministic_checks(claims, chunks_by_id, mitre_index)

                        st.write(f"Stage 3: Running isolated `{validator_choice}` validator...")
                        validator = (
                            OpenWeightValidator(llm_fallback=llm)
                            if validator_choice == "openweight"
                            else ZeroShotAPIValidator(llm=llm)
                        )
                        validations = validator.validate_claims(claims, chunks_by_id, det_details)

                        st.write("Stage 4: Filtering surviving claims & synthesizing grounded profile...")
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
                        chunks=chunks,
                        claims=claims,
                        deterministic_details=det_details,
                        validations=validations,
                        reference_labels={v.claim_id: v.verdict for v in validations},
                        profile_markdown=profile_md,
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
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Extracted Claims", metrics["total_claims"])
        m2.metric("Deterministic Pass", f"{metrics['deterministic_pass_count']}/{metrics['total_claims']}")
        m3.metric(
            "Surviving (SUPPORTED)",
            f"{metrics['surviving_count']}",
            delta=f"{metrics['survival_rate']*100:.1f}% survival",
        )
        rejected_count = metrics["verdict_counts"].get("DISTORTED", 0) + metrics["verdict_counts"].get(
            "UNSUPPORTED", 0
        )
        m4.metric(
            "Filtered Out",
            rejected_count,
            delta=f"{metrics['verdict_counts'].get('DISTORTED', 0)} distorted / {metrics['verdict_counts'].get('UNSUPPORTED', 0)} unsupported",
            delta_color="off",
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
            st.markdown(active_bundle.profile_markdown)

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
                        "Det Pass": bool(val.deterministic_pass),
                        "Hedging": claim.source_hedging,
                        "MITRE ID": mitre_label,
                        "Claim": claim.claim_text,
                        "Verbatim Quote": claim.verbatim_quote,
                    }
                )
                filtered_cards.append((claim, val, det, chunk))

            if rows_for_table:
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

                st.markdown("#### Detailed Receipt Cards")
                for claim, val, det, chunk in filtered_cards:
                    badge = prob_badge_html(val.verdict, val.calibrated_prob, val.deterministic_pass)
                    expander_title = f"[{val.verdict} | p={val.calibrated_prob:.2f}] {claim.claim_text[:95]}"
                    with st.expander(expander_title, expanded=(val.verdict != "SUPPORTED")):
                        st.markdown(badge, unsafe_allow_html=True)
                        st.markdown(
                            f"**Hedging:** `{claim.source_hedging}` &nbsp;|&nbsp; "
                            f"**Category:** `{claim.category}` &nbsp;|&nbsp; "
                            f"**MITRE:** `{claim.mitre_id or 'None'}` &nbsp;|&nbsp; "
                            f"**Quote Fuzzy Score:** `{det.quote_partial_ratio if det else 0.0:.1f}%`"
                        )
                        st.markdown(f"**Validator Rationale:** {val.rationale}")
                        st.markdown("**Verbatim Source Quote:**")
                        st.code(claim.verbatim_quote, language=None)
                        if chunk is not None:
                            highlighted_html, _ = highlight_quote_in_raw_text(
                                chunk.raw_text, claim.verbatim_quote
                            )
                            st.markdown(
                                f"<div style='background:#f8fafc; border-left:3px solid #0f4c81; "
                                f"padding:10px 12px; border-radius:4px; font-size:0.9rem;'>"
                                f"<strong>Source Excerpt ({html.escape(chunk.doc_id)}):</strong><br/>"
                                f"{highlighted_html}</div>",
                                unsafe_allow_html=True,
                            )
            else:
                st.info("No claims match the active filters.")


# ===========================================================================
# TAB 2: Blind Human Annotation Studio
# ===========================================================================

with tab2:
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
            st.success("All blind evaluation items have been graded! Head to Tab 3 or export your CSV below.")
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

            # Blind card body — NO run_mode, NO raw claim_id, NO validator_verdict, NO predicted_prob
            with st.container(border=True):
                st.markdown(
                    f"**Claim Text:** {item.get('claim_text', '')}"
                )
                st.markdown(
                    f"**Claimed Source Hedging:** `{item.get('source_hedging', 'unspecified')}` "
                    f"&nbsp;|&nbsp; **Category:** `{item.get('category', '')}` "
                    f"&nbsp;|&nbsp; **MITRE ID:** `{item.get('mitre_id') or 'None'}`"
                )
                if item.get("situating_header"):
                    st.markdown(f"**Situating Header:** {item['situating_header']}")

                highlighted_src, quote_found = highlight_quote_in_raw_text(
                    item.get("raw_text", ""),
                    item.get("verbatim_quote", ""),
                )
                if not quote_found:
                    st.warning("Verbatim quote did not match strongly inside source `raw_text` (likely fabricated or paraphrased).")
                st.markdown(
                    f"<div style='background:#f8fafc; border:1px solid #e2e8f0; border-radius:6px; "
                    f"padding:12px 14px; line-height:1.55;'>"
                    f"<strong>Source Advisory Text (Highlighted Receipt):</strong><br/>{highlighted_src}"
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

        # Export CSV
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
# TAB 3: Calibration & Ablation Metrics
# ===========================================================================

with tab3:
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
                v = val_map.get(claim.claim_id)
                pred_v = v.verdict if v else "UNSUPPORTED"
                pred_verdicts.append(pred_v)

                hv = human_map.get((bundle.mode, claim.claim_id))
                if hv is not None:
                    true_v = hv
                    human_used += 1
                else:
                    true_v = bundle.reference_labels.get(claim.claim_id, pred_v)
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

        # Compute Cohen's Kappa over human-graded items when >= 2 exist, else over audit reference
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
            kappa = compute_cohen_kappa(g_true_v + b_true_v, g_pred_v + b_pred_v)
            kappa_caption = "Validator vs. Audit Reference (grade >=2 cards in Tab 2 for Human Kappa)"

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
        k4.metric("Cohen's Kappa (κ)", f"{kappa:.4f}")
        st.caption(
            f"**Label source:** `{g_hum + b_hum}` human annotations active; remaining items use audit reference. "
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
