# Grounded & Calibrated Threat-Intelligence Capability Profiler ("Receipts Without Overconfidence")

A modular Python 3.11+ research pipeline that ingests public CISA/FBI advisories, extracts atomic capability claims with verbatim source receipts and ICD 203 epistemic hedging, validates each claim deterministically and via an isolated cross-family validator, synthesizes a grounded profile strictly from surviving claims, and evaluates **Claim Survival Rate**, **Brier Score**, and **Expected Calibration Error (ECE)** against a naive single-prompt baseline.

## Setup

```powershell
uv venv --python 3.13 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
copy .env.example .env
```

> If no LLM API keys are configured in `.env`, the pipeline automatically falls back to `MockCTILLMClient` (with a console warning) so `--mode grounded`, `--mode baseline`, and `--mode eval` run end-to-end immediately. Pass `--live` to require real API keys.

## CLI Usage

```powershell
# 1. Run Grounded Pipeline (Stages 0 -> 4) on data/raw_test/ (Volt Typhoon)
.venv\Scripts\python.exe run_pipeline.py --mode grounded

# 2. Run Naive Single-Prompt Baseline + Audit Decomposition
.venv\Scripts\python.exe run_pipeline.py --mode baseline

# 3. Evaluate Survival %, Brier Score, ECE, Platt Scaling, and Reliability Diagram
.venv\Scripts\python.exe run_pipeline.py --mode eval
```

## Streamlit Web UI

Launch the interactive 3-tab web interface locally (or deploy `app.py` to Streamlit Community Cloud / Hugging Face Spaces / Render):

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

- **Tab 1 — Capability Profile & Receipt Inspector:** Select a cached actor run or upload CISA HTML/PDF advisories, stream stages 0–4 via `st.status()`, and inspect passed, distorted, and rejected claims alongside color-coded `calibrated_prob` badges and verbatim source quotes.
- **Tab 2 — Blind Human Annotation Studio:** Grade claims blind (`run_mode`, `claim_id`, and validator scores hidden) with highlighted quotes in `raw_text`, 1-click verdict buttons, reviewer tracking, and CSV export.
- **Tab 3 — Calibration & Ablation Metrics:** View Claim Survival Rate, Brier Score, ECE, Cohen's Kappa, and side-by-side Reliability Diagrams comparing Naive Baseline vs. Grounded Validator.

For cloud deployment, add API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`) to Streamlit `Secrets` (`st.secrets` is checked automatically with `.env` fallback).

## Human Ground-Truth Grading

Running `--mode grounded` or `--mode baseline` exports `data/human_eval_template.csv`. Fill in the `human_verdict` column (`SUPPORTED`, `DISTORTED`, or `UNSUPPORTED`) and re-run `--mode eval` to score against human ground truth.

## RLCR Validator Fine-Tuning (`train_rlcr/`)

Generate synthetic training pairs strictly from `data/raw_train/` (APT29 & Andariel—zero Volt Typhoon overlap) and verify the GRPO Correctness + Brier reward on CPU:

```powershell
.venv\Scripts\python.exe -m train_rlcr.make_synthetic_pairs
.venv\Scripts\python.exe train_rlcr\train_grpo_brier.py --dry-run-reward-check
```

On a Linux/CUDA GPU environment with `train_rlcr/requirements-rlcr.txt` installed:

```bash
python train_rlcr/train_grpo_brier.py --dataset data/artifacts/rlcr_synthetic_pairs.jsonl --output-dir outputs/rlcr_qwen25_7b
```
