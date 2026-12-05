# Grounded & Calibrated Threat-Intelligence Capability Profiler ("Receipts Without Overconfidence")

> **Target for the Apart sprint: Salt Typhoon.** Results only count when they come from a
> `--live` run on the real frozen corpus in `data/corpus/salt_typhoon/`, graded against human
> labels. Anything produced by the mock client or the files in `data/fixtures_synthetic/` is a
> smoke test, and the pipeline now refuses to evaluate it unless you pass `--allow-mock`.

## Salt Typhoon run, start to finish

```powershell
# 1. Freeze the corpus (S01-S10 from manifest.csv). Downloads what it can, lists what to save by hand.
.venv\Scripts\python.exe -m tools.fetch_corpus
#    Save blocked pages from a browser as data\corpus\salt_typhoon\<doc_id>.html|.pdf|.txt, then:
.venv\Scripts\python.exe -m tools.fetch_corpus --register-only

# 2. Live runs (needs API keys in .env; downloads the full MITRE ATT&CK bundle on first run)
.venv\Scripts\python.exe run_pipeline.py --mode grounded --live
.venv\Scripts\python.exe run_pipeline.py --mode baseline --live

# 3. Label claims blind (Streamlit Tab 2, or the human_verdict column of data\human_eval_template.csv)

# 4. Evaluate (calibration and validator agreement use human-labeled claims only)
.venv\Scripts\python.exe run_pipeline.py --mode eval --live
```

### What changed for the Salt Typhoon run

| Area | Before | Now |
| --- | --- | --- |
| Target actor | Volt Typhoon, hard-coded | `CTI_TARGET_ACTOR`, default Salt Typhoon, with aliases and a list of contested aliases |
| Sources | Two short hand-written stand-ins in `data/raw_test/` | Real sources in `data/corpus/salt_typhoon/`, listed in `manifest.csv` with URL, sha256 and retrieval time; stand-ins moved to `data/fixtures_synthetic/` |
| Actor check | Actor or alias in the chunk *or in the LLM-written header* | In the chunk text, or at document level when the manifest marks the source `explicit`/`contextual` (AA25-239A only says "APT actors"); `contested` sources (Earth Estries, GhostEmperor, FamousSparrow) are flagged |
| Quote check | Fuzzy match >= 92 | Exact match, or fuzzy match with every number intact ('1,000' -> '10,000' scored 98 and used to pass); exact vs fuzzy recorded |
| ATT&CK IDs | 30-technique offline seed was committed and used | Live runs download the full bundle (~700 techniques) and refuse the seed |
| Ground truth | Validator's own verdicts filled in for missing human labels (circular: Brier 0.0009) | Human labels only; Brier/ECE/kappa are `n/a` until claims are labeled |
| Mock output | Mock results committed as artifacts | Bundles are stamped `mock`/`live`; eval refuses mock bundles; artifacts are git-ignored |
| Formats | HTML, PDF | HTML, PDF, TXT, Markdown |

Still to do: one shared claim decomposer for both arms' final text, and a final re-check of the
written profile (stage 5 of the project plan). `train_rlcr/` is out of scope for the sprint.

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
# 1. Run Grounded Pipeline (Stages 0 -> 4) on the corpus in CTI_CORPUS_DIR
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
