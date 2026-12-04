"""Configuration, model-family separation guards, paths, thresholds, and ICD 203 enums."""

from __future__ import annotations

import os
import sys
from enum import Enum
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
RAW_TRAIN_DIR = DATA_DIR / "raw_train"
RAW_TEST_DIR = DATA_DIR / "raw_test"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
MITRE_STIX_PATH = DATA_DIR / "mitre_enterprise.json"
HUMAN_EVAL_CSV_PATH = DATA_DIR / "human_eval_template.csv"

MITRE_STIX_URL = (
    "https://raw.githubusercontent.com/mitre/cti/master/enterprise-attack/enterprise-attack.json"
)

# Model defaults intentionally span DIFFERENT model families
GENERATOR_MODEL = os.getenv("CTI_GENERATOR_MODEL", "openai/gpt-4o-mini")
VALIDATOR_MODEL = os.getenv("CTI_VALIDATOR_MODEL", "anthropic/claude-3-5-sonnet-latest")
OPENWEIGHT_MODEL = os.getenv("CTI_OPENWEIGHT_MODEL", "Qwen/Qwen2.5-7B-Instruct")
OPENWEIGHT_ENDPOINT = os.getenv("CTI_OPENWEIGHT_ENDPOINT", "").strip()

TARGET_TEST_ACTOR = "Volt Typhoon"

# Deterministic & Calibration Thresholds
QUOTE_FUZZY_THRESHOLD = 92.0
MIN_QUOTE_CHARS = 15
VALIDATOR_K_SAMPLES = 5
SURVIVAL_PROB_THRESHOLD = 0.70
MAX_CHUNK_CHARS = 2200
ECE_NUM_BINS = 10


class ICD203Hedging(str, Enum):
    """Analytic confidence & likelihood terms aligned with ICD 203."""

    CONFIRMED_OBSERVED = "confirmed_observed"
    ALMOST_CERTAIN = "almost_certain"
    LIKELY = "likely"
    ROUGHLY_EVEN = "roughly_even"
    UNLIKELY = "unlikely"
    UNSPECIFIED = "unspecified"


HEDGING_RANK: dict[str, int] = {
    ICD203Hedging.CONFIRMED_OBSERVED.value: 5,
    ICD203Hedging.ALMOST_CERTAIN.value: 4,
    ICD203Hedging.LIKELY.value: 3,
    ICD203Hedging.ROUGHLY_EVEN.value: 2,
    ICD203Hedging.UNLIKELY.value: 1,
    ICD203Hedging.UNSPECIFIED.value: 0,
}

ICD203_GUIDANCE: dict[str, list[str]] = {
    ICD203Hedging.CONFIRMED_OBSERVED.value: [
        "confirmed",
        "observed",
        "documented",
        "verified",
        "has used",
        "used",
        "conducted",
    ],
    ICD203Hedging.ALMOST_CERTAIN.value: [
        "almost certainly",
        "almost certain",
        "with high confidence",
        "assess with high confidence",
        "highly likely",
    ],
    ICD203Hedging.LIKELY.value: [
        "likely",
        "probably",
        "suspected",
        "moderate confidence",
        "believe",
        "assess",
    ],
    ICD203Hedging.ROUGHLY_EVEN.value: [
        "roughly even",
        "possible",
        "possibly",
        "may",
        "might",
        "could",
        "suggests",
    ],
    ICD203Hedging.UNLIKELY.value: [
        "unlikely",
        "improbable",
        "low confidence",
        "little evidence",
    ],
    ICD203Hedging.UNSPECIFIED.value: [],
}

ACTOR_ALIASES: dict[str, list[str]] = {
    "Volt Typhoon": [
        "volt typhoon",
        "vanguard panda",
        "bronze silhouette",
        "insidious taurus",
        "dev-0391",
        "voltz",
        "prc state-sponsored",
    ],
    "APT29": [
        "apt29",
        "cozy bear",
        "midnight blizzard",
        "nobelium",
        "the dukes",
        "svr",
    ],
    "Andariel": [
        "andariel",
        "onyx sleet",
        "silent chollima",
        "plutonium",
        "dprk",
    ],
}


def configure_utf8_console() -> None:
    """Ensure Windows stdout/stderr handles Unicode safely without cp1252 crashes."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def get_model_family(model_name: str) -> str:
    """Normalize a LiteLLM or HuggingFace model identifier to its model family."""
    lower = model_name.strip().lower()
    if "/" in lower:
        prefix, rest = lower.split("/", 1)
    else:
        prefix, rest = "", lower

    if prefix in {"openai", "azure"} or any(
        tok in rest for tok in ("gpt-", "gpt4", "o1", "o3", "o4")
    ):
        return "openai"
    if prefix in {"anthropic"} or "claude" in rest:
        return "anthropic"
    if prefix in {"gemini", "google", "vertex_ai"} or "gemini" in rest:
        return "google"
    if "qwen" in lower:
        return "qwen"
    if "llama" in lower or prefix == "meta-llama":
        return "meta"
    if "mistral" in lower or "mixtral" in lower:
        return "mistral"
    if "deepseek" in lower:
        return "deepseek"
    return prefix or rest.split("-")[0]


def enforce_model_separation(
    generator_model: str = GENERATOR_MODEL,
    validator_model: str = VALIDATOR_MODEL,
) -> None:
    """Enforce strict model-family separation between Generator and Validator."""
    if os.getenv("CTI_ALLOW_SAME_FAMILY", "0") == "1":
        return
    gen_family = get_model_family(generator_model)
    val_family = get_model_family(validator_model)
    if gen_family == val_family:
        raise ValueError(
            f"Strict model separation violated: generator '{generator_model}' and "
            f"validator '{validator_model}' both belong to model family '{gen_family}'. "
            "Configure different model families in .env or set CTI_ALLOW_SAME_FAMILY=1 for ablation."
        )


def ensure_directories() -> None:
    """Create standard data and artifact directories if missing."""
    for directory in (DATA_DIR, RAW_TRAIN_DIR, RAW_TEST_DIR, ARTIFACTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def sync_streamlit_secrets() -> dict[str, bool]:
    """Read API keys and model overrides from st.secrets with .env / os.environ fallback."""
    global GENERATOR_MODEL, VALIDATOR_MODEL, OPENWEIGHT_MODEL, OPENWEIGHT_ENDPOINT

    secret_keys = (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "CTI_GENERATOR_MODEL",
        "CTI_VALIDATOR_MODEL",
        "CTI_OPENWEIGHT_MODEL",
        "CTI_OPENWEIGHT_ENDPOINT",
    )

    secrets_dict: dict[str, str] = {}
    try:
        import streamlit as st

        raw_secrets = st.secrets
        for key in secret_keys:
            try:
                val = raw_secrets.get(key)
                if val:
                    secrets_dict[key] = str(val).strip()
            except Exception:
                continue
    except Exception:
        secrets_dict = {}

    status: dict[str, bool] = {}
    for key in secret_keys:
        if not os.getenv(key) and key in secrets_dict:
            os.environ[key] = secrets_dict[key]
        status[key] = bool(os.getenv(key))

    GENERATOR_MODEL = os.getenv("CTI_GENERATOR_MODEL", GENERATOR_MODEL)
    VALIDATOR_MODEL = os.getenv("CTI_VALIDATOR_MODEL", VALIDATOR_MODEL)
    OPENWEIGHT_MODEL = os.getenv("CTI_OPENWEIGHT_MODEL", OPENWEIGHT_MODEL)
    OPENWEIGHT_ENDPOINT = os.getenv("CTI_OPENWEIGHT_ENDPOINT", OPENWEIGHT_ENDPOINT).strip()
    return status
