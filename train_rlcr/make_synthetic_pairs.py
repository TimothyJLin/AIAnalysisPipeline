"""Generate Supported, Hedging-Distorted, and Hallucinated RLCR training pairs from raw_train/."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import config
from llm_client import LLMBackend, get_llm_backend
from schemas import AtomicClaim, ContextualChunk, VerdictLiteral
from stage0_ingest import ingest_directory
from stage1_extract import extract_claims_from_chunk
from stage2_deterministic import MitreStixIndex, check_claim_deterministic
from stage3_validate import build_isolated_validator_prompt

_FORBIDDEN_TEST_ALIASES = [
    a.lower() for a in config.ACTOR_ALIASES.get(config.TARGET_TEST_ACTOR, [])
] + [config.TARGET_TEST_ACTOR.lower()]


def _infer_train_actor(chunk: ContextualChunk) -> str:
    text = f"{chunk.doc_id} {chunk.situating_header} {chunk.raw_text}".lower()
    for actor, aliases in config.ACTOR_ALIASES.items():
        if actor == config.TARGET_TEST_ACTOR:
            continue
        if any(alias.lower() in text for alias in aliases):
            return actor
    return "APT29"


def assert_no_test_actor_leakage(chunks: list[ContextualChunk]) -> None:
    """Ensure held-out test actor (Volt Typhoon) does not appear in training chunks."""
    for ch in chunks:
        haystack = f"{ch.doc_id} {ch.section_title} {ch.situating_header} {ch.raw_text}".lower()
        for alias in _FORBIDDEN_TEST_ALIASES:
            if alias in haystack:
                raise ValueError(
                    f"Data leakage detected: held-out test actor alias '{alias}' found in "
                    f"training chunk '{ch.chunk_id}'."
                )


def _upgrade_hedging_claim(claim: AtomicClaim) -> AtomicClaim:
    """Create a DISTORTED variant by upgrading epistemic hedging or shifting attribution."""
    low = claim.claim_text.lower()
    if "private sector" in low or "industry reporting" in low or "may " in low:
        distorted_text = (
            f"CISA and FBI directly confirmed that {claim.actor} executes this activity "
            f"with high certainty."
        )
        # Keep a recognizable core phrase when possible
        cleaned = re.sub(
            r"private sector industry reporting suggests|may ",
            "authoring agencies confirmed ",
            claim.claim_text,
            flags=re.IGNORECASE,
        )
        distorted_text = cleaned if cleaned != claim.claim_text else distorted_text
    elif claim.source_hedging in ("likely", "roughly_even", "unlikely"):
        distorted_text = re.sub(
            r"\b(likely|probably|suspected|may|might|could|assess with moderate confidence)\b",
            "confirmed",
            claim.claim_text,
            flags=re.IGNORECASE,
        )
        if distorted_text == claim.claim_text:
            distorted_text = f"CISA confirmed that {claim.claim_text[0].lower()}{claim.claim_text[1:]}"
    else:
        distorted_text = (
            f"CISA independently verified across all victim networks that {claim.claim_text[0].lower()}"
            f"{claim.claim_text[1:]}"
        )

    return claim.model_copy(
        update={
            "claim_id": f"{claim.claim_id}_distorted",
            "claim_text": distorted_text,
            "source_hedging": "confirmed_observed",
        }
    )


def _hallucinate_unsupported_claim(claim: AtomicClaim, chunk: ContextualChunk) -> AtomicClaim:
    """Create an UNSUPPORTED variant with a fabricated technique or MITRE sub-technique."""
    hallucinated_id = "T1003.099"
    if claim.mitre_id and "." in claim.mitre_id:
        prefix = claim.mitre_id.split(".")[0]
        hallucinated_id = f"{prefix}.099"

    return claim.model_copy(
        update={
            "claim_id": f"{claim.claim_id}_unsupported",
            "category": "operational_tradecraft_ttps",
            "claim_text": (
                f"{claim.actor} deployed an undocumented BIOS firmware rootkit ({hallucinated_id}) "
                f"unrelated to {chunk.section_title}."
            ),
            "source_hedging": "confirmed_observed",
            "mitre_id": hallucinated_id,
        }
    )


def _make_record(
    chunk: ContextualChunk,
    claim: AtomicClaim,
    label: VerdictLiteral,
    corruption_type: str,
) -> dict[str, Any]:
    return {
        "prompt": build_isolated_validator_prompt(chunk=chunk, claim=claim),
        "true_label": label,
        "corruption_type": corruption_type,
        "actor": claim.actor,
        "doc_id": chunk.doc_id,
        "chunk_id": chunk.chunk_id,
        "claim_id": claim.claim_id,
    }


def generate_synthetic_pairs(
    train_dir: Path = config.RAW_TRAIN_DIR,
    output_path: Path = config.ARTIFACTS_DIR / "rlcr_synthetic_pairs.jsonl",
    llm: LLMBackend | None = None,
) -> list[dict[str, Any]]:
    """Build balanced SUPPORTED / DISTORTED / UNSUPPORTED pairs strictly from raw_train/."""
    backend = llm or get_llm_backend()
    chunks = ingest_directory(train_dir, backend)
    assert_no_test_actor_leakage(chunks)

    mitre_index = MitreStixIndex()
    records: list[dict[str, Any]] = []

    for chunk in chunks:
        actor = _infer_train_actor(chunk)
        extracted = extract_claims_from_chunk(chunk=chunk, actor=actor, llm=backend)
        for claim in extracted:
            det = check_claim_deterministic(claim, chunk, mitre_index)
            # Only anchor triplets on genuinely clean source claims
            if not det.deterministic_pass:
                continue
            if claim.source_hedging == "confirmed_observed" and any(
                w in claim.verbatim_quote.lower() for w in ("likely", "private sector", "may ")
            ):
                continue

            records.append(_make_record(chunk, claim, "SUPPORTED", "faithful_receipt"))
            records.append(
                _make_record(chunk, _upgrade_hedging_claim(claim), "DISTORTED", "hedging_or_attribution")
            )
            records.append(
                _make_record(
                    chunk,
                    _hallucinate_unsupported_claim(claim, chunk),
                    "UNSUPPORTED",
                    "hallucinated_technique",
                )
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return records


def main() -> None:
    config.configure_utf8_console()
    parser = argparse.ArgumentParser(
        description="Generate RLCR training pairs strictly from data/raw_train/."
    )
    parser.add_argument("--train-dir", type=Path, default=config.RAW_TRAIN_DIR)
    parser.add_argument(
        "--output",
        type=Path,
        default=config.ARTIFACTS_DIR / "rlcr_synthetic_pairs.jsonl",
    )
    parser.add_argument("--mock", action="store_true", help="Force MockCTILLMClient.")
    args = parser.parse_args()

    llm = get_llm_backend(force_mock=args.mock)
    records = generate_synthetic_pairs(
        train_dir=args.train_dir,
        output_path=args.output,
        llm=llm,
    )
    counts: dict[str, int] = {}
    for rec in records:
        counts[rec["true_label"]] = counts.get(rec["true_label"], 0) + 1
    print(f"Generated {len(records)} RLCR training pairs at {args.output}: {counts}")


if __name__ == "__main__":
    main()
