"""Coverage of the gold key judgments: does each arm actually say what an analyst would expect?

Faithfulness alone rewards saying less. This scores each arm against the human-verified gold list
(data/gold_key_judgments.csv, rows with keep=Y):

  1. Shortlist: the TOP_K claims most similar to the gold judgment (TF-IDF cosine).
  2. Judge: the validator model (a different family from the generator) decides whether any
     shortlisted claim states the same judgment. Mock backend: a fuzzy-match stand-in.
  3. Report coverage per arm overall and per dimension, with 95% intervals, plus an exact
     McNemar test (both arms are scored on the same 30 judgments, so the test is paired).

Two views per arm:
  stated     every claim the arm puts in front of a reader (grounded: claims that survived the
             gates; baseline: all of its claims)
  supported  only claims the AI checker marked SUPPORTED
Judge decisions are cached in data/artifacts/gold_coverage_cache.json, so re-running eval is free.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer

import config
from llm_client import LLMBackend
from schemas import AtomicClaim, PipelineRunBundle
from stage4_synthesize import filter_surviving_claims
from stage5_stats import mcnemar_exact, proportion_block

GOLD_PATH = config.DATA_DIR / "gold_key_judgments.csv"
CACHE_PATH = config.ARTIFACTS_DIR / "gold_coverage_cache.json"
TOP_K = 5


class CoverageVerdict(BaseModel):
    covered: bool
    claim_id: str | None = None
    reason: str = ""


JUDGE_SYSTEM = (
    "You check whether a threat-intelligence assessment covers a key judgment.\n"
    "You get ONE key judgment and up to 5 candidate claims. The judgment is COVERED if at least one "
    "candidate states the same substantive point about the actor: the same behaviour, target, tool, "
    "infrastructure, intent or evidence gap. Wording, hedging words and actor alias names may differ. "
    "A candidate that is only on the same topic, much vaguer, or states a different specific fact does "
    "NOT cover it. If the judgment lists several items (e.g. sectors), the candidate must state most of them.\n"
    'Return JSON: {"covered": true|false, "claim_id": "<id of the covering claim or null>", '
    '"reason": "<one short sentence>"}'
)


def load_gold(path: Path = GOLD_PATH) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = [{k: (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]
    return [r for r in rows if r.get("keep", "").lower() in {"y", "yes", "true", "1"} and r.get("text")]


def arm_claims(bundle: PipelineRunBundle) -> dict[str, list[AtomicClaim]]:
    """'stated' and 'supported' claim sets for one arm (see module docstring)."""
    val = {v.claim_id: v for v in bundle.validations}
    supported = [
        c for c in bundle.claims
        if c.claim_id in val and val[c.claim_id].verdict == "SUPPORTED" and val[c.claim_id].deterministic_pass
    ]
    if bundle.mode == "grounded":
        stated = [c for c, _ in filter_surviving_claims(bundle.claims, bundle.validations)]
    else:
        stated = list(bundle.claims)
    return {"stated": stated, "supported": supported}


def shortlist(gold_text: str, claims: list[AtomicClaim], k: int = TOP_K) -> list[AtomicClaim]:
    if not claims:
        return []
    texts = [gold_text] + [c.claim_text for c in claims]
    try:
        mat = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)
    except ValueError:
        return claims[:k]
    sims = (mat[1:] @ mat[0].T).toarray().ravel()
    order = np.argsort(-sims)[:k]
    return [claims[i] for i in order]


def _cache_key(model: str, gold_text: str, cands: list[AtomicClaim]) -> str:
    blob = json.dumps([model, gold_text, sorted(c.claim_text for c in cands)])
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def judge(llm: LLMBackend, gold_text: str, cands: list[AtomicClaim], cache: dict[str, Any]) -> CoverageVerdict:
    if not cands:
        return CoverageVerdict(covered=False, reason="arm has no claims")
    model = "mock" if llm.is_mock else config.VALIDATOR_MODEL
    key = _cache_key(model, gold_text, cands)
    if key in cache:
        return CoverageVerdict(**cache[key])

    if llm.is_mock:
        best = max(cands, key=lambda c: fuzz.token_set_ratio(gold_text.lower(), c.claim_text.lower()))
        score = fuzz.token_set_ratio(gold_text.lower(), best.claim_text.lower())
        verdict = CoverageVerdict(covered=score >= 70, claim_id=best.claim_id if score >= 70 else None,
                                  reason=f"mock fuzzy match {score:.0f}")
    else:
        user = "Key judgment:\n" + gold_text + "\n\nCandidate claims:\n" + "\n".join(
            f"- [{c.claim_id}] {c.claim_text}" for c in cands
        )
        verdict = llm._complete_structured(config.VALIDATOR_MODEL, JUDGE_SYSTEM, user, CoverageVerdict, temperature=0.0)
        if verdict.claim_id not in {c.claim_id for c in cands}:
            verdict.claim_id = None
    cache[key] = verdict.model_dump()
    return verdict


def score_coverage(
    grounded: PipelineRunBundle,
    baseline: PipelineRunBundle,
    llm: LLMBackend,
    gold_path: Path = GOLD_PATH,
    out_csv: Path = config.ARTIFACTS_DIR / "gold_coverage.csv",
) -> dict[str, Any]:
    gold = load_gold(gold_path)
    if not gold:
        return {"error": f"no keep=Y rows in {gold_path}"}
    cache: dict[str, Any] = json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {}

    arms = {"grounded": arm_claims(grounded), "baseline": arm_claims(baseline)}
    covered: dict[tuple[str, str], list[bool]] = {}
    rows: list[dict[str, Any]] = []
    for g in gold:
        row: dict[str, Any] = {"judgment_id": g["judgment_id"], "dimension": g["dimension"], "text": g["text"]}
        for arm, sets in arms.items():
            for view, claims in sets.items():
                v = judge(llm, g["text"], shortlist(g["text"], claims), cache)
                covered.setdefault((arm, view), []).append(v.covered)
                row[f"{arm}_{view}"] = int(v.covered)
                row[f"{arm}_{view}_claim"] = v.claim_id or ""
                if view == "stated":
                    row[f"{arm}_reason"] = v.reason
        rows.append(row)
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(json.dumps(cache, indent=1), encoding="utf-8")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    dims = sorted({g["dimension"] for g in gold})
    report: dict[str, Any] = {"n_gold": len(gold), "judge_model": "mock" if llm.is_mock else config.VALIDATOR_MODEL,
                              "per_judgment_csv": str(out_csv)}
    for (arm, view), flags in covered.items():
        block = proportion_block(sum(flags), len(flags))
        block["by_dimension"] = {
            d: proportion_block(sum(f for f, g in zip(flags, gold) if g["dimension"] == d),
                                sum(1 for g in gold if g["dimension"] == d))
            for d in dims
        }
        report[f"{arm}_{view}"] = block
    for view in ("stated", "supported"):
        report[f"paired_test_{view}"] = mcnemar_exact(covered[("grounded", view)], covered[("baseline", view)])
    return report
