"""Quick A/B test of Stage 2.5 merge modes (off / dedupe / llm) on a small slice of the corpus.

Stages 0-2 run once on a few overlapping sources and are cached, then the SAME surviving
claims go through each merge mode. The AI checker grades a small sample per mode.
Identical claims (e.g. unmerged claims shared by "off" and "dedupe") are graded once.

Usage (from the repo root):
    .venv\\Scripts\\python.exe tools\\merge_ab.py --live
    .venv\\Scripts\\python.exe tools\\merge_ab.py --live --reuse --sample 20   # skip stages 0-2

Rough cost with defaults (3 docs, 12 claims per mode, 3 checker votes): about $2-3, 10-15 min.
Results: data/artifacts/merge_ab_results.csv (one row per graded claim, for spot-checking).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from corpus import corpus_files, doc_attribution, doc_meta  # noqa: E402
from llm_client import get_llm_backend, set_document_context  # noqa: E402
from schemas import AtomicClaim, ContextualChunk, DeterministicCheckDetail  # noqa: E402
from stage0_ingest import ingest_file  # noqa: E402
from stage1_extract import extract_all_claims_with_stats  # noqa: E402
from stage2_5_consolidate import consolidate_claims  # noqa: E402
from stage2_deterministic import (  # noqa: E402
    MitreStixIndex,
    audit_and_prune_claim_receipts,
    normalize_mitre_ids,
    run_deterministic_checks,
)
from stage3_validate import ZeroShotAPIValidator  # noqa: E402

CACHE_PATH = config.ARTIFACTS_DIR / "merge_ab_cache.json"
RESULTS_PATH = config.ARTIFACTS_DIR / "merge_ab_results.csv"
MODES = ("off", "dedupe", "llm")
# Two pairs of sources that describe the same activity, so there is something to merge:
# Recorded Future + Talos (Cisco device exploitation), Trend 2023 (Earth Estries).
DEFAULT_DOCS = "s05,s06,s08"


def _claim_key(c: AtomicClaim) -> str:
    rs = sorted((r.chunk_id, " ".join(r.verbatim_quote.split())) for r in c.all_receipts())
    return json.dumps([" ".join(c.claim_text.split()), c.source_hedging, rs])


def _run_stages_0_to_2(args, llm):
    prefixes = [p.strip().lower() for p in args.docs.split(",") if p.strip()]
    files = [f for f in corpus_files(args.input_dir) if any(f.stem.lower().startswith(p) for p in prefixes)]
    if not files:
        raise SystemExit(f"No corpus files match --docs {args.docs}")
    chunks: list[ContextualChunk] = []
    for f in files:
        print(f"[Stage 0] {f.name} ...", flush=True)
        chunks.extend(ingest_file(f, llm))
    if args.max_chunks and len(chunks) > args.max_chunks:
        chunks = chunks[: args.max_chunks]
    print(f"  -> {len(chunks)} chunks from {len(files)} docs")

    raw, stats = extract_all_claims_with_stats(chunks=chunks, actor=args.actor, llm=llm)
    print(f"[Stage 1] {len(raw)} raw claims ({stats['skipped_chunks']} chunks skipped)")

    chunks_by_id = {c.chunk_id: c for c in chunks}
    index = MitreStixIndex(allow_seed=llm.is_mock)
    attribution = doc_attribution(args.input_dir)
    raw, _, _ = normalize_mitre_ids(raw, index)
    pruned, det = [], {}
    for c in raw:
        pc, d = audit_and_prune_claim_receipts(c, chunks_by_id, index, attribution)
        pruned.append(pc)
        det[pc.claim_id] = d
    print(f"[Stage 2] {sum(d.deterministic_pass for d in det.values())}/{len(pruned)} pass the code check")

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(
        json.dumps(
            {
                "docs": args.docs,
                "backend": "mock" if llm.is_mock else "live",
                "chunks": [c.model_dump() for c in chunks],
                "claims": [c.model_dump() for c in pruned],
                "det": {k: v.model_dump() for k, v in det.items()},
            }
        ),
        encoding="utf-8",
    )
    return chunks, pruned, det


def _load_cache():
    data = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    print(f"[cache] reusing stages 0-2 for docs={data['docs']} (backend={data['backend']})")
    chunks = [ContextualChunk(**c) for c in data["chunks"]]
    claims = [AtomicClaim(**c) for c in data["claims"]]
    det = {k: DeterministicCheckDetail(**v) for k, v in data["det"].items()}
    return chunks, claims, det


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", default=DEFAULT_DOCS, help="Comma-separated file-name prefixes (default s05,s06,s08).")
    ap.add_argument("--max-chunks", type=int, default=0, help="Cap total chunks (0 = no cap).")
    ap.add_argument("--sample", type=int, default=12, help="Claims graded per merge mode.")
    ap.add_argument("--k", type=int, default=3, help="Checker votes per claim (pipeline default is 5).")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--reuse", action="store_true", help="Reuse cached stages 0-2 from the last run.")
    ap.add_argument("--actor", default=config.TARGET_TEST_ACTOR)
    ap.add_argument("--input-dir", type=Path, default=config.RAW_TEST_DIR)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    llm = get_llm_backend(force_mock=args.mock, require_live=args.live)
    set_document_context(doc_meta(args.input_dir))
    if args.reuse and CACHE_PATH.exists():
        chunks, claims, det = _load_cache()
    else:
        chunks, claims, det = _run_stages_0_to_2(args, llm)
    chunks_by_id = {c.chunk_id: c for c in chunks}
    survivor_keys = {_claim_key(c) for c in claims if det.get(c.claim_id) and det[c.claim_id].deterministic_pass}

    index = MitreStixIndex(allow_seed=llm.is_mock)
    attribution = doc_attribution(args.input_dir)
    validator = ZeroShotAPIValidator(llm=llm, k_samples=args.k)
    graded: dict[str, tuple[str, float]] = {}  # claim key -> (verdict, prob)
    rows, summary = [], []

    for mode in MODES:
        print(f"\n[Stage 2.5] mode={mode}", flush=True)
        out = consolidate_claims(claims, det, args.actor, llm, mode=mode)
        # Sort by content so every mode samples the same unmerged claims.
        merged = sorted((c for c in out if _claim_key(c) not in survivor_keys), key=_claim_key)
        single = sorted((c for c in out if _claim_key(c) in survivor_keys), key=_claim_key)
        # Over-sample merged claims: they are what this test is about.
        rng = random.Random(args.seed)
        n_merged = min(len(merged), max(args.sample // 2, args.sample - len(single)))
        sample = rng.sample(merged, n_merged) + rng.sample(single, min(len(single), args.sample - n_merged))

        todo = [c for c in sample if _claim_key(c) not in graded]
        print(f"  {len(out)} claims ({len(merged)} merged); grading {len(sample)} ({len(todo)} new) with k={args.k}")
        if todo:
            det_todo = run_deterministic_checks(todo, chunks_by_id, index, attribution)
            for c, v in zip(todo, validator.validate_claims(todo, chunks_by_id, det_todo)):
                graded[_claim_key(c)] = (v.verdict, v.calibrated_prob)

        sup = {"all": [], "merged": []}
        for c in sample:
            verdict, prob = graded[_claim_key(c)]
            is_merged = c in merged
            sup["all"].append(verdict == "SUPPORTED")
            if is_merged:
                sup["merged"].append(verdict == "SUPPORTED")
            rows.append(
                {
                    "mode": mode,
                    "claim_id": c.claim_id,
                    "merged": is_merged,
                    "words": len(c.claim_text.split()),
                    "receipts": len(c.all_receipts()),
                    "hedging": c.source_hedging,
                    "verdict": verdict,
                    "prob": round(prob, 3),
                    "claim_text": c.claim_text,
                }
            )
        words = [len(c.claim_text.split()) for c in out] or [0]
        summary.append(
            (
                mode,
                len(out),
                len(merged),
                statistics.median(words),
                f"{sum(sup['all'])}/{len(sup['all'])}",
                f"{sum(sup['merged'])}/{len(sup['merged'])}" if sup["merged"] else "-",
            )
        )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["mode"])
        w.writeheader()
        w.writerows(rows)

    print("\nmode     claims  merged  median words  supported (sample)  supported (merged only)")
    for m, n, nm, mw, s_all, s_m in summary:
        print(f"{m:<8} {n:>6}  {nm:>6}  {mw:>12}  {s_all:>18}  {s_m:>23}")
    print(f"\nPer-claim results: {RESULTS_PATH}")
    if llm.is_mock:
        print("[NOTE] Mock backend: numbers above are a plumbing check only, not results.")
    print("[NOTE] Checker-graded on a small sample: use it to pick a mode, not as a paper result.")


if __name__ == "__main__":
    main()
