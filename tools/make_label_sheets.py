"""Make blind human-labelling sheets (the gold-standard labels) from the latest grounded + baseline run.

Sample (fixed seed, so re-running gives the same sheets):
  baseline  all claims (or a random 40 if there are more)
  grounded  30 random claims that survived every gate + 10 random claims the checker rejected
  overlap   15 of those items go to EVERY labeller (measures human-human agreement)
The rest is split evenly between labellers. Each sheet is shuffled and hides which arm wrote a
claim, the checker's verdict and every probability.

Output (data/labels/):
  labels_<name>.csv    one per labeller: fill the `label` column (SUPPORTED / DISTORTED / UNSUPPORTED)
  label_key.csv        maps item_id -> arm + claim_id. Labellers must NOT open this.
  LABELING_GUIDE.md    the rules, same for everyone

Usage (repo root, after the live grounded + baseline runs):
    .venv\\Scripts\\python.exe tools\\make_label_sheets.py --labelers micah,timothy,teammate3
Then each person fills their sheet; merge with tools\\merge_labels.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from corpus import doc_meta  # noqa: E402
from schemas import AtomicClaim, PipelineRunBundle  # noqa: E402
from stage4_synthesize import filter_surviving_claims  # noqa: E402

LABEL_DIR = config.DATA_DIR / "labels"
SEED = 20261206

GUIDE = """# Labelling guide (read before starting)

You get a claim and the source text it cites. Judge the claim ONLY against that source text and the
`document` line - not your own knowledge, not other reports. Put one of these in the `label` column:

| label | meaning |
|---|---|
| SUPPORTED | Every factual part of the claim is in the source text, with the same scope, the same certainty and the same attribution. |
| DISTORTED | The core fact is in the source, but the claim overstates it: broader scope ("in one intrusion" -> "routinely"), stronger certainty ("likely" -> stated as fact), or wrong attribution (a vendor's finding credited to CISA, or "Earth Estries" written as "Salt Typhoon" when the source does not link them). |
| UNSUPPORTED | The fact, number, technique or quote is not in the source text, or the source contradicts it. |

Rules
1. Torn between SUPPORTED and DISTORTED? Pick DISTORTED and write a few words in `note`.
2. A MITRE ID in the claim must match the behaviour described; a mismatched ID makes it DISTORTED.
3. The `document` line is human-verified: if it says the whole report is about Salt Typhoon, a passage
   saying "the threat actor" counts as Salt Typhoon. It never makes Earth Estries / GhostEmperor /
   FamousSparrow equal to Salt Typhoon.
4. Do not open label_key.csv, human_eval_template.csv or the app's results while labelling.
5. Do not discuss items with each other until everyone has finished.
6. About 1 minute per item. Save the file as CSV (keep the columns as they are).
"""


def _load(mode: str) -> PipelineRunBundle:
    path = config.ARTIFACTS_DIR / f"{mode}_bundle.json"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run --mode {mode} --live first.")
    return PipelineRunBundle(**json.loads(path.read_text(encoding="utf-8")))


def _source_text(bundle: PipelineRunBundle, claim: AtomicClaim) -> str:
    chunks = {c.chunk_id: c for c in bundle.chunks}
    parts, seen = [], set()
    for r in claim.all_receipts():
        if r.chunk_id in chunks and r.chunk_id not in seen:
            seen.add(r.chunk_id)
            ch = chunks[r.chunk_id]
            parts.append(f"[{ch.doc_id} | {ch.section_title}]\n{ch.raw_text.strip()}")
    return "\n\n-----\n\n".join(parts) or "(no source text found for this citation)"


def _document_line(claim: AtomicClaim, meta: dict[str, dict[str, str]]) -> str:
    lines = []
    for d in dict.fromkeys(r.doc_id for r in claim.all_receipts()):
        m = meta.get(d, {})
        lines.append(f"{d}: {m.get('publisher', '?')} - names used: {m.get('names_used', '?')} "
                     f"({m.get('attribution', '?')})")
    return " | ".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labelers", default="micah,timothy,teammate3", help="Comma-separated first names.")
    ap.add_argument("--baseline-n", type=int, default=40)
    ap.add_argument("--survived-n", type=int, default=30)
    ap.add_argument("--rejected-n", type=int, default=10)
    ap.add_argument("--overlap-n", type=int, default=15)
    ap.add_argument("--allow-mock", action="store_true", help="Allow mock bundles (practice sheets only).")
    ap.add_argument("--force", action="store_true", help="Overwrite existing sheets (erases filled labels!).")
    args = ap.parse_args()

    labelers = [n.strip().lower() for n in args.labelers.split(",") if n.strip()]
    if len(labelers) < 2:
        raise SystemExit("Need at least 2 labellers for the overlap check.")
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    existing = list(LABEL_DIR.glob("labels_*.csv"))
    if existing and not args.force:
        raise SystemExit(f"Sheets already exist in {LABEL_DIR} (may hold labels). Use --force to overwrite.")

    grounded, baseline = _load("grounded"), _load("baseline")
    not_live = [b.mode for b in (grounded, baseline) if b.backend != "live"]
    if not_live and not args.allow_mock:
        raise SystemExit(f"{not_live} bundle(s) are not from a live run. Rerun with --live (or --allow-mock to practise).")

    rng = random.Random(SEED)
    survived_ids = {c.claim_id for c, _ in filter_surviving_claims(grounded.claims, grounded.validations)}
    g_surv = [c for c in grounded.claims if c.claim_id in survived_ids]
    g_rej = [c for c in grounded.claims if c.claim_id not in survived_ids]
    b_all = list(baseline.claims)

    def take(pool: list[AtomicClaim], n: int) -> list[AtomicClaim]:
        pool = sorted(pool, key=lambda c: c.claim_id)
        return pool if len(pool) <= n else rng.sample(pool, n)

    picked: list[tuple[str, str, PipelineRunBundle, AtomicClaim]] = []
    picked += [("baseline", "baseline", baseline, c) for c in take(b_all, args.baseline_n)]
    rej = take(g_rej, args.rejected_n)
    surv = take(g_surv, args.survived_n + max(0, args.rejected_n - len(rej)))  # top up if few rejections
    picked += [("grounded", "grounded_survived", grounded, c) for c in surv]
    picked += [("grounded", "grounded_rejected", grounded, c) for c in rej]
    rng.shuffle(picked)

    ids = [f"L{n:03d}" for n in rng.sample(range(1, 1000), len(picked))]
    items = list(zip(ids, picked))
    # Overlap: stratified across the three sets so agreement covers both arms.
    by_set: dict[str, list] = {}
    for it in items:
        by_set.setdefault(it[1][1], []).append(it)
    overlap: list = []
    for key in ("baseline", "grounded_survived", "grounded_rejected"):
        share = round(args.overlap_n * len(by_set.get(key, [])) / max(1, len(items)))
        overlap += by_set.get(key, [])[:share]
    for it in items:
        if len(overlap) >= args.overlap_n:
            break
        if it not in overlap:
            overlap.append(it)
    overlap_ids = {it[0] for it in overlap}
    rest = [it for it in items if it[0] not in overlap_ids]

    assign: dict[str, list] = {n: list(overlap) for n in labelers}
    for i, it in enumerate(rest):
        assign[labelers[i % len(labelers)]].append(it)

    meta = doc_meta(Path(grounded.corpus_dir)) if grounded.corpus_dir else doc_meta(config.RAW_TEST_DIR)
    cols = ["item_id", "label", "note", "claim", "document", "source_text"]
    for name, its in assign.items():
        its = its[:]
        random.Random(f"{SEED}-{name}").shuffle(its)
        with (LABEL_DIR / f"labels_{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for item_id, (_, _, bundle, claim) in its:
                w.writerow({
                    "item_id": item_id, "label": "", "note": "", "claim": claim.claim_text,
                    "document": _document_line(claim, meta), "source_text": _source_text(bundle, claim),
                })

    with (LABEL_DIR / "label_key.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item_id", "run_mode", "claim_id", "set", "overlap", "assigned_to"])
        w.writeheader()
        for item_id, (mode, set_name, _, claim) in items:
            who = labelers if item_id in overlap_ids else [n for n, its in assign.items() if any(i == item_id for i, _ in its)]
            w.writerow({"item_id": item_id, "run_mode": mode, "claim_id": claim.claim_id, "set": set_name,
                        "overlap": int(item_id in overlap_ids), "assigned_to": ";".join(who)})
    (LABEL_DIR / "LABELING_GUIDE.md").write_text(GUIDE, encoding="utf-8")

    counts = {k: len(v) for k, v in by_set.items()}
    print(f"Sampled {len(items)} claims {counts}; {len(overlap_ids)} overlap items labelled by everyone.")
    for name, its in assign.items():
        print(f"  labels_{name}.csv: {len(its)} items")
    print(f"Key (do not open while labelling): {LABEL_DIR / 'label_key.csv'}")
    if not_live:
        print("[NOTE] Built from MOCK bundles: practice sheets only, not for results.")


if __name__ == "__main__":
    main()
