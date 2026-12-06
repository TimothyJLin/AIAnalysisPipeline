"""Merge the filled labelling sheets, check agreement, and write human labels for --mode eval.

Steps
  1. Read data/labels/labels_*.csv + label_key.csv. Labels accepted: SUPPORTED/DISTORTED/UNSUPPORTED
     (or S/D/U, any case). Blank or invalid cells are listed and the merge stops.
  2. Agreement on the overlap items, BEFORE any discussion: % agreement, pairwise Cohen's kappa,
     Fleiss' kappa (3+ labellers), on the 3 labels and on SUPPORTED vs not.
  3. Final label per item: the assigned labeller's label; overlap items use the majority. Items
     with no majority are written to overlap_disagreements.csv - fill `final_label` there after
     discussing, then run this again.
  4. Writes human_verdict into data/human_eval_template.csv and prints the headline:
     human-SUPPORTED rate of what each arm shows the reader (grounded survivors vs all baseline
     claims), with 95% intervals and Fisher's exact test.
Then run:  .venv\\Scripts\\python.exe run_pipeline.py --mode eval --live
"""

from __future__ import annotations

import csv
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from sklearn.metrics import cohen_kappa_score  # noqa: E402

import config  # noqa: E402
from stage5_stats import compare_proportions, fmt_prop, proportion_block  # noqa: E402

LABEL_DIR = config.DATA_DIR / "labels"
VALID = {"S": "SUPPORTED", "D": "DISTORTED", "U": "UNSUPPORTED",
         "SUPPORTED": "SUPPORTED", "DISTORTED": "DISTORTED", "UNSUPPORTED": "UNSUPPORTED"}
CATS = ["SUPPORTED", "DISTORTED", "UNSUPPORTED"]


def fleiss_kappa(table: np.ndarray) -> float:
    """table[i, j] = number of raters who put item i in category j (same rater count per item)."""
    n = table.sum(axis=1)[0]
    if table.shape[0] == 0 or n < 2:
        return float("nan")
    p_j = table.sum(axis=0) / table.sum()
    p_i = ((table * (table - 1)).sum(axis=1)) / (n * (n - 1))
    p_bar, p_e = p_i.mean(), (p_j ** 2).sum()
    return float("nan") if p_e == 1 else float((p_bar - p_e) / (1 - p_e))


def _kappa(a: list[str], b: list[str]) -> float | None:
    if len(set(a) | set(b)) < 2:
        return None  # undefined when everyone used one label
    return round(float(cohen_kappa_score(a, b)), 3)


def main() -> None:
    key_path = LABEL_DIR / "label_key.csv"
    if not key_path.exists():
        raise SystemExit("No label_key.csv - run tools/make_label_sheets.py first.")
    key = {r["item_id"]: r for r in csv.DictReader(key_path.open(encoding="utf-8"))}

    labels: dict[str, dict[str, str]] = {}  # labeller -> item -> label
    problems: list[str] = []
    for sheet in sorted(LABEL_DIR.glob("labels_*.csv")):
        name = sheet.stem.removeprefix("labels_")
        labels[name] = {}
        for row in csv.DictReader(sheet.open(encoding="utf-8-sig")):
            raw = (row.get("label") or "").strip().upper()
            if raw not in VALID:
                problems.append(f"{sheet.name} {row.get('item_id')}: label '{row.get('label', '')}'")
            else:
                labels[name][row["item_id"]] = VALID[raw]
    if problems:
        print(f"{len(problems)} blank/invalid labels - fix these first:")
        for p in problems[:40]:
            print("  " + p)
        raise SystemExit(1)

    names = sorted(labels)
    overlap = [i for i, r in key.items() if r["overlap"] == "1"]
    report: dict = {"labelers": names, "n_items": len(key), "n_overlap": len(overlap)}

    # ---- agreement on overlap, before discussion
    rows3 = {n: [labels[n][i] for i in overlap] for n in names}
    rows2 = {n: ["S" if x == "SUPPORTED" else "N" for x in v] for n, v in rows3.items()}
    unanimous = sum(1 for k in range(len(overlap)) if len({rows3[n][k] for n in names}) == 1)
    report["overlap_unanimous"] = f"{unanimous}/{len(overlap)}"
    report["pairwise_cohen_kappa"] = {
        f"{a}-{b}": {"3_labels": _kappa(rows3[a], rows3[b]), "supported_vs_not": _kappa(rows2[a], rows2[b])}
        for a, b in itertools.combinations(names, 2)
    }
    if len(names) >= 3:
        table = np.array([[sum(1 for n in names if labels[n][i] == c) for c in CATS] for i in overlap])
        tbl2 = np.column_stack([table[:, 0], table[:, 1:].sum(axis=1)]) if len(overlap) else table
        report["fleiss_kappa"] = {"3_labels": round(fleiss_kappa(table), 3) if len(overlap) else None,
                                  "supported_vs_not": round(fleiss_kappa(tbl2), 3) if len(overlap) else None}

    # ---- final labels (majority on overlap; adjudication file for ties)
    adj_path = LABEL_DIR / "overlap_disagreements.csv"
    adjudicated = {}
    if adj_path.exists():
        for r in csv.DictReader(adj_path.open(encoding="utf-8-sig")):
            v = (r.get("final_label") or "").strip().upper()
            if v in VALID:
                adjudicated[r["item_id"]] = VALID[v]
    final: dict[str, str] = {}
    disagreements, unresolved = [], []
    for item_id, r in key.items():
        votes = [labels[n][item_id] for n in names if item_id in labels[n]]
        if not votes:
            unresolved.append(item_id)
            continue
        top, cnt = Counter(votes).most_common(1)[0]
        if len(set(votes)) > 1:
            disagreements.append({"item_id": item_id, **{n: labels[n].get(item_id, "") for n in names},
                                  "final_label": adjudicated.get(item_id, "")})
        if item_id in adjudicated:
            final[item_id] = adjudicated[item_id]
        elif cnt > len(votes) / 2:
            final[item_id] = top
        else:
            unresolved.append(item_id)
    if disagreements:
        with adj_path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(disagreements[0].keys()))
            w.writeheader()
            w.writerows(disagreements)

    # ---- write human_verdict into the eval template
    tpl = config.HUMAN_EVAL_CSV_PATH
    if tpl.exists():
        rows = list(csv.DictReader(tpl.open(encoding="utf-8")))
        lookup = {(key[i]["run_mode"], key[i]["claim_id"]): v for i, v in final.items()}
        who = {(key[i]["run_mode"], key[i]["claim_id"]): key[i]["assigned_to"] for i in final}
        hit = 0
        for row in rows:
            k = (row.get("run_mode", ""), row.get("claim_id", ""))
            if k in lookup:
                row["human_verdict"], row["reviewer"], hit = lookup[k], who[k], hit + 1
        with tpl.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        report["written_to_eval_template"] = hit

    # ---- headline: faithfulness of what each arm shows the reader
    def rate(set_names: tuple[str, ...]) -> tuple[int, int]:
        ids = [i for i, r in key.items() if r["set"] in set_names and i in final]
        return sum(final[i] == "SUPPORTED" for i in ids), len(ids)

    gs, gn = rate(("grounded_survived",))
    bs, bn = rate(("baseline",))
    rs, rn = rate(("grounded_rejected",))
    report["headline_output_faithfulness"] = compare_proportions(gs, gn, bs, bn)
    report["checker_rejected_but_human_supported"] = proportion_block(rs, rn)
    report["label_counts"] = {s: dict(Counter(final[i] for i, r in key.items() if r["set"] == s and i in final))
                              for s in ("grounded_survived", "grounded_rejected", "baseline")}
    (LABEL_DIR / "agreement_and_headline.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Labellers: {', '.join(names)} | items: {len(key)} | overlap: {len(overlap)} (unanimous {report['overlap_unanimous']})")
    for pair, k in report["pairwise_cohen_kappa"].items():
        print(f"  Cohen's kappa {pair}: 3 labels {k['3_labels']}, supported-vs-not {k['supported_vs_not']}")
    if "fleiss_kappa" in report:
        print(f"  Fleiss' kappa (all): 3 labels {report['fleiss_kappa']['3_labels']}, "
              f"supported-vs-not {report['fleiss_kappa']['supported_vs_not']}   (aim for >= 0.6)")
    h = report["headline_output_faithfulness"]
    print("\nHuman-SUPPORTED share of what each arm shows the reader:")
    print(f"  pipeline (survived claims) {fmt_prop(h['arm1'])}   baseline (all claims) {fmt_prop(h['arm2'])}   Fisher p={h['fisher_p']}")
    print(f"  checker-rejected claims humans called SUPPORTED: {fmt_prop(report['checker_rejected_but_human_supported'])}")
    if unresolved:
        print(f"\n{len(unresolved)} overlap item(s) have no majority: discuss, fill final_label in "
              f"{adj_path.name}, run this again. ({', '.join(unresolved[:10])})")
    else:
        print(f"\nAll {len(final)} items have a final label. Next: run_pipeline.py --mode eval --live")


if __name__ == "__main__":
    main()
