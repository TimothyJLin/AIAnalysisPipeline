"""Stage 4.5: final check of the written assessment.

Stage 4 has an LLM write prose from the claims that survived Stages 2-3. Nothing guaranteed that
prose stays inside those claims. This stage splits the written assessment into sentences and
checks each one, with code only (no LLM calls), against the surviving claims it cites:

  ok                  cites surviving claim(s) and its wording matches one of them
  gap_statement       says what the evidence does NOT show (e.g. "No verified claim addresses intent")
  uncited             states something but cites no chunk
  unknown_citation    cites a chunk that no surviving claim uses
  weak_match          cites real claims, but its wording does not match any of them (possible add-on)
  number_not_in_claim contains a number that is in none of the cited claims or quotes
  hedge_upgrade       more certain than the cited claims (e.g. claim "likely", sentence states fact)
  vendor_unlabelled   cites a vendor-name-only claim without naming the vendor name or publisher

Everything not "ok" is listed in a "Final Check" section appended to the assessment, so a reader
sees exactly which sentences are not traceable. Nothing is deleted.
"""

from __future__ import annotations

import re
from collections import Counter

from rapidfuzz import fuzz

from schemas import AtomicClaim, DeterministicCheckDetail
from stage2_deterministic import hedge_level

_CHUNK_ID_RE = re.compile(r"[\w.\-]+__chunk_\d+")
_NUMBER_RE = re.compile(r"\b\d[\d,.]*\d\b|\b\d\b")
_RECEIPTS_HEADING = "## Verified Source Receipts"
MATCH_THRESHOLD = 50.0  # rapidfuzz token_set_ratio between a sentence and its best cited claim
_GAP_NEG_RE = re.compile(r"\b(no|not|none|nothing|without|absent|lacks?|unverified|unknown)\b", re.I)
_GAP_OBJ_RE = re.compile(r"\b(claims?|evidence|verified|sources?|reporting|established|inferred|asserted)\b", re.I)
# Reported speech keeps the source's certainty ("CISA states that ...") - not an upgrade by itself.
_ATTRIBUTED_RE = re.compile(r"\b(states?|stated|reports?|reported|says?|said|notes?|noted|according to|writes?|describes?)\b", re.I)


def _body(profile_md: str) -> str:
    return profile_md.split(_RECEIPTS_HEADING, 1)[0]


def split_sentences(profile_md: str) -> list[tuple[str, list[str]]]:
    """(sentence, citations of its line) for the assessment body; headings/tables/labels skipped.

    Writers often cite once at the end of a bullet, so a sentence without its own citation
    inherits the chunk ids cited elsewhere on the same line.
    """
    out: list[tuple[str, list[str]]] = []
    for line in _body(profile_md).splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "|", ">", "---")):
            continue
        line = re.sub(r"^[-*•]\s+|^\d+\.\s+", "", line)
        line_ids = list(dict.fromkeys(_CHUNK_ID_RE.findall(line)))
        # Split after sentence punctuation; a trailing "[doc, chunk]" stays with its sentence.
        for part in re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(*])", line):
            part = part.strip()
            plain = re.sub(r"[*_`]", "", part).strip()
            if len(re.sub(r"[^A-Za-z]", "", plain)) < 15 or plain.endswith(":"):
                continue  # labels like "**Assessment limits:**"
            if not re.search(r"[.!?\]]\W*$", plain) and len(plain.split()) < 12:
                continue  # list fragments continuing a previous sentence
            out.append((part, line_ids))
    return out


def _strip_for_matching(sentence: str) -> str:
    s = re.sub(r"\[[^\]]*__chunk_[^\]]*\]", " ", sentence)  # citations
    s = re.sub(r"\*\(hedging=[^)]*\)\*", " ", s)  # mock writer's "(hedging=..., p=0.83)"
    s = re.sub(r"\bT\d{4}(?:\.\d{3})?\b", " ", s)  # MITRE IDs are checked in Stage 2
    s = re.sub(r"[*_`]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def final_check(
    profile_md: str,
    surviving_claims: list[AtomicClaim],
    det_details: dict[str, DeterministicCheckDetail] | None = None,
    labels: dict[str, str] | None = None,
) -> tuple[list[dict], dict[str, int]]:
    """Check every sentence of the written assessment. Returns (per-sentence rows, counts)."""
    det_details = det_details or {}
    labels = labels or {}
    by_chunk: dict[str, list[AtomicClaim]] = {}
    for c in surviving_claims:
        for r in c.all_receipts():
            by_chunk.setdefault(r.chunk_id, []).append(c)

    rows: list[dict] = []
    for sent, line_ids in split_sentences(profile_md):
        chunk_ids = list(dict.fromkeys(_CHUNK_ID_RE.findall(sent))) or line_ids
        text = _strip_for_matching(sent)
        row = {"sentence": sent, "status": "ok", "best_claim": "", "match": 0.0, "detail": ""}
        if not chunk_ids:
            row["status"] = "gap_statement" if (_GAP_NEG_RE.search(text) and _GAP_OBJ_RE.search(text)) else "uncited"
            rows.append(row)
            continue
        cited = list({id(c): c for cid in chunk_ids for c in by_chunk.get(cid, [])}.values())
        if not cited:
            row["status"] = "unknown_citation"
            row["detail"] = ", ".join(chunk_ids)
            rows.append(row)
            continue

        scored = sorted(
            ((float(fuzz.token_set_ratio(text.lower(), c.claim_text.lower())), c) for c in cited),
            key=lambda x: -x[0],
        )
        best_score, best = scored[0]
        row["best_claim"], row["match"] = best.claim_id, round(best_score, 1)

        evidence = " ".join(
            [c.claim_text for c in cited] + [r.verbatim_quote for c in cited for r in c.all_receipts()]
        )
        missing_nums = [n for n in _NUMBER_RE.findall(text) if n not in evidence]
        # Unambiguous hedge words only (modals like "may/could" are too often about capability).
        claim_level = max(hedge_level(c.claim_text) for c in cited)
        sent_level = hedge_level(text)
        vendor_cited = [c for c in cited if (det_details.get(c.claim_id) and det_details[c.claim_id].vendor_name_only)]

        if best_score < MATCH_THRESHOLD:
            row["status"] = "weak_match"
        elif missing_nums:
            row["status"] = "number_not_in_claim"
            row["detail"] = ", ".join(missing_nums)
        elif sent_level > claim_level and not _ATTRIBUTED_RE.search(text):
            row["status"] = "hedge_upgrade"
            row["detail"] = f"sentence level {sent_level} > claim level {claim_level}"
        elif vendor_cited:
            names: set[str] = set()
            for c in vendor_cited:
                d = det_details[c.claim_id]
                names.update(n.lower() for n in d.reported_names)
                lab = labels.get(c.claim_id, "")
                m = re.match(r"Reported by (.+?) under the name (.+)$", lab)
                if m:
                    names.update(x.strip().lower() for x in re.split(r" and | / ", m.group(1) + " / " + m.group(2)))
            low = text.lower()
            if names and not any(n and n in low for n in names):
                row["status"] = "vendor_unlabelled"
                row["detail"] = "; ".join(sorted(names))
        rows.append(row)

    counts = dict(Counter(r["status"] for r in rows))
    counts["total"] = len(rows)
    return rows, counts


def final_check_section(rows: list[dict], counts: dict[str, int]) -> str:
    """Markdown section listing every sentence that did not pass."""
    bad = [r for r in rows if r["status"] not in ("ok", "gap_statement")]
    lines = [
        "## Final Check",
        "",
        f"{counts.get('ok', 0)}/{counts.get('total', 0)} sentences trace to a verified claim"
        f" ({counts.get('gap_statement', 0)} more state evidence gaps). "
        "Sentences below did not pass the automatic final check and should be read with care.",
        "",
    ]
    if not bad:
        lines.append("- All sentences passed.")
    for r in bad:
        snippet = r["sentence"] if len(r["sentence"]) <= 220 else r["sentence"][:217] + "..."
        extra = f" ({r['detail']})" if r["detail"] else ""
        lines.append(f"- **{r['status']}**{extra}: {snippet}")
    return "\n".join(lines) + "\n"


def run_final_check(
    profile_md: str,
    surviving_claims: list[AtomicClaim],
    det_details: dict[str, DeterministicCheckDetail],
    doc_meta: dict[str, dict[str, str]] | None = None,
) -> tuple[str, list[dict], dict[str, int]]:
    """Check the assessment and append the Final Check section. Returns (profile, rows, counts)."""
    from stage4_synthesize import vendor_label

    labels = {}
    for c in surviving_claims:
        lab = vendor_label(c, det_details.get(c.claim_id), doc_meta)
        if lab:
            labels[c.claim_id] = lab
    rows, counts = final_check(profile_md, surviving_claims, det_details, labels)
    return f"{profile_md.rstrip()}\n\n{final_check_section(rows, counts)}", rows, counts
