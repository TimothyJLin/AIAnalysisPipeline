"""Stage 2.5: Cross-chunk deduplication and multi-receipt dossier consolidation."""

from __future__ import annotations

import math
import os
import re
from collections import defaultdict
from typing import Any

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer

import config
from llm_client import LLMBackend
from schemas import AtomicClaim, ClaimCategory, DeterministicCheckDetail, SourceReceipt

_EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
_EMBEDDING_MODEL_SINGLETON: dict[str, Any] = {}

_ATTRIBUTION_PRIORITY: dict[str, int] = {
    "authoring_agency_confirmed": 4,
    "analytic_judgment": 3,
    "industry_partner_reported": 2,
    "unspecified": 1,
}


def _dedupe_and_rank_receipts(
    cluster_claims: list[AtomicClaim],
    max_receipts: int = config.MAX_RECEIPTS_PER_CLAIM,
) -> list[SourceReceipt]:
    """Deduplicate identical quotes and select up to max_receipts prioritizing cross-doc corroboration."""
    unique_by_quote: dict[str, SourceReceipt] = {}
    for claim in cluster_claims:
        for receipt in claim.all_receipts():
            norm_q = re.sub(r"\s+", " ", receipt.verbatim_quote).strip().lower()
            if not norm_q:
                continue
            existing = unique_by_quote.get(norm_q)
            if existing is None or (
                _ATTRIBUTION_PRIORITY.get(receipt.source_attribution, 0)
                > _ATTRIBUTION_PRIORITY.get(existing.source_attribution, 0)
            ):
                unique_by_quote[norm_q] = receipt

    candidates = list(unique_by_quote.values())
    if len(candidates) <= max_receipts:
        return sorted(
            candidates,
            key=lambda r: (
                -_ATTRIBUTION_PRIORITY.get(r.source_attribution, 0),
                -len(r.verbatim_quote),
            ),
        )

    # First pick strongest receipt per distinct doc_id for cross-source corroboration
    ranked_all = sorted(
        candidates,
        key=lambda r: (
            -_ATTRIBUTION_PRIORITY.get(r.source_attribution, 0),
            -len(r.verbatim_quote),
        ),
    )
    selected: list[SourceReceipt] = []
    seen_docs: set[str] = set()
    for r in ranked_all:
        if r.doc_id not in seen_docs:
            selected.append(r)
            seen_docs.add(r.doc_id)
            if len(selected) >= max_receipts:
                return selected

    for r in ranked_all:
        if r not in selected:
            selected.append(r)
            if len(selected) >= max_receipts:
                break
    return selected


def _get_embedding_model(model_id: str = _EMBEDDING_MODEL_ID) -> Any | None:
    """Lazily load and cache SentenceTransformer bi-encoder, returning None when offline."""
    if os.getenv("CTI_OFFLINE_EMBEDDINGS", "0") == "1":
        return None
    if model_id in _EMBEDDING_MODEL_SINGLETON:
        return _EMBEDDING_MODEL_SINGLETON[model_id]
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_id)
    except Exception:
        _EMBEDDING_MODEL_SINGLETON[model_id] = None
        return None
    _EMBEDDING_MODEL_SINGLETON[model_id] = model
    return model


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return arr / norms


def _encode_with_backend_info(texts: list[str]) -> tuple[np.ndarray, bool]:
    """Encode texts into L2-normalized vectors, returning (matrix, used_dense_biencoder)."""
    n = len(texts)
    if n == 0:
        return np.zeros((0, 0), dtype=float), False

    model = _get_embedding_model()
    if model is not None:
        try:
            emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            return _l2_normalize_rows(np.asarray(emb, dtype=float)), True
        except Exception:
            pass

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    try:
        tfidf = vectorizer.fit_transform(texts).toarray()
    except ValueError:
        return np.eye(n, dtype=float), False
    return _l2_normalize_rows(tfidf), False


def _encode_claim_texts(texts: list[str]) -> np.ndarray:
    """Encode claim texts using frozen all-MiniLM-L6-v2 embeddings with TF-IDF offline fallback."""
    mat, _ = _encode_with_backend_info(texts)
    return mat


def _cluster_indices_semantic(
    texts: list[str],
    n_clusters: int | None = None,
    distance_threshold: float | None = None,
    linkage: str = "average",
) -> list[list[int]]:
    """Cluster short claim texts via cosine distance using semantic embeddings or TF-IDF fallback."""
    n = len(texts)
    if n <= 1:
        return [[0]] if n == 1 else []

    mat_norm, used_dense = _encode_with_backend_info(texts)
    sim = np.clip(mat_norm @ mat_norm.T, -1.0, 1.0)
    dist = np.clip(1.0 - sim, 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)

    if n_clusters is not None:
        k = max(1, min(n, n_clusters))
        model = AgglomerativeClustering(
            n_clusters=k,
            metric="precomputed",
            linkage=linkage,
        )
    else:
        default_thresh = 0.22 if used_dense else 0.35
        thresh = distance_threshold if distance_threshold is not None else default_thresh
        model = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=thresh,
            metric="precomputed",
            linkage=linkage,
        )

    labels = model.fit_predict(dist)
    groups: dict[int, list[int]] = defaultdict(list)
    for idx, lbl in enumerate(labels):
        groups[int(lbl)].append(idx)
    return list(groups.values())


def _cluster_indices_tfidf(
    texts: list[str],
    n_clusters: int | None = None,
    distance_threshold: float | None = None,
    linkage: str = "average",
) -> list[list[int]]:
    """Cluster short claim texts via semantic/TF-IDF cosine distance using AgglomerativeClustering."""
    return _cluster_indices_semantic(
        texts,
        n_clusters=n_clusters,
        distance_threshold=distance_threshold,
        linkage=linkage,
    )


def _merge_small_buckets_to_target(
    clusters: list[list[AtomicClaim]],
    target_max: int,
) -> list[list[AtomicClaim]]:
    """If cluster count exceeds target_max, sub-cluster within each category down to target_max."""
    if len(clusters) <= target_max:
        return clusters

    by_cat: dict[ClaimCategory, list[list[AtomicClaim]]] = defaultdict(list)
    for cl in clusters:
        by_cat[cl[0].category].append(cl)

    total_clusters = len(clusters)
    merged: list[list[AtomicClaim]] = []
    for cat, cat_clusters in by_cat.items():
        if len(cat_clusters) <= 2:
            merged.extend(cat_clusters)
            continue
        share = max(2, int(round(target_max * (len(cat_clusters) / total_clusters))))
        if len(cat_clusters) <= share:
            merged.extend(cat_clusters)
            continue
        rep_texts = [" ".join(c.claim_text for c in cl) for cl in cat_clusters]
        grouped_idxs = _cluster_indices_tfidf(rep_texts, n_clusters=share)
        for idxs in grouped_idxs:
            combined: list[AtomicClaim] = []
            for i in idxs:
                combined.extend(cat_clusters[i])
            merged.append(combined)

    # Final safety merge of smallest same-category clusters if rounding overshot target_max
    while len(merged) > target_max:
        # Find two smallest clusters sharing a category
        pair_found = False
        merged.sort(key=len)
        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                if merged[i][0].category == merged[j][0].category:
                    merged[i] = merged[i] + merged[j]
                    merged.pop(j)
                    pair_found = True
                    break
            if pair_found:
                break
        if not pair_found:
            merged[0] = merged[0] + merged[1]
            merged.pop(1)
    return merged


def _build_initial_clusters(
    surviving: list[AtomicClaim],
    target_min: int,
    target_max: int,
) -> list[list[AtomicClaim]]:
    """Group surviving claims by (category, mitre_id) and TF-IDF similarity."""
    by_mitre_bucket: dict[tuple[ClaimCategory, str | None], list[AtomicClaim]] = defaultdict(list)
    for claim in surviving:
        by_mitre_bucket[(claim.category, claim.mitre_id)].append(claim)

    clusters: list[list[AtomicClaim]] = []
    # When corpus is large enough (>= target_min), allocate ~target_mid clusters across buckets
    total = len(surviving)
    target_mid = (target_min + target_max) // 2

    for (cat, mitre_id), bucket_claims in by_mitre_bucket.items():
        if len(bucket_claims) == 1:
            clusters.append(bucket_claims)
            continue

        if total < target_min:
            # Small smoke corpus: merge only high-similarity claims (cosine >= 0.45 -> dist <= 0.55)
            grouped = _cluster_indices_tfidf(
                [c.claim_text for c in bucket_claims],
                distance_threshold=0.55,
            )
            for idxs in grouped:
                clusters.append([bucket_claims[i] for i in idxs])
        elif mitre_id is not None:
            # Same category + same MITRE ID: keep 1 consolidated claim unless clearly distinct sub-behaviors
            if len(bucket_claims) <= 4:
                clusters.append(bucket_claims)
            else:
                k = min(2, math.ceil(len(bucket_claims) / 5))
                grouped = _cluster_indices_tfidf([c.claim_text for c in bucket_claims], n_clusters=k)
                for idxs in grouped:
                    clusters.append([bucket_claims[i] for i in idxs])
        else:
            # mitre_id is None: sub-cluster proportionally into ~target_mid buckets
            prop_k = max(1, min(len(bucket_claims), round(target_mid * (len(bucket_claims) / total))))
            grouped = _cluster_indices_tfidf([c.claim_text for c in bucket_claims], n_clusters=prop_k)
            for idxs in grouped:
                clusters.append([bucket_claims[i] for i in idxs])

    if total >= target_min and len(clusters) > target_max:
        clusters = _merge_small_buckets_to_target(clusters, target_max=target_max)

    # If a large corpus collapsed slightly below target_min, split the largest cluster
    if total >= target_min:
        while len(clusters) < target_min:
            splittable = [idx for idx, cl in enumerate(clusters) if len(cl) >= 2]
            if not splittable:
                break
            largest_idx = max(splittable, key=lambda idx: len(clusters[idx]))
            big = clusters.pop(largest_idx)
            sub = _cluster_indices_tfidf([c.claim_text for c in big], n_clusters=2)
            for idxs in sub:
                clusters.append([big[i] for i in idxs])

    return clusters


def _dominant_mitre_id(cluster_claims: list[AtomicClaim]) -> str | None:
    counts: dict[str, int] = defaultdict(int)
    for c in cluster_claims:
        if c.mitre_id:
            counts[c.mitre_id] += 1
    if not counts:
        return None
    return max(counts.keys(), key=lambda m: counts[m])


def _hedge_caution(claim: AtomicClaim) -> int:
    """Lower = more cautious. 'unspecified' sorts last so a stated hedge always wins."""
    rank = config.HEDGING_RANK.get(claim.source_hedging, 0)
    return 99 if rank == 0 else rank


def _pick_representative(
    cluster_claims: list[AtomicClaim],
    det_details: dict[str, DeterministicCheckDetail],
) -> AtomicClaim:
    """Most cautious hedge first, then an exact-quote receipt, then the shortest (most atomic) wording."""

    def key(c: AtomicClaim) -> tuple[int, int, int]:
        det = det_details.get(c.claim_id)
        exact = 0 if (det is not None and getattr(det, "quote_exact", False)) else 1
        return (_hedge_caution(c), exact, len(c.claim_text))

    return min(cluster_claims, key=key)


def _receipts_anchor_first(
    anchor: AtomicClaim,
    cluster_claims: list[AtomicClaim],
    max_receipts: int,
) -> list[SourceReceipt]:
    """Anchor's own receipts first (they support its exact wording), then corroborating ones from duplicates."""
    out: list[SourceReceipt] = []
    seen: set[str] = set()
    others = [c for c in cluster_claims if c is not anchor]
    # Prefer corroboration from documents the anchor does not already cite.
    anchor_docs = {r.doc_id for r in anchor.all_receipts()}
    extra = [r for c in others for r in c.all_receipts()]
    extra.sort(key=lambda r: (r.doc_id in anchor_docs, -_ATTRIBUTION_PRIORITY.get(r.source_attribution, 0)))
    for r in list(anchor.all_receipts()) + extra:
        norm_q = re.sub(r"\s+", " ", r.verbatim_quote).strip().lower()
        if not norm_q or norm_q in seen:
            continue
        seen.add(norm_q)
        out.append(r)
        if len(out) >= max_receipts:
            break
    return out


def dedupe_claims(
    surviving: list[AtomicClaim],
    det_details: dict[str, DeterministicCheckDetail],
    actor: str,
    similarity: float | None = None,
    max_receipts: int = config.MAX_RECEIPTS_PER_CLAIM,
) -> list[AtomicClaim]:
    """Merge only near-duplicate claims inside strict (category, mitre_id, contested_alias) buckets.

    No LLM rewrite: each merged claim keeps one representative claim's text and hedge word-for-word,
    so the checker grades wording that came straight out of a single chunk.
    """
    buckets: dict[tuple[ClaimCategory, str | None, bool], list[AtomicClaim]] = defaultdict(list)
    for c in surviving:
        mitre_key = (c.mitre_id or "").strip().upper() or None
        det = det_details.get(c.claim_id)
        contested = bool(det.contested_alias) if det is not None else False
        buckets[(c.category, mitre_key, contested)].append(c)

    out: list[AtomicClaim] = []
    idx = 0
    explicit_thresh = (1.0 - similarity) if similarity is not None else None
    for bucket_claims in buckets.values():
        groups = _cluster_indices_semantic(
            [c.claim_text for c in bucket_claims],
            distance_threshold=explicit_thresh,
            linkage="average",
        )
        for idxs in groups:
            cluster_claims = [bucket_claims[i] for i in idxs]
            anchor = _pick_representative(cluster_claims, det_details)
            receipts = _receipts_anchor_first(anchor, cluster_claims, max_receipts)
            if not receipts:
                continue
            idx += 1
            primary = receipts[0]
            out.append(
                AtomicClaim(
                    claim_id=f"cap_{idx:03d}",
                    actor=anchor.actor or actor,
                    category=anchor.category,
                    claim_text=anchor.claim_text,
                    source_hedging=anchor.source_hedging,
                    mitre_id=anchor.mitre_id,
                    receipts=receipts,
                    doc_id=primary.doc_id,
                    chunk_id=primary.chunk_id,
                    verbatim_quote=primary.verbatim_quote,
                )
            )
    return out


def consolidate_claims(
    claims: list[AtomicClaim],
    det_details: dict[str, DeterministicCheckDetail],
    actor: str,
    llm: LLMBackend,
    target_min: int = config.CONSOLIDATED_MIN_CLAIMS,
    target_max: int = config.CONSOLIDATED_MAX_CLAIMS,
    max_receipts: int = config.MAX_RECEIPTS_PER_CLAIM,
    mode: str | None = None,
) -> list[AtomicClaim]:
    """Stage 2.5. Mode comes from config.MERGE_MODE unless given: "dedupe" | "off" | "llm"."""
    mode = (mode or config.MERGE_MODE).lower()
    surviving = [
        c
        for c in claims
        if c.claim_id in det_details and det_details[c.claim_id].deterministic_pass
    ]
    if not surviving:
        return []

    if mode == "off":
        return list(surviving)
    if mode == "dedupe":
        return dedupe_claims(surviving, det_details, actor, max_receipts=max_receipts)
    if mode != "llm":
        raise ValueError(f"Unknown CTI_MERGE_MODE '{mode}' (use dedupe, off, or llm)")

    clusters = _build_initial_clusters(
        surviving=surviving,
        target_min=target_min,
        target_max=target_max,
    )

    consolidated: list[AtomicClaim] = []
    for idx, cluster_claims in enumerate(clusters, start=1):
        merged_receipts = _dedupe_and_rank_receipts(cluster_claims, max_receipts=max_receipts)
        if not merged_receipts:
            continue

        category = cluster_claims[0].category
        mitre_id = _dominant_mitre_id(cluster_claims)

        if len(cluster_claims) == 1:
            base = cluster_claims[0]
            primary = merged_receipts[0]
            consolidated.append(
                AtomicClaim(
                    claim_id=f"cap_{idx:02d}",
                    actor=base.actor or actor,
                    category=category,
                    claim_text=base.claim_text,
                    source_hedging=base.source_hedging,
                    mitre_id=mitre_id,
                    receipts=merged_receipts,
                    doc_id=primary.doc_id,
                    chunk_id=primary.chunk_id,
                    verbatim_quote=primary.verbatim_quote,
                )
            )
            continue

        merged_text, merged_hedging = llm.consolidate_cluster(
            model=config.GENERATOR_MODEL,
            actor=actor,
            category=category,
            mitre_id=mitre_id,
            cluster_claims=cluster_claims,
            merged_receipts=merged_receipts,
        )
        primary = merged_receipts[0]
        consolidated.append(
            AtomicClaim(
                claim_id=f"cap_{idx:02d}",
                actor=actor,
                category=category,
                claim_text=merged_text.strip(),
                source_hedging=merged_hedging,
                mitre_id=mitre_id,
                receipts=merged_receipts,
                doc_id=primary.doc_id,
                chunk_id=primary.chunk_id,
                verbatim_quote=primary.verbatim_quote,
            )
        )
    return consolidated
