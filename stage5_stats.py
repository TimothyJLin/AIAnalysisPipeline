"""Small-sample statistics for the pipeline-vs-baseline comparison.

With ~40 baseline claims and 30 gold judgments, a bare percentage hides how uncertain it is.
Everything reported in Stage 5 goes through these helpers:

  wilson_ci            95% interval for a proportion (e.g. 12/40 supported)
  compare_proportions  two independent arms (Fisher's exact test, two-sided)
  mcnemar_exact        the SAME items scored for both arms (e.g. the 30 gold judgments)
  bootstrap_brier      Brier score with a bootstrap 95% interval
  bootstrap_brier_diff difference in Brier between two arms, bootstrap 95% interval
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import binomtest, fisher_exact

Z95 = 1.959963984540054


def wilson_ci(k: int, n: int, z: float = Z95) -> tuple[float | None, float | None]:
    """Wilson score interval; behaves well at small n and at 0% / 100%."""
    if n <= 0:
        return None, None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)


def proportion_block(k: int, n: int) -> dict[str, Any]:
    lo, hi = wilson_ci(k, n)
    return {"k": int(k), "n": int(n), "rate": round(k / n, 4) if n else None, "ci95": [lo, hi]}


def compare_proportions(k1: int, n1: int, k2: int, n2: int) -> dict[str, Any]:
    """Arm 1 vs arm 2 on independent items. Fisher's exact test (two-sided)."""
    out: dict[str, Any] = {"arm1": proportion_block(k1, n1), "arm2": proportion_block(k2, n2)}
    if n1 and n2:
        _, p = fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="two-sided")
        out["difference"] = round(k1 / n1 - k2 / n2, 4)
        out["fisher_p"] = round(float(p), 4)
    else:
        out["difference"], out["fisher_p"] = None, None
    return out


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict[str, Any]:
    """Paired comparison on the same items: only items where the arms disagree count."""
    if len(a) != len(b):
        raise ValueError("paired lists must be the same length")
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    discordant = only_a + only_b
    p = float(binomtest(only_a, discordant, 0.5).pvalue) if discordant else 1.0
    return {"only_arm1": only_a, "only_arm2": only_b, "both": sum(1 for x, y in zip(a, b) if x and y),
            "neither": sum(1 for x, y in zip(a, b) if not x and not y), "mcnemar_exact_p": round(p, 4)}


def bootstrap_brier(y: np.ndarray, p: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if len(y) == 0:
        return {"brier": None, "ci95": [None, None], "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    boots = np.mean((p[idx] - y[idx]) ** 2, axis=1)
    return {
        "brier": round(float(np.mean((p - y) ** 2)), 4),
        "ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
        "n": int(len(y)),
    }


def bootstrap_brier_diff(
    y1: np.ndarray, p1: np.ndarray, y2: np.ndarray, p2: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> dict[str, Any]:
    """Brier(arm1) - Brier(arm2), resampling each arm independently. Negative = arm1 better."""
    y1, p1, y2, p2 = (np.asarray(v, float) for v in (y1, p1, y2, p2))
    if len(y1) == 0 or len(y2) == 0:
        return {"difference": None, "ci95": [None, None]}
    rng = np.random.default_rng(seed)
    i1 = rng.integers(0, len(y1), size=(n_boot, len(y1)))
    i2 = rng.integers(0, len(y2), size=(n_boot, len(y2)))
    diffs = np.mean((p1[i1] - y1[i1]) ** 2, axis=1) - np.mean((p2[i2] - y2[i2]) ** 2, axis=1)
    lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    return {
        "difference": round(float(np.mean((p1 - y1) ** 2) - np.mean((p2 - y2) ** 2)), 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "excludes_zero": bool(lo > 0 or hi < 0),
    }


def fmt_prop(block: dict[str, Any]) -> str:
    """'12/40 = 30% [18-45%]'"""
    if not block or not block.get("n"):
        return "n/a"
    lo, hi = block["ci95"]
    return f"{block['k']}/{block['n']} = {block['rate'] * 100:.0f}% [{lo * 100:.0f}-{hi * 100:.0f}%]"
