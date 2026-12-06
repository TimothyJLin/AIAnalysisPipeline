"""The checker's token-probability reader must look at the verdict value, not any SUP-like token."""

from __future__ import annotations

import math
from types import SimpleNamespace as NS

from llm_client import LiteLLMBackend


def _resp(tokens: list[tuple[str, list[tuple[str, float]]]]):
    content = [
        NS(token=t, top_logprobs=[NS(token=c, logprob=math.log(p)) for c, p in alts])
        for t, alts in tokens
    ]
    return NS(choices=[NS(logprobs=NS(content=content))])


def test_unsupported_split_as_un_plus_supported_is_not_read_as_support() -> None:
    r = _resp([
        ('{"', [('{"', 1.0)]), ("verdict", [("verdict", 1.0)]), ('":', [('":', 1.0)]), (' "', [(' "', 1.0)]),
        ("UN", [("UN", 0.9), ("SUP", 0.08), ("DIS", 0.02)]),
        ("SUPPORTED", [("SUPPORTED", 1.0)]),  # old code returned 1.0 from this token
        ('",', [('",', 1.0)]), (' "support', [(' "support', 1.0)]),
    ])
    p = LiteLLMBackend._extract_support_logprob(r)
    assert p is not None and abs(p - 0.08) < 1e-6


def test_supported_verdict_and_missing_position() -> None:
    r = _resp([('{"verdict": "', [('{"verdict": "', 1.0)]), ("SUP", [("SUP", 0.7), ("DIST", 0.2), ("UNS", 0.1)])])
    assert abs(LiteLLMBackend._extract_support_logprob(r) - 0.7) < 1e-6
    no_key = _resp([("SUPPORTED", [("SUPPORTED", 1.0)])])
    assert LiteLLMBackend._extract_support_logprob(no_key) is None
    assert LiteLLMBackend._extract_support_logprob(NS(choices=[NS(logprobs=None)])) is None
