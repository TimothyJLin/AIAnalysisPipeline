# Pilot run, 2026-12-05

First live run on the frozen Salt Typhoon corpus (S01-S10; S03 is still the 25 Oct 2024 statement).

- Writer: anthropic/claude-sonnet-5-5 | Checker: openai/gpt-5.6-terra (5 votes per claim)
- Grounded: 40 consolidated claims (stage 2.5 merging ON), 9 SUPPORTED / 11 DISTORTED / 20 UNSUPPORTED
- Baseline: 40 claims, 32/40 passed the code check, 12 SUPPORTED / 9 DISTORTED / 19 UNSUPPORTED

Known issues in this pilot (fix before final numbers):
- Baseline citations are re-matched to the best chunk in the corpus (_match_best_chunk), which can rescue wrong citations.
- No final check of the written profiles; claims are not yet human-labeled.
- Models only allow default temperature, so runs are not deterministic.
