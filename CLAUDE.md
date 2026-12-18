# CLAUDE.md

Read and follow **`AGENTS.md`** in the repository root as the authoritative contract for this **pure academic & defensive PQC hardness-evaluation and ML interpretability project** (synthetic toy benchmarks only, $n \le 256$).

Quick critical reminders before writing any code:
1. Read `docs/07_implementation_spec.md` before creating `src/` files.
2. Do **not** use `torch.nn.TransformerEncoder` (implement custom `LWETransformerEncoder` returning per-head attention weights and layer residuals).
3. Always center `b` in `int64` and compute `2 * pi * b / q` in `float64` before casting to `float32`.
4. Run and pass all 5 tests in `pytest tests/test_sanity.py` before launching any full sweep.
5. Log every completed run in `RESEARCH_LOG.md`.
