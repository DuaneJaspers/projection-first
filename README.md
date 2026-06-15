# Projection First

*Two-stage low-rank MLP acceleration for bandwidth-bound LLM inference.*

**Version:** 1.0.0 | **License:** CC-BY-4.0 (paper) + MIT (code) | **Date:** 2026-06-15

---

## What is this?

A measured attempt to reduce LLM inference bandwidth by replacing full MLP computation with a low-rank approximation for "easy" tokens, falling back to full MLP for "hard" ones.

**The honest result:** 16-28% MLP bandwidth savings at negligible quality loss (KL < 0.02, 100% top-1 match). But the low-rank subspace generalizes poorly across input distributions, and the error predictor doesn't work. The approach is a mild accelerator, not a breakthrough.

Related: [Weight Reuse Factor](https://github.com/DuaneJaspers/weight-reuse-factor) — the theoretical framework this is built on.

---

## Measured Results

| Model | Best threshold | KL div | Top-1 | BW savings | R-factor |
|---|---|---|---|---|---|
| distilgpt2 (6 layers) | 2.0 | 0.019 | 100% | 28% | 1.39 |
| gpt2 (12 layers) | 2.0 | 0.009 | 100% | 16% | 1.19 |

Always-approx (no fallback) is catastrophic: top-1 drops to 40-60%.

---

## Key Findings

1. **SVD structure is real** — MLP weight products have effective rank 1-36% of d (kill gate passed)
2. **Generalization gap is the bottleneck** — train cos_sim 0.9998 but test drops to 0.34-0.94
3. **Linear error predictor is useless** — correlation ≈ 0 across all layers
4. **Conservative threshold works** — 16-28% bandwidth savings at KL < 0.02
5. **Middle layers generalize worst** — suggesting input-distribution-specific transformations

---

## Files

| File | Description |
|---|---|
| `measure_svd_rank.py` | Kill gate: SVD rank analysis of MLP weight products |
| `build_approximation.py` | Low-rank approximation quality measurement at multiple ranks |
| `projection_first.py` | Full two-stage inference pipeline + evaluation |
| `PROJECTION_FIRST.md` | Position paper with full results and analysis |
| `results/` | JSON output from all measurements |

---

## Reproduce

```bash
# Kill gate: SVD rank analysis
python3 measure_svd_rank.py distilgpt2 gpt2

# Approximation quality at multiple ranks
python3 build_approximation.py distilgpt2

# Full evaluation (two-stage inference)
python3 projection_first.py distilgpt2
python3 projection_first.py gpt2
```

Requires: `torch`, `transformers`, `numpy`

---

## 90-Day Stop-Loss

**Kill date:** 2026-09-13

Continues if any of: generalization gap closes (test cos_sim > 0.95 all layers), nonlinear error predictor achieves corr > 0.7, or results scale to 7B+ with > 40% bandwidth savings at KL < 0.05.

Otherwise: mild accelerator not worth the complexity over quantization + speculative decoding.
