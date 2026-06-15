# Projection First: Two-Stage Low-Rank MLP Acceleration for Bandwidth-Bound LLM Inference

**Version:** 1.1.0  
**Date:** 2026-06-15  
**License:** CC-BY-4.0  
**Status:** v1.1 tested and plateaued — stop-loss triggered early

---

## TL;DR

Projection First replaces full MLP computation with a low-rank approximation for "easy" tokens, falling back to full MLP for "hard" ones. **v1.0** achieved 16-28% MLP bandwidth savings at KL < 0.02 on distilgpt2/gpt2. **v1.1** tested three targeted fixes against the v1.0 post-mortem. Results:

- **Weight-intrinsic pruning (Fix #1): FAILED.** 3× worse than data-aware SVD at every parameter budget. Weight norms don't predict functional neuron importance.
- **Activation-norm confidence (Fix #2): REAL SIGNAL, WRONG DIRECTION.** Correlation is strong (|r| = 0.5-0.9) but consistently **negative** — high activation norm → low error. v1.0 had the direction inverted, skipping good tokens. Fixed in v1.1.
- **Layer-selective (Fix #3): LIMITED.** Only 2 of 6 layers pass the quality threshold. Middle layers are fundamentally unreliable.

**Bottom line:** v1.1's best config (direction-aware confidence, all layers, k=192) achieves 50% skip rate and 47% BW savings (R=1.90), but at KL=0.60 — unacceptable for production. v1.0's conservative threshold (KL=0.019, 28% savings, R=1.39) remains the best quality-preserving result. **The approach has plateaued.** The three fixes addressed symptoms, not root cause.

---

## v1.0 Recap

### Method

GPT-2 style MLP layers: `y = GELU(LayerNorm(x) @ W_fc + b_fc) @ W_proj + b_proj`

Two-stage: cheap low-rank approximation (data-aware SVD + ridge regression) for safe tokens, full MLP fallback for hard ones.

### v1.0 Results

| Model | Threshold | KL | Top-1 | BW savings | R |
|---|---|---|---|---|---|
| distilgpt2 | 2.0 | 0.019 | 100% | 28% | 1.39 |
| gpt2 | 2.0 | 0.009 | 100% | 16% | 1.19 |

### v1.0 Problems (post-mortem)

1. **Generalization gap:** train cos_sim 0.9998 → test 0.34-0.94
2. **Error predictor useless:** linear predictor correlation ≈ 0
3. **Only some layers compress:** first/last generalize, middle layers don't

---

## v1.1: Three Targeted Fixes

### Fix #1: Weight-Intrinsic Neuron Pruning

**Hypothesis:** Rank neurons by `||W_fc[:,i]||₂ × ||W_proj[i,:]||₂` — data-independent, so no generalization gap.

**Method:** Keep top-k neurons by importance score. Also tested "bias-aware" variant: `importance × sigmoid(b_fc / ||W_fc[:,i]||)`.

**Result:**

| k | Method | Mean test cos_sim | Min layer |
|---|---|---|---|
| 48 | Magnitude | 0.217 | -0.021 |
| 48 | Bias-aware | 0.227 | 0.054 |
| 48 | Data-aware SVD | **0.705** | **0.481** |
| 384 | Magnitude | 0.514 | 0.193 |
| 384 | Bias-aware | 0.536 | 0.188 |
| 384 | Data-aware SVD | **0.713** | **0.508** |

**Verdict: FAILED.** Weight norms are a 3× worse predictor of functional importance than data-aware SVD. Many high-norm neurons are functionally redundant; many low-norm neurons carry critical signal. Only observing actual activations reveals which directions matter.

The hypothesis that weight-intrinsic ranking would generalize better is technically true (train ≈ test cos_sim), but irrelevant when the quality ceiling is 0.51 vs 0.71.

### Fix #2: Activation-Norm Confidence Signal

**Hypothesis:** The norm of the k-dim intermediate activation (`||h_k||₂`) is already computed as a byproduct of the approximation. It should correlate with approximation error, providing a free DRAM-free confidence signal.

**Method:** For each layer, measure `corr(||h_k||₂, relative_error)` on test data.

**Result (k=192, data-aware SVD):**

| Layer | Conf-Error Corr | Direction |
|---|---|---|
| 0 | -0.51 | NEG (high norm → low error) |
| 1 | -0.68 | NEG |
| 2 | -0.89 | NEG (strongest signal) |
| 3 | -0.80 | NEG |
| 4 | +0.07 | ≈0 |
| 5 | -0.05 | ≈0 |

**Key finding:** The correlation is real and strong (|r| = 0.5-0.9 on layers 0-3), but **consistently negative**. High activation norm means the token projects strongly into the learned subspace → the approximation captures it well → low error. Low activation norm means the token lives mostly outside the subspace → high error.

**v1.0 bug:** The v1.0 code used `conf > threshold → skip` (fall back to full). With negative correlation, this skipped the BEST tokens and kept the worst. **The direction was inverted.** Fix: direction-aware thresholding (skip when `conf ≥ threshold` for negative correlation layers).

**Impact after direction fix:**

| Config | Skip rate | BW savings | R | KL |
|---|---|---|---|---|
| v1.0 direction (buggy) | 26% | 28% | 1.39 | 0.019 |
| v1.1 direction-aware, all layers | 50% | 47% | 1.90 | 0.60 |

The direction fix **doubles** the skip rate, but KL jumps from 0.019 to 0.60 because we're now approximating ALL layers including the bad ones. The confidence signal can route tokens but cannot fix fundamentally bad layers.

### Fix #3: Layer-Selective Approximation

**Hypothesis:** Only approximate layers where test quality is high (>0.85 cos_sim).

**Result:** Only **2 of 6 layers** (4, 5) pass the threshold. The other 4 layers have test cos_sim 0.48-0.79 — too unreliable.

**Impact:** Layer-selective gives 33% skip rate, 31% BW savings, but KL=0.54. Adding direction-aware confidence doesn't help because the good layers (4, 5) have near-zero correlation (|r| < 0.1) — the confidence signal only works on the bad layers we're not supposed to approximate.

---

## v1.1 End-to-End Results

### Best operating points (distilgpt2, k=192)

| Config | KL | Top-1 | Skip | BW savings | R | Verdict |
|---|---|---|---|---|---|---|
| **v1.0 conservative** | **0.019** | **100%** | **26%** | **28%** | **1.39** | **Best quality** |
| v1.1 all+conf (50th pctile) | 0.55 | 80% | 45% | 43% | 1.75 | KL too high |
| v1.1 all+conf (25th pctile) | 0.61 | 70% | 55% | 51% | 2.05 | KL way too high |
| v1.1 selective (layers 4,5) | 0.54 | 80% | 33% | 31% | 1.46 | KL too high |

### Why v1.0's KL is so much lower

v1.0 used a **fixed conservative threshold** that only skipped the most confident tokens (26% skip rate). v1.1 with direction-aware confidence pushes skip rate to 50% by being less conservative, but the extra 24% of tokens include many from the unreliable middle layers, tanking quality.

The fundamental tension: **the confidence signal works best on the worst layers (where you shouldn't approximate at all), and barely works on the good layers (where you want to approximate aggressively).**

---

## Root Cause Analysis

The three fixes addressed symptoms, not the disease. The disease:

**MLP output subspaces are input-distribution-specific.** The SVD of MLP outputs captures "which output directions vary on THIS data," not "which directions the weights structurally support." When test data explores different directions, the approximation fails.

Evidence:
- Layer 1: train cos_sim 0.985, test 0.508 — nearly half the variance is in unseen directions
- Layer 5: train cos_sim 0.9999, test 0.941 — almost no gap (this layer's output subspace is nearly universal)
- Weight-intrinsic methods (which ARE distribution-independent) achieve only 0.51 cos_sim — the weights themselves don't have a clean low-rank output structure

This means the approach is **fundamentally limited by what the calibration data covers.** More calibration data would help, but the relationship between data coverage and subspace coverage is unknown.

---

## Stop-Loss Assessment (early trigger)

**Kill date:** 2026-09-13

Original criteria:
1. ❌ Generalization gap closes (test cos_sim > 0.95 on all layers) — **not met**, gap unchanged
2. ⚠️ Nonlinear error predictor achieves corr > 0.7 — **activation-norm achieves |corr| = 0.5-0.9 on bad layers**, but direction is negative and it doesn't help on good layers
3. ❌ Scale to 7B+ at >40% BW savings, KL < 0.05 — **not tested**

**Assessment:** Criteria #2 is partially met (strong signal exists) but doesn't translate to end-to-end improvement because the signal is strongest where you least need it. The approach has **plateaued at ~28% BW savings with acceptable quality.** Further work would require a fundamentally different subspace selection method (e.g., per-token adaptive rank via routing, or training-time structural sparsity).

**Recommendation:** Archive as v1.1. The R-factor improvement (1.19-1.39) is real but marginal over quantization (R=1.0). The implementation complexity (two-stage pipeline, calibration, threshold tuning) is not justified for 16-28% savings. If revisited, focus on **training-time** low-rank regularization rather than **inference-time** approximation.

---

## Code

| File | Description |
|---|---|
| `measure_svd_rank.py` | Kill gate: SVD rank of MLP weight products |
| `build_approximation.py` | Rank selection + quality measurement |
| `projection_first.py` | v1.0 full pipeline (numpy inference + evaluation) |
| `v11_comparison.py` | v1.1 systematic comparison of 3 approaches |
| `v11_fixed.py` | v1.1 direction-aware confidence + layer-selective |
| `results/` | JSON from all runs |

---

## Citation

```
@misc{projection-first-2026,
  title={Projection First: Two-Stage Low-Rank MLP Acceleration for Bandwidth-Bound LLM Inference},
  author={Duane Jaspers},
  year={2026},
  url={https://github.com/DuaneJaspers/projection-first},
  note={Version 1.1.0; CC-BY-4.0}
}
```
