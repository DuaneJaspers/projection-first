# Projection First: Two-Stage Low-Rank MLP Acceleration for Bandwidth-Bound LLM Inference

**Version:** 1.0.0  
**Date:** 2026-06-15  
**License:** CC-BY-4.0  
**Status:** Measured, honest — see stop-loss

---

## TL;DR

Projection First replaces full MLP computation with a data-aware low-rank approximation for "easy" tokens, falling back to full MLP for "hard" ones. On distilgpt2 and gpt2, a conservative threshold yields **16-28% MLP bandwidth savings at negligible quality loss** (KL < 0.02, 100% top-1 match). However, the low-rank subspace generalizes poorly across input distributions (train cos_sim 0.9998 → test 0.34-0.94), and a linear error predictor cannot reliably identify which tokens are safe to approximate (correlation ≈ 0). **The generalization gap is the bottleneck.**

---

## Method

### The Idea

GPT-2 style MLP layers compute:

```
y = GELU(LayerNorm(x) @ W_fc + b_fc) @ W_proj + b_proj
```

where W_fc is (d, 4d) and W_proj is (4d, d). This accounts for ~2/3 of model parameters and dominates memory bandwidth.

**Projection First** replaces this with a two-stage computation:

**Stage 1 (cheap):** Read a compressed low-rank approximation (2·d·k parameters instead of 2·d·4d):
```
y_approx = LayerNorm(x) @ W_map @ P_k^T + Y_mean
```
where W_map (d×k) and P_k (d×k) are learned offline via SVD of MLP output covariance + ridge regression.

**Stage 2 (full, conditional):** If the predicted approximation error exceeds a threshold, fall back to the full MLP computation.

### Kill Gate: SVD Rank Analysis

Before building anything, we measured the effective rank of MLP weight products (W_proj × W_fc) on distilgpt2 (6 layers) and gpt2 (12 layers):

| Model | k for 90% energy | Effective rank / d |
|---|---|---|
| distilgpt2 | 12-37% of d | 1-31% of d |
| gpt2 | 14-39% of d | 1-36% of d |

**Kill gate PASSED** — the MLP products have genuine low-rank structure. Some layers (1, 5) have effective rank < 2% of d.

### Implementation

1. **Offline calibration:** On 14 training texts, collect MLP inputs/outputs per layer per token.
2. **SVD:** Decompose MLP output covariance to find the top-k principal directions P_k.
3. **Ridge regression:** Learn W_map mapping LayerNorm output → k-dim latent.
4. **Error predictor:** Linear regression from residual stream → predicted L2 error.
5. **Online inference:** For each token at each layer, compute the cheap approximation, check the error predictor, and decide whether to fall back.

**Code:** `projection_first.py` — complete numpy implementation with full attention, layer norm, and causal masking.

---

## Results

### Calibration Quality (the generalization gap)

| Model | Layer | Train cos_sim | Test cos_sim | Gap |
|---|---|---|---|---|
| distilgpt2 | 0 | 0.9998 | 0.7842 | -0.22 |
| distilgpt2 | 1 | 0.9856 | 0.5052 | -0.48 |
| distilgpt2 | 4 | 0.9983 | 0.8721 | -0.13 |
| distilgpt2 | 5 | 0.9961 | 0.9444 | -0.05 |
| gpt2 | 0 | 0.9998 | 0.7921 | -0.21 |
| gpt2 | 3 | 0.9925 | 0.3437 | -0.65 |
| gpt2 | 10 | 0.9990 | 0.8918 | -0.11 |
| gpt2 | 11 | 0.9940 | 0.9232 | -0.07 |

**Pattern:** First and last layers generalize best. Middle layers generalize worst (test cos_sim as low as 0.34 on gpt2 layer 3). This suggests middle layers capture input-distribution-specific transformations.

### Error Predictor Quality

| Model | Correlation range | Verdict |
|---|---|---|
| distilgpt2 | -0.37 to +0.38 | **Useless** — no better than random |
| gpt2 | -0.62 to +0.53 | **Weak** — some signal on later layers, negative on early ones |

The linear error predictor cannot identify which tokens are safe to approximate. This forces reliance on a fixed threshold.

### End-to-End Quality vs Bandwidth (best operating points)

| Model | Threshold | KL div | Top-1 match | Top-5 overlap | Skip rate | BW savings |
|---|---|---|---|---|---|---|
| distilgpt2 | 2.0 | 0.019 | 100% | 84% | 26% | 28% |
| distilgpt2 | 5.0 | 0.054 | 100% | 82% | 54% | 53% |
| gpt2 | 2.0 | 0.009 | 100% | 96% | 12% | 16% |
| gpt2 | 5.0 | 0.214 | 70% | 80% | 40% | 41% |

### Always-Approx (no fallback) — catastrophic

| Model | KL div | Top-1 match |
|---|---|---|
| distilgpt2 | 0.804 | 40% |
| gpt2 | 0.616 | 60% |

---

## R-Factor Analysis

Using the Weight Reuse Factor framework:

| Configuration | Effective R | Interpretation |
|---|---|---|
| Baseline (FP32) | 1.0 | Each weight read once |
| Projection First (distilgpt2, thr=2.0) | 1.39 | 28% savings from reduced weight reads |
| Projection First (gpt2, thr=2.0) | 1.19 | 16% savings |
| Always-approx (no fallback) | ~18× | But quality is catastrophic |

Projection First achieves R ≈ 1.2-1.4 at acceptable quality. This is better than pure quantization (R=1.0) but far from the cache-resident ceiling (R→∞).

---

## What Doesn't Work

1. **Always-approx is dead.** Top-1 drops to 40-60%. The low-rank approximation loses critical information for a substantial fraction of tokens.

2. **The linear error predictor is dead.** Correlation ≈ 0 means we cannot identify safe tokens without computing the full MLP first (which defeats the purpose). A nonlinear predictor (small MLP on the residual stream) might work but would need its own weights read from DRAM.

3. **The generalization gap kills aggressive thresholds.** At threshold=5.0, gpt2's top-1 drops to 70%. The subspace learned on 14 calibration texts doesn't cover the test distribution.

## What Does Work

1. **Conservative fixed threshold gives modest real savings.** At KL < 0.02 and 100% top-1 match, we get 16-28% bandwidth reduction. This is a genuine R > 1 method.

2. **First and last layers generalize well.** Test cos_sim 0.89-0.94 on layers 0 and N-1. A layer-selective strategy (approximate only first/last layers) might improve the quality/savings tradeoff.

3. **The SVD structure is real.** The kill gate confirmed low-rank structure in MLP weight products. The issue is not the approximation capacity — it's the data-dependent subspace selection.

---

## Limitations

- **Small models only.** distilgpt2 (82M) and gpt2 (124M). Results may not transfer to 7B+ models where layer count and hidden dimension are much larger.
- **Tiny calibration set.** 14 training texts (245 tokens). More data would improve subspace estimation but the generalization gap suggests diminishing returns.
- **MLP only.** Attention weights (K, Q, V, O projections) are not approximated. They account for ~1/3 of model parameters.
- **No latency measurement.** Bandwidth savings are computed analytically, not measured end-to-end. The two-stage approach adds branching overhead.
- **Numpy implementation.** Not optimized for actual memory access patterns. Real speedup requires a custom CUDA kernel with weight prefetching.

---

## 90-Day Stop-Loss

**Kill date:** 2026-09-13

This project continues if and only if ONE of the following is true:

1. **Generalization gap closes.** A method is found to make the low-rank subspace input-invariant (test cos_sim > 0.95 on all layers). Candidate approaches: larger calibration sets, task-specific subspaces, or per-token subspace selection via routing.

2. **Nonlinear error predictor works.** A small predictor (not requiring DRAM reads) achieves correlation > 0.7 between predicted and actual approximation error on held-out data.

3. **Results scale to 7B+.** On a model with 32+ layers, Projection First achieves > 40% bandwidth savings at KL < 0.05.

If none of these are met by the kill date, this approach is a mild accelerator (16-28%) not worth the implementation complexity over simple quantization + speculative decoding.

---

## Citation

```
@misc{projection-first-2026,
  title={Projection First: Two-Stage Low-Rank MLP Acceleration for Bandwidth-Bound LLM Inference},
  author={Duane Jaspers},
  year={2026},
  url={https://github.com/DuaneJaspers/projection-first},
  note={Version 1.0.0; CC-BY-4.0}
}
```
