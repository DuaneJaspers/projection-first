# Unexplored Directions — Projection First / Bandwidth-Bound Inference

**Date:** 2026-06-15  
**Status:** Viability testing in progress

---

## Direction A: Random Projection for Middle Layers

**Hypothesis:** middle layers do feature extraction (input-specific), so data-aware methods don't generalize. Random projections preserve distances (Johnson-Lindenstrauss lemma) and are data-independent → no generalization gap by construction.

**Method:**
- For middle layers, project intermediate activation to random k-dim subspace
- `y = GELU(x @ W_fc @ R + b_fc @ R) @ W_proj @ R^T`
- Different from magnitude-based (selects neurons) — this *combines* all neurons into lower-dim space

**Kill gate:** cos_sim > 0.90 on test data for middle layers at k = d/4

**Status:** ✗ FAILED — cos_sim near 0 or negative across all layers. Random projections don't preserve the nonlinear MLP transformation (GELU). Johnson-Lindenstrauss preserves distances, not functions.

---

## Direction B: Token-Level Early Exit

**Hypothesis:** easy tokens (common words, simple syntax) don't need all layers.

**Method:**
- For each token, decide how many layers it needs
- Easy tokens exit after layer 2-3; hard tokens go through all layers
- Different from Projection First: we're not approximating, we're skipping

**Kill gate:** >30% layer skip rate at KL < 0.05

**Status:** ✗ FAILED — KL > 6 at all skip rates. Even 33% skip rate (exit at layer 4) gives top-1=40%, KL=6.24. Fixed-layer exit is too crude; all tokens exit at same layer regardless of difficulty.

---

## Direction C: Weight Indexing

**Hypothesis:** databases use indexes to avoid reading all data. Can we build an "index" for LLM weights?

**Method:**
- Build a lightweight index (small neural net or hash) that predicts which weights are needed for a given input
- Read only predicted weights, skip the rest
- Index overhead must be <10% of weight read savings

**Kill gate:** index accuracy >80% with net BW savings >20% AND KL < 0.05

**Status:** ✗ FAILED — index overhead dominates.

Index quality (per-token neuron selection) is amazing: 95-99% accuracy. But end-to-end quality is terrible:

| k_frac | m_frac | KL | Top-1 | BW sav |
|--------|--------|------|-------|--------|
| 12% | 25% | 0.58 | 20% | 43.8% |
| 12% | 50% | 0.26 | 20% | 18.8% |
| 12% | 75% | 0.08 | 80% | -6.2% |
| 12% | 100% | 0.006 | 80% | -31.2% |

The index (W_pred + sig) costs 31% of full weight bytes. To get 20% net savings, we'd need to skip 51% of neurons — but at m=50%, KL=0.26 (catastrophic). The per-token accuracy metric is misleading; it doesn't account for cumulative error or index overhead.

---

## Direction D: Batch-Aware Weight Prefetching

**Hypothesis:** increase tokens processed per byte read (not reduce bytes per token).

**Method:**
- For a batch of tokens, predict which weights will be needed
- Prefetch weights into cache before they're needed
- Overlap weight reads with compute
- Doesn't reduce bytes, but hides latency

**Kill gate:** >20% latency reduction with no quality loss

**Status:** Not tested

---

## Direction E: Dynamic Layer Expression

**Hypothesis:** cells don't express all genes for every function. For each input, "express" only the layers that are needed.

**Method:**
- Easy inputs (simple sentences) use 3 layers; hard inputs (complex reasoning) use all 6
- Different from early exit (token-level) — this is *input-level*

**Kill gate:** >40% layer skip rate at input level with quality preservation

**Status:** Not tested

---

## Direction F: Layer-Type-Specific Hybrid

**Hypothesis:** combine anomaly insight (middle layers ≠ first/last) with constraint removal (skip vs. approximate).

**Method:**
- First/last layers: data-aware SVD (they generalize)
- Middle layers: random projection (data-independent, no gap)
- Very hard middle layers: skip entirely (early exit)

**Kill gate:** >40% BW savings with KL < 0.05

**Status:** Depends on Direction A viability

---

## Lessons from Previous Experiments

1. **Post-hoc approximation of dense weights is fundamentally limited.** Generalization gap is structural.
2. **Data-aware methods are accurate but don't generalize.** Subspace is tied to calibration data.
3. **Data-independent methods generalize but are too lossy.** Weight norms don't predict functional importance.
4. **Middle layers are the problem.** First/last generalize; middle don't.
5. **Confidence signal exists but works on wrong layers.** Strong on bad layers, weak on good ones.

---

## Meta-Lesson

Inference-time tricks on dense weights hit a ceiling. Need either:
1. Training-time methods (avoid gap by design)
2. Different axes (attention, KV-cache, etc.)
3. Exploit inherent structure (sparsity, randomness, etc.)
