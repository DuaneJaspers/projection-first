# Projection First

*Two-stage low-rank MLP acceleration for bandwidth-bound LLM inference.*

**Version:** 1.1.0 | **License:** CC-BY-4.0 (paper) + MIT (code) | **Date:** 2026-06-15

---

## What is this?

A method to reduce memory bandwidth during LLM inference by approximating MLP layers with low-rank projections, falling back to full computation only when needed.

**Status: v1.1 — plateaued.** Three targeted fixes tested against v1.0's bottlenecks. One fix (direction-aware confidence) revealed a real signal that v1.0 had inverted, but none of the three closes the fundamental generalization gap. Best quality-preserving result: **28% MLP bandwidth savings at KL < 0.02** (v1.0). Stop-loss triggered early.

## Results

| Config | KL | Top-1 | BW savings | R-factor |
|---|---|---|---|---|
| **v1.0 conservative** (best quality) | **0.019** | **100%** | **28%** | **1.39** |
| v1.1 direction-aware (highest savings) | 0.60 | 80% | 47% | 1.90 |

The tension: high savings require approximating unreliable middle layers (KL explodes); high quality requires conservative thresholds (savings plateau at ~28%).

## What v1.1 tested

| Fix | Hypothesis | Verdict |
|---|---|---|
| Weight-intrinsic pruning | Data-independent → no gap | **FAILED** — 3× worse than data-aware |
| Activation-norm confidence | Free error signal | **REAL** (|r|=0.5-0.9) but direction was inverted in v1.0; fixed |
| Layer-selective | Only approximate good layers | **LIMITED** — only 2/6 layers qualify |

## Root cause

MLP output subspaces are input-distribution-specific. The SVD captures what varies on calibration data, not what the weights structurally support. Test data explores unseen directions → approximation fails. Weight-intrinsic methods avoid this but are too lossy.

## Recommendation

Archive. R-factor improvement (1.2-1.4) is real but marginal over quantization. If revisited, focus on **training-time** low-rank regularization, not inference-time approximation.

## Kill date

2026-09-13. If no breakthrough on the generalization gap by then, this is a footnote.

## Files

- `PROJECTION_FIRST.md` — full position paper with all data
- `projection_first.py` — v1.0 pipeline
- `v11_comparison.py` / `v11_fixed.py` — v1.1 experiments
- `measure_svd_rank.py` — kill gate SVD analysis
- `results/` — JSON from all runs
