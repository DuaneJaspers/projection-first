#!/usr/bin/env python3
"""
Projection First: Two-Stage Layer Computation
==============================================
Step 1: Build data-aware low-rank MLP approximation.
        For each MLP layer, learn A (d×k) and B (k×d) such that
        A @ B ≈ MLP(x) on calibration data.
        
Step 2: Measure per-token approximation quality.
        For each token, compute ||MLP(x) - approx(x)|| / ||MLP(x)||
        This tells us the relative error and whether the cheap path is viable.

The low-rank approximation uses SVD of the MLP output covariance matrix,
which is DATA-AWARE (captures the actual input distribution, not just
the weight matrix structure).
"""

import numpy as np
import torch
import json
import warnings
warnings.filterwarnings("ignore")


def gelu(x):
    """GELU activation (approximate, matching GPT-2)."""
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))


def extract_mlp_weights(model):
    """Extract MLP weights from each layer of a GPT-2 style model."""
    layers = []
    named_params = dict(model.named_parameters())
    
    # Find transformer layers
    layer_params = {}
    for name, param in named_params.items():
        parts = name.split('.')
        for i, p in enumerate(parts):
            if p == 'h' and i+1 < len(parts) and parts[i+1].isdigit():
                layer_idx = int(parts[i+1])
                remainder = '.'.join(parts[i+2:])
                if layer_idx not in layer_params:
                    layer_params[layer_idx] = {}
                layer_params[layer_idx][remainder] = param.detach().numpy()
                break
    
    for idx in sorted(layer_params.keys()):
        params = layer_params[idx]
        # GPT-2 Conv1D: weight stored as (in, out), applied as x @ W + b
        W_fc = params.get('mlp.c_fc.weight')    # (d, 4d)
        b_fc = params.get('mlp.c_fc.bias')      # (4d,)
        W_proj = params.get('mlp.c_proj.weight') # (4d, d)
        b_proj = params.get('mlp.c_proj.bias')   # (d,)
        ln_2_w = params.get('ln_2.weight')       # (d,)
        ln_2_b = params.get('ln_2.bias')         # (d,)
        
        if W_fc is not None and W_proj is not None:
            layers.append({
                'idx': idx,
                'W_fc': W_fc,
                'b_fc': b_fc if b_fc is not None else np.zeros(W_fc.shape[1]),
                'W_proj': W_proj,
                'b_proj': b_proj if b_proj is not None else np.zeros(W_proj.shape[1]),
                'ln_2_w': ln_2_w if ln_2_w is not None else np.ones(W_fc.shape[0]),
                'ln_2_b': ln_2_b if ln_2_b is not None else np.zeros(W_fc.shape[0]),
            })
    
    return layers


def layer_norm(x, weight, bias, eps=1e-5):
    """Apply layer normalization."""
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * weight + bias


def compute_mlp(x, layer):
    """Full MLP computation: LayerNorm → c_fc → GELU → c_proj."""
    h = layer_norm(x, layer['ln_2_w'], layer['ln_2_b'])
    h_fc = h @ layer['W_fc'] + layer['b_fc']   # (d,) @ (d, 4d) → (4d,)
    h_act = gelu(h_fc)                          # (4d,)
    y = h_act @ layer['W_proj'] + layer['b_proj']  # (4d,) @ (4d, d) → (d,)
    return y, h, h_act  # return intermediate values


def build_low_rank_approx(model_name, texts, k_values=None):
    """
    Build data-aware low-rank MLP approximation.
    
    For each layer:
    1. Collect MLP outputs on calibration data
    2. Compute output covariance: C = Σ (y - mean_y)(y - mean_y)^T
    3. SVD of C gives principal directions
    4. Project onto top-k: y_approx = P_k @ P_k^T @ (y - mean_y) + mean_y
    
    For a PARAMETRIC approximation (doesn't need full MLP at inference):
    5. Learn A (d×k), B (k×d) such that x @ A @ B ≈ MLP(x)
       via least squares on calibration data
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    print(f"Loading {model_name}...")
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    layers = extract_mlp_weights(model)
    n_layers = len(layers)
    d = layers[0]['W_fc'].shape[0]
    d_intermediate = layers[0]['W_fc'].shape[1]
    
    if k_values is None:
        # Test multiple ranks
        k_values = [d // 16, d // 8, d // 4, d // 2]
    
    print(f"Model: {n_layers} layers, d={d}, d_intermediate={d_intermediate}")
    print(f"Testing ranks: {k_values} ({[f'{k/d:.0%}' for k in k_values]})")
    
    # Collect MLP inputs and outputs on calibration data
    all_mlp_inputs = {l['idx']: [] for l in layers}   # LayerNorm outputs (what goes into c_fc)
    all_mlp_outputs = {l['idx']: [] for l in layers}  # Full MLP outputs
    all_residual_inputs = {l['idx']: [] for l in layers}  # Pre-LayerNorm (residual stream)
    
    print(f"Collecting MLP activations on {len(texts)} calibration texts...")
    with torch.no_grad():
        for text in texts:
            inputs = tokenizer(text, return_tensors="pt")
            input_ids = inputs["input_ids"]
            
            # Get hidden states after each layer
            outputs = model(input_ids, output_hidden_states=True)
            hidden_states = outputs.hidden_states  # n_layers+1 tensors
            
            seq_len = input_ids.shape[1]
            for t in range(seq_len):
                for l_idx, layer in enumerate(layers):
                    # Input to this layer is hidden_states[l_idx]
                    x_residual = hidden_states[l_idx][0, t].numpy()
                    x_ln = layer_norm(x_residual, layer['ln_2_w'], layer['ln_2_b'])
                    y_full, h, h_act = compute_mlp(x_residual, layer)
                    
                    all_residual_inputs[layer['idx']].append(x_residual)
                    all_mlp_inputs[layer['idx']].append(x_ln)
                    all_mlp_outputs[layer['idx']].append(y_full)
    
    # For each layer, build the low-rank approximation
    results = {}
    
    for layer in layers:
        idx = layer['idx']
        X = np.array(all_mlp_inputs[idx])       # [N, d] — LayerNorm outputs
        Y = np.array(all_mlp_outputs[idx])       # [N, d] — MLP outputs
        X_res = np.array(all_residual_inputs[idx])  # [N, d] — residual stream
        N = X.shape[0]
        
        print(f"\n{'='*60}")
        print(f"Layer {idx}: {N} samples, d={d}")
        print(f"{'='*60}")
        
        layer_results = {'idx': idx, 'N': N, 'k_results': {}}
        
        # Method 1: Direct least-squares low-rank approximation
        # Find A (d×k), B (k×d) such that X @ A @ B ≈ Y
        # But X is the LayerNorm output, and the full MLP is:
        #   Y = gelu(X @ W_fc + b_fc) @ W_proj + b_proj
        # For the PARAMETRIC approximation, we need to approximate from X (LN output)
        # A direct approach: compute Y then SVD Y, then learn the map X → top-k
        
        # SVD of Y to find output principal directions
        Y_centered = Y - Y.mean(axis=0)
        U_y, S_y, Vt_y = np.linalg.svd(Y_centered, full_matrices=False)
        cumulative_energy = np.cumsum(S_y**2) / (S_y**2).sum()
        
        # Find k for various energy thresholds
        for threshold in [0.5, 0.8, 0.9, 0.95]:
            k_thresh = np.searchsorted(cumulative_energy, threshold) + 1
            print(f"  Output SVD: k for {threshold:.0%} energy = {k_thresh} ({k_thresh/d:.0%} of d)")
        
        # For each target rank k, build the approximation
        for k in k_values:
            k = min(k, d - 1)
            
            # Step 1: Find top-k output directions
            P_k = Vt_y[:k].T  # [d, k] — top-k right singular vectors of Y
            
            # Step 2: Project outputs onto top-k
            Y_proj = Y_centered @ P_k @ P_k.T + Y.mean(axis=0)  # [N, d]
            
            # Step 3: Learn the map from X to the k-dim subspace
            # We want W_map (d × k) such that X @ W_map ≈ (Y_centered @ P_k)
            Y_latent = Y_centered @ P_k  # [N, k]
            # Ridge regression: W_map = (X^T X + λI)^-1 X^T Y_latent
            lam = 1.0
            XtX = X.T @ X + lam * np.eye(d)
            XtY = X.T @ Y_latent
            W_map = np.linalg.solve(XtX, XtY)  # [d, k]
            
            # The cheap path: X @ W_map → [N, k], then @ P_k.T → [N, d]
            Y_approx = X @ W_map @ P_k.T + Y.mean(axis=0)  # [N, d]
            
            # Step 4: Measure per-token quality
            errors = np.linalg.norm(Y - Y_approx, axis=1)
            true_norms = np.linalg.norm(Y, axis=1)
            relative_errors = errors / (true_norms + 1e-8)
            
            # Also measure cosine similarity
            cos_sims = np.array([
                np.dot(Y[i], Y_approx[i]) / (np.linalg.norm(Y[i]) * np.linalg.norm(Y_approx[i]) + 1e-8)
                for i in range(N)
            ])
            
            # Weight sizes
            full_bytes = d * d_intermediate * 4 * 2  # W_fc + W_proj, FP32
            approx_bytes = (d * k + k + k * d) * 4   # W_map + P_k, FP32
            compression = full_bytes / approx_bytes
            
            k_result = {
                'k': k,
                'k_pct_d': k / d,
                'mean_rel_error': float(np.mean(relative_errors)),
                'median_rel_error': float(np.median(relative_errors)),
                'p90_rel_error': float(np.percentile(relative_errors, 90)),
                'mean_cos_sim': float(np.mean(cos_sims)),
                'median_cos_sim': float(np.median(cos_sims)),
                'p10_cos_sim': float(np.percentile(cos_sims, 10)),  # worst 10%
                'full_bytes': full_bytes,
                'approx_bytes': approx_bytes,
                'compression_ratio': compression,
                # Distribution of errors
                'tokens_below_5pct_error': float(np.mean(relative_errors < 0.05)),
                'tokens_below_10pct_error': float(np.mean(relative_errors < 0.10)),
                'tokens_below_20pct_error': float(np.mean(relative_errors < 0.20)),
                'cos_sim_above_099': float(np.mean(cos_sims > 0.99)),
                'cos_sim_above_095': float(np.mean(cos_sims > 0.95)),
                'cos_sim_above_090': float(np.mean(cos_sims > 0.90)),
            }
            
            layer_results['k_results'][str(k)] = k_result
            
            print(f"\n  Rank k={k} ({k/d:.0%} of d):")
            print(f"    Compression: {compression:.1f}× ({full_bytes/1e6:.1f}MB → {approx_bytes/1e6:.1f}MB)")
            print(f"    Mean relative error: {k_result['mean_rel_error']:.1%}")
            print(f"    Median relative error: {k_result['median_rel_error']:.1%}")
            print(f"    P90 relative error: {k_result['p90_rel_error']:.1%}")
            print(f"    Mean cosine sim: {k_result['mean_cos_sim']:.4f}")
            print(f"    P10 cosine sim: {k_result['p10_cos_sim']:.4f}")
            print(f"    Tokens with cos_sim > 0.99: {k_result['cos_sim_above_099']:.0%}")
            print(f"    Tokens with cos_sim > 0.95: {k_result['cos_sim_above_095']:.0%}")
            print(f"    Tokens with cos_sim > 0.90: {k_result['cos_sim_above_090']:.0%}")
        
        results[str(idx)] = layer_results
    
    return results, d, n_layers


if __name__ == "__main__":
    texts = [
        "The quick brown fox jumps over the lazy dog and runs through",
        "In machine learning, a neural network consists of layers of neurons",
        "def fibonacci(n): return n if n < 2 else fibonacci(n-1) + fibonacci",
        "The capital of France is Paris and the capital of Japan is Tokyo",
        "Once upon a time in a galaxy far far away there lived a",
        "The weather today is sunny with a chance of rain in the",
        "She opened the door and saw a beautiful garden filled with",
        "To be or not to be that is the question whether tis nobler",
        "The square root of 144 is 12 and the square root of 169 is",
        "Artificial intelligence will transform the future of work and society",
        "Quantum mechanics describes the behavior of particles at the atomic",
        "The stock market crashed in 1929 leading to the Great Depression",
        "Photosynthesis converts sunlight into chemical energy through a",
        "The Roman Empire fell in 476 AD after centuries of decline",
        "In distributed systems, the CAP theorem states that you can only",
        "The chemical formula for water is H2O and for carbon dioxide is",
        "Machine learning models can be classified into supervised and",
        "The Great Wall of China stretches for thousands of kilometers",
        "Climate change is caused by the accumulation of greenhouse gases",
        "The human brain contains approximately 86 billion neurons",
    ]
    
    import sys
    model_name = sys.argv[1] if len(sys.argv) > 1 else "distilgpt2"
    
    results, d, n_layers = build_low_rank_approx(model_name, texts)
    
    # Save
    outpath = f"results/lowrank_approx_{model_name.replace('/', '_')}.json"
    import os
    os.makedirs("results", exist_ok=True)
    with open(outpath, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {outpath}")
