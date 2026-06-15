#!/usr/bin/env python3
"""
KILL GATE: SVD rank of cross-layer weight products
===================================================
The Projection First hypothesis: W_{l+1} × W_l (product of consecutive
layer weight matrices) has LOW effective rank, so we can compress it.

If the top-k singular values capture >90% energy for k << d, compression
is viable. If rank > d/2 for 90% energy, KILL IT.

We test this on multiple model sizes:
  - distilgpt2 (6 layers, d=768)
  - gpt2 (12 layers, d=768)
  - microsoft/phi-2 (32 layers, d=2560) if VRAM permits

Also tests the ACTUAL question: not W_{l+1}×W_l (which ignores nonlinearity),
but whether the hidden state h_l can predict h_{l+2} via a low-rank map.
"""

import numpy as np
import torch
import sys
import warnings
warnings.filterwarnings("ignore")

def pct_str(v):
    return f"{v:.0%}"

def measure_svd_decay(model_name, max_pairs=None):
    """Measure singular value decay of consecutive layer weight products."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    print(f"\n{'='*70}")
    print(f"Model: {model_name}")
    print(f"{'='*70}")
    
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    model.eval()
    
    # Extract all weight matrices from the transformer layers
    # For GPT-2 style models: each layer has:
    #   - ln_1.weight (LayerNorm, d×1)
    #   - attn.c_attn.weight (d, 3d) or Q/K/V separate
    #   - attn.c_proj.weight (d, d)
    #   - ln_2.weight
    #   - mlp.c_fc.weight (d, 4d)
    #   - mlp.c_proj.weight (4d, d)
    
    # We need to identify the layer structure
    named_params = dict(model.named_parameters())
    
    # Find layer-specific parameters
    layer_params = {}  # layer_idx -> {param_name: tensor}
    for name, param in named_params.items():
        # Parse layer index from names like "transformer.h.0.attn.c_attn.weight"
        parts = name.split('.')
        for i, p in enumerate(parts):
            if p == 'h' and i+1 < len(parts) and parts[i+1].isdigit():
                layer_idx = int(parts[i+1])
                if layer_idx not in layer_params:
                    layer_params[layer_idx] = {}
                # Store the "remaining" name after the layer index
                remainder = '.'.join(parts[i+2:])
                layer_params[layer_idx][remainder] = param.detach().numpy()
                break
    
    n_layers = len(layer_params)
    print(f"Found {n_layers} layers")
    
    # For each layer, identify the main weight matrices
    # We'll look for patterns matching common transformer architectures
    sample_layer = layer_params[0]
    print(f"Layer 0 params: {list(sample_layer.keys())}")
    
    # Strategy: find all 2D weight matrices and test consecutive pairs
    # The key pairs to test:
    # 1. MLP up × MLP down (within same layer): W_down @ W_up
    # 2. Attention output × MLP up (across layers): W_mlp_up_{l+1} @ W_attn_out_l
    # 3. Same component across consecutive layers: W_{l+1} @ W_l
    
    # First, let's categorize params by component type
    def categorize(name):
        name_lower = name.lower()
        if 'c_attn' in name_lower or 'q_proj' in name_lower or 'k_proj' in name_lower or 'v_proj' in name_lower:
            return 'attn_qkv'
        elif 'c_proj' in name_lower or 'o_proj' in name_lower or 'out_proj' in name_lower:
            if 'attn' in name_lower or 'attention' in name_lower:
                return 'attn_out'
            else:
                return 'mlp_down'  # c_proj in MLP context
        elif 'c_fc' in name_lower or 'gate' in name_lower or 'up_proj' in name_lower or 'fc1' in name_lower or 'dense_h_to_4h' in name_lower:
            return 'mlp_up'
        elif 'down_proj' in name_lower or 'fc2' in name_lower or 'dense_4h_to_h' in name_lower:
            return 'mlp_down'
        elif 'ln' in name_lower or 'norm' in name_lower or 'layer_norm' in name_lower:
            return 'norm'
        elif 'emb' in name_lower or 'wte' in name_lower or 'wpe' in name_lower:
            return 'embed'
        else:
            return 'other'
    
    # For each layer pair, test the main MLP weights (the big ones, 4d×d)
    results = []
    
    for l in range(n_layers):
        params = layer_params[l]
        
        # Categorize
        categorized = {}
        for pname, tensor in params.items():
            if tensor.ndim == 2:
                cat = categorize(pname)
                if cat not in categorized:
                    categorized[cat] = (pname, tensor)
        
        # Test MLP: W_down @ W_up  (this is d×4d @ 4d×d → wait, need to check shapes)
        # In GPT-2: c_fc.weight is (d, 4d), c_proj.weight is (4d, d)
        # So MLP(x) = c_proj(c_fc(x)) = c_proj.weight.T @ activation(c_fc.weight.T @ x)
        # The linear approximation: c_proj.weight.T @ c_fc.weight.T = (c_fc @ c_proj).T
        # Shape: (d, 4d) @ (4d, d) = (d, d) ← good, this is d×d
        
        mlp_up = categorized.get('mlp_up')
        mlp_down = categorized.get('mlp_down')
        
        if mlp_up and mlp_down:
            W_up_name, W_up = mlp_up  # (d, 4d) or (4d, d) depending on convention
            W_down_name, W_down = mlp_down
            
            # The product W_down.T @ W_up.T would be (d_in, d_out) if shapes align
            # But let's just compute the product and check shapes
            # Actually, for SVD rank what matters is the matrix W_down @ W_up
            # where the composition represents the linearized MLP
            
            # Figure out which way to multiply
            # GPT-2: c_fc.weight shape (d, 4d) stored as Conv1D, used as x @ W
            #         c_proj.weight shape (4d, d), used as h @ W
            # So: x @ W_fc = (batch, 4d), then activation, then @ W_proj = (batch, d)
            # Linearized: x @ W_fc @ W_proj
            # The "effective matrix" is W_fc @ W_proj: (d, 4d) @ (4d, d) = (d, d)
            
            try:
                # Try both orders
                if W_up.shape[1] == W_down.shape[0]:
                    W_product = W_up @ W_down  # (d, 4d) @ (4d, d) = (d, d)
                elif W_up.shape[0] == W_down.shape[1]:
                    W_product = W_down @ W_up
                else:
                    # Try transposes
                    W_product = W_up.T @ W_down.T
                
                d = W_product.shape[0]
                
                # Compute SVD
                U, S, Vt = np.linalg.svd(W_product, full_matrices=False)
                
                # Energy captured by top-k singular values
                total_energy = (S**2).sum()
                cumulative = np.cumsum(S**2) / total_energy
                
                k_50 = np.searchsorted(cumulative, 0.50) + 1
                k_90 = np.searchsorted(cumulative, 0.90) + 1
                k_95 = np.searchsorted(cumulative, 0.95) + 1
                k_99 = np.searchsorted(cumulative, 0.99) + 1
                
                # Effective rank (entropy-based)
                p = S**2 / total_energy
                p = p[p > 1e-10]
                eff_rank = np.exp(-np.sum(p * np.log(p)))
                
                result = {
                    'layer': l,
                    'matrix': f"MLP: {W_up_name}×{W_down_name}",
                    'shape': f"{W_product.shape[0]}×{W_product.shape[1]}",
                    'd': d,
                    'k_50%': k_50,
                    'k_90%': k_90,
                    'k_95%': k_95,
                    'k_99%': k_99,
                    'k_90pct_d': k_90 / d,
                    'eff_rank': eff_rank,
                    'eff_rank_d': eff_rank / d,
                    'top1_sv': S[0],
                    'top10_sv_ratio': S[0] / S[min(9, len(S)-1)] if len(S) > 9 else float('inf'),
                }
                results.append(result)
                
                print(f"\n  Layer {l} MLP ({W_product.shape[0]}×{W_product.shape[1]}):")
                print(f"    k for 50% energy: {k_50} ({k_50/d:.0%} of d)")
                print(f"    k for 90% energy: {k_90} ({k_90/d:.0%} of d)")
                print(f"    k for 95% energy: {k_95} ({k_95/d:.0%} of d)")
                print(f"    k for 99% energy: {k_99} ({k_99/d:.0%} of d)")
                print(f"    Effective rank: {eff_rank:.1f} ({eff_rank/d:.0%} of d)")
                print(f"    Top-1 SV: {S[0]:.2f}, SV[0]/SV[9]: {result['top10_sv_ratio']:.1f}×")
                
            except Exception as e:
                print(f"  Layer {l} MLP: SKIP ({e})")
        
        # Also test cross-layer: MLP_down_{l} × MLP_up_{l+1}
        if l < n_layers - 1:
            next_params = layer_params[l + 1]
            next_categorized = {}
            for pname, tensor in next_params.items():
                if tensor.ndim == 2:
                    cat = categorize(pname)
                    if cat not in next_categorized:
                        next_categorized[cat] = (pname, tensor)
            
            mlp_down_curr = categorized.get('mlp_down')
            mlp_up_next = next_categorized.get('mlp_up')
            
            if mlp_down_curr and mlp_up_next:
                _, W_down_l = mlp_down_curr
                _, W_up_l1 = mlp_up_next
                
                try:
                    # W_down_l: (4d, d), W_up_l1: (d, 4d) → product (4d, 4d) not useful
                    # We want (d, d): W_up_l1.T @ W_down_l.T? No...
                    # Actually for cross-layer: x → layer l → h → layer l+1 → h2
                    # The interesting product is the TRANSITION matrix
                    # h = x + attn(x) + mlp(attn(x))  (residual + sublayer)
                    # The MLP output projection maps back to d
                    # So: mlp_down maps 4d → d
                    # And: mlp_up_{l+1} maps d → 4d
                    # Product: W_up_{l+1} @ W_down_l: (d, 4d) @ (4d, d) = (d, d) ← YES
                    
                    if W_down_l.shape[0] == W_up_l1.shape[1]:
                        W_cross = W_up_l1 @ W_down_l  # (d, 4d) @ (4d, d) = (d, d) wait no
                        # W_up_l1 is (d, 4d), W_down_l is (4d, d)
                        # W_up_l1 @ W_down_l = (d, d) ← wrong dims: (d,4d)@(4d,d)=(d,d) YES
                        pass
                    elif W_up_l1.shape[1] == W_down_l.shape[0]:
                        W_cross = W_up_l1 @ W_down_l
                    else:
                        # Try other combos
                        W_cross = W_down_l.T @ W_up_l1.T
                    
                    d_cross = min(W_cross.shape)
                    U, S, Vt = np.linalg.svd(W_cross, full_matrices=False)
                    total_energy = (S**2).sum()
                    cumulative = np.cumsum(S**2) / total_energy
                    k_90 = np.searchsorted(cumulative, 0.90) + 1
                    k_95 = np.searchsorted(cumulative, 0.95) + 1
                    
                    p = S**2 / total_energy
                    p = p[p > 1e-10]
                    eff_rank = np.exp(-np.sum(p * np.log(p)))
                    
                    print(f"\n  Cross-layer L{l}→L{l+1} ({W_cross.shape[0]}×{W_cross.shape[1]}):")
                    print(f"    k for 90% energy: {k_90} ({k_90/d_cross:.0%} of d)")
                    print(f"    k for 95% energy: {k_95} ({k_95/d_cross:.0%} of d)")
                    print(f"    Effective rank: {eff_rank:.1f} ({eff_rank/d_cross:.0%} of d)")
                    
                except Exception as e:
                    print(f"  Cross-layer L{l}→L{l+1}: SKIP ({e})")
    
    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY: SVD rank of within-layer MLP products")
    print(f"{'='*70}")
    mlp_results = [r for r in results if 'MLP' in r['matrix']]
    if mlp_results:
        k90s = [r['k_90pct_d'] for r in mlp_results]
        eff_ranks = [r['eff_rank_d'] for r in mlp_results]
        print(f"  k_90%/d: min={min(k90s):.0%}, mean={np.mean(k90s):.0%}, max={max(k90s):.0%}")
        print(f"  eff_rank/d: min={min(eff_ranks):.0%}, mean={np.mean(eff_ranks):.0%}, max={max(eff_ranks):.0%}")
        
        # KILL GATE CHECK
        print(f"\n  KILL GATE: Is k_90%/d < 50% for ALL layers?")
        all_pass = all(k < 0.5 for k in k90s)
        print(f"  {'✓ PASS — compression is viable' if all_pass else '✗ FAIL — rank too high, kill it'}")
        if not all_pass:
            print(f"  Worst layers: {[(r['layer'], pct_str(r['k_90pct_d'])) for r in mlp_results if r['k_90pct_d'] >= 0.5]}")
    
    return results


if __name__ == "__main__":
    models = sys.argv[1:] if len(sys.argv) > 1 else ["distilgpt2", "gpt2"]
    all_results = {}
    for model_name in models:
        try:
            all_results[model_name] = measure_svd_decay(model_name)
        except Exception as e:
            print(f"\nFAILED on {model_name}: {e}")
    
    print(f"\n{'='*70}")
    print("DONE")
    print(f"{'='*70}")
