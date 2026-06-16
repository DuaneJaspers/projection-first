#!/usr/bin/env python3
"""
Direction A: Random Projection for Middle Layers
=================================================
Test if random projections can approximate middle layers without generalization gap.

Method:
- For each layer, generate random projection matrix R (d x k)
- Approximate MLP: y = GELU(x @ W_fc @ R + b_fc @ R) @ W_proj @ R^T
- This is data-independent, so no generalization gap by construction

Kill gate: cos_sim > 0.90 on test data for middle layers at k = d/4
"""

import numpy as np
import torch
import json
import os
import sys
import warnings
warnings.filterwarnings("ignore")

def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))

def layer_norm(x, weight, bias, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * weight + bias

def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


TRAIN_TEXTS = [
    "The quick brown fox jumps over the lazy dog and runs through",
    "In machine learning, a neural network consists of layers of neurons",
    "def fibonacci(n): return n if n < 2 else fibonacci(n-1) + fibonacci",
    "The capital of France is Paris and the capital of Japan is Tokyo",
    "Once upon a time in a galaxy far far away there lived a small",
    "The weather today is sunny with a chance of rain in the afternoon",
    "She opened the door and saw a beautiful garden filled with roses",
    "To be or not to be that is the question whether tis nobler to",
    "The square root of 144 is 12 and the square root of 169 is 13",
    "Artificial intelligence will transform the future of work and society",
    "Quantum mechanics describes the behavior of particles at the atomic",
    "The stock market crashed in 1929 leading to the Great Depression",
    "Photosynthesis converts sunlight into chemical energy through a",
    "The Roman Empire fell in 476 AD after centuries of gradual decline",
]

TEST_TEXTS = [
    "In distributed systems the CAP theorem states you can only guarantee",
    "The chemical formula for water is H2O and for carbon dioxide is CO2",
    "Machine learning models can be classified into supervised and unsupervised",
    "The Great Wall of China stretches for thousands of kilometers across",
    "Climate change is caused by the accumulation of greenhouse gases in",
    "The human brain contains approximately 86 billion neurons connected",
    "When the sunlight hits the solar panel it converts photons into",
    "The recipe for chocolate cake requires flour sugar eggs cocoa powder",
    "JavaScript is a programming language commonly used for web development",
    "The Mars rover collected rock samples from the Jezero crater for",
]


def extract_model(model_name):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    named = dict(model.named_parameters())
    d = model.config.n_embd
    n_layers = model.config.n_layer
    d_int = model.config.n_inner or 4 * d
    layers = []
    for l in range(n_layers):
        p = f"transformer.h.{l}."
        layers.append({
            'ln_1_w': named[p+'ln_1.weight'].detach().numpy(),
            'ln_1_b': named[p+'ln_1.bias'].detach().numpy(),
            'c_attn_w': named[p+'attn.c_attn.weight'].detach().numpy(),
            'c_attn_b': named[p+'attn.c_attn.bias'].detach().numpy(),
            'c_proj_w': named[p+'attn.c_proj.weight'].detach().numpy(),
            'c_proj_b': named[p+'attn.c_proj.bias'].detach().numpy(),
            'ln_2_w': named[p+'ln_2.weight'].detach().numpy(),
            'ln_2_b': named[p+'ln_2.bias'].detach().numpy(),
            'W_fc': named[p+'mlp.c_fc.weight'].detach().numpy(),
            'b_fc': named[p+'mlp.c_fc.bias'].detach().numpy(),
            'W_proj': named[p+'mlp.c_proj.weight'].detach().numpy(),
            'b_proj': named[p+'mlp.c_proj.bias'].detach().numpy(),
        })
    ln_f_w = named['transformer.ln_f.weight'].detach().numpy()
    ln_f_b = named['transformer.ln_f.bias'].detach().numpy()
    wte = model.transformer.wte.weight.detach().numpy()
    wpe = model.transformer.wpe.weight.detach().numpy()
    return model, tokenizer, layers, ln_f_w, ln_f_b, wte, wpe, d, n_layers, d_int


def mlp_full(x_ln, layer):
    h = gelu(x_ln @ layer['W_fc'] + layer['b_fc'])
    return h @ layer['W_proj'] + layer['b_proj']


def mlp_random_proj(x_ln, layer, R, k):
    """
    Random projection approximation.
    R: (d_int, k) random matrix
    Approximate: y = GELU(x @ W_fc @ R + b_fc @ R) @ W_proj @ R^T
    
    But wait — this doesn't make sense. Let me think...
    
    Original: y = GELU(x @ W_fc + b_fc) @ W_proj + b_proj
    where W_fc is (d, d_int) and W_proj is (d_int, d)
    
    Random projection idea: project the intermediate activation (d_int) to k-dim space
    h = GELU(x @ W_fc + b_fc)  # (d_int,)
    h_proj = h @ R  # (k,)
    y = h_proj @ W_proj_k  # (d,)
    
    But W_proj_k needs to be learned or derived somehow...
    
    Alternative: project W_fc and W_proj separately
    W_fc_k = W_fc @ R_fc  # (d, k)
    W_proj_k = R_proj @ W_proj  # (k, d)
    y = GELU(x @ W_fc_k + b_fc_k) @ W_proj_k + b_proj_k
    
    This is more like dimensionality reduction on the intermediate space.
    """
    # Let me try the simpler approach: random projection of intermediate space
    # R: (d_int, k) — project from d_int to k
    # R^T: (k, d_int) — project back from k to d_int
    
    # Approximate: y = GELU(x @ W_fc @ R @ R^T + b_fc @ R @ R^T) @ W_proj + b_proj
    # But R @ R^T is not identity (it's a projection), so this is lossy
    
    # Actually, the correct approach is:
    # 1. Project W_fc to lower rank: W_fc_k = W_fc @ R  # (d, k)
    # 2. Project W_proj to lower rank: W_proj_k = R^T @ W_proj  # (k, d)
    # 3. Approximate: y = GELU(x @ W_fc_k + b_fc_k) @ W_proj_k + b_proj_k
    
    # But b_fc_k needs to be handled... let me think
    # b_fc is (d_int,), we need b_fc_k (k,)
    # b_fc_k = b_fc @ R  # project bias too
    
    W_fc_k = layer['W_fc'] @ R  # (d, k)
    b_fc_k = layer['b_fc'] @ R  # (k,)
    W_proj_k = R.T @ layer['W_proj']  # (k, d)
    
    h = gelu(x_ln @ W_fc_k + b_fc_k)  # (k,)
    y = h @ W_proj_k
    return y


def collect_activations(model, tokenizer, layers, texts, n_layers):
    data = {l: {'ln_in': [], 'out': [], 'res': []} for l in range(n_layers)}
    with torch.no_grad():
        for text in texts:
            inputs = tokenizer(text, return_tensors="pt")
            ids = inputs["input_ids"]
            out = model(ids, output_hidden_states=True)
            hs = out.hidden_states
            for t in range(ids.shape[1]):
                for l in range(n_layers):
                    x_res = hs[l][0, t].numpy()
                    x_ln = layer_norm(x_res, layers[l]['ln_2_w'], layers[l]['ln_2_b'])
                    y = mlp_full(x_ln, layers[l])
                    data[l]['res'].append(x_res)
                    data[l]['ln_in'].append(x_ln)
                    data[l]['out'].append(y)
    return data


def measure_random_projection(test_data, train_data, layers, n_layers, d, d_int, k_fracs):
    """Test random projection at multiple k values."""
    results = []
    
    for k_frac in k_fracs:
        k = max(1, int(k_frac * d_int))
        print(f"\n  k={k} ({k_frac:.0%} of d_int, {d_int/k:.1f}x compression)")
        
        # Generate random projection matrix (same for all layers, or different?)
        # Let's use different random matrices per layer
        np.random.seed(42)  # Reproducibility
        R_matrices = {}
        for l in range(n_layers):
            R = np.random.randn(d_int, k) / np.sqrt(k)  # Normalize for stability
            R_matrices[l] = R
        
        # Measure per-layer quality
        layer_results = []
        for l in range(n_layers):
            for split, data in [('train', train_data), ('test', test_data)]:
                X = np.array(data[l]['ln_in'])
                Y = np.array(data[l]['out'])
                N = len(X)
                
                cos_sims = []
                for i in range(N):
                    y_approx = mlp_random_proj(X[i], layers[l], R_matrices[l], k)
                    y_full = Y[i]
                    
                    cs = np.dot(y_full, y_approx) / (np.linalg.norm(y_full) * np.linalg.norm(y_approx) + 1e-8)
                    cos_sims.append(cs)
                
                cos_sims = np.array(cos_sims)
                layer_results.append({
                    'layer': l,
                    'split': split,
                    'k': k,
                    'k_frac': k_frac,
                    'mean_cos': float(np.mean(cos_sims)),
                    'min_cos': float(np.min(cos_sims)),
                    'p10_cos': float(np.percentile(cos_sims, 10)),
                    'frac_gt_099': float(np.mean(cos_sims > 0.99)),
                    'frac_gt_095': float(np.mean(cos_sims > 0.95)),
                    'frac_gt_090': float(np.mean(cos_sims > 0.90)),
                })
        
        # Print summary
        test_results = [r for r in layer_results if r['split'] == 'test']
        mean_cos = np.mean([r['mean_cos'] for r in test_results])
        min_cos = min(r['mean_cos'] for r in test_results)
        frac090 = np.mean([r['frac_gt_090'] for r in test_results])
        
        print(f"    Test: mean_cos={mean_cos:.4f}, min_layer={min_cos:.4f}, frac>0.90={frac090:.0%}")
        
        # Per-layer detail
        for l in range(n_layers):
            tr = next(r for r in layer_results if r['layer'] == l and r['split'] == 'train')
            te = next(r for r in layer_results if r['layer'] == l and r['split'] == 'test')
            gap = tr['mean_cos'] - te['mean_cos']
            bar = '█' * int(max(0, te['mean_cos']) * 20)
            print(f"    L{l}: train={tr['mean_cos']:.4f}, test={te['mean_cos']:.4f}, gap={gap:+.3f} {bar}")
        
        results.extend(layer_results)
    
    return results


def main():
    model_name = sys.argv[1] if len(sys.argv) > 1 else "distilgpt2"
    
    print(f"\n{'='*70}")
    print(f"DIRECTION A: Random Projection for Middle Layers")
    print(f"Model: {model_name}")
    print(f"{'='*70}")
    
    model, tokenizer, layers, ln_f_w, ln_f_b, wte, wpe, d, n_layers, d_int = extract_model(model_name)
    
    print("Collecting activations...")
    train_data = collect_activations(model, tokenizer, layers, TRAIN_TEXTS, n_layers)
    test_data = collect_activations(model, tokenizer, layers, TEST_TEXTS, n_layers)
    
    print(f"\nModel config: d={d}, n_layers={n_layers}, d_int={d_int}")
    print(f"Kill gate: cos_sim > 0.90 on test data for middle layers at k = d/4")
    print(f"Target k = {d_int // 4} ({1/4:.0%} of d_int)")
    
    # Test at multiple k values
    k_fracs = [0.0625, 0.125, 0.25, 0.5]  # 1/16, 1/8, 1/4, 1/2
    
    results = measure_random_projection(test_data, train_data, layers, n_layers, d, d_int, k_fracs)
    
    # Check kill gate
    print(f"\n{'='*70}")
    print("KILL GATE CHECK")
    print(f"{'='*70}")
    
    # Middle layers: exclude first and last
    middle_layers = list(range(1, n_layers - 1))
    
    for k_frac in k_fracs:
        k = max(1, int(k_frac * d_int))
        test_results = [r for r in results if r['split'] == 'test' and r['k'] == k]
        middle_results = [r for r in test_results if r['layer'] in middle_layers]
        
        if middle_results:
            mean_cos = np.mean([r['mean_cos'] for r in middle_results])
            min_cos = min(r['mean_cos'] for r in middle_results)
            frac090 = np.mean([r['frac_gt_090'] for r in middle_results])
            
            passed = mean_cos > 0.90
            status = "✓ PASS" if passed else "✗ FAIL"
            
            print(f"\n  k={k} ({k_frac:.0%} of d_int): {status}")
            print(f"    Middle layers: mean_cos={mean_cos:.4f}, min={min_cos:.4f}, frac>0.90={frac090:.0%}")
            
            if passed:
                print(f"    → Kill gate PASSED at k={k}")
                break
    
    # Save results
    os.makedirs("results", exist_ok=True)
    fname = f"results/direction_a_random_proj_{model_name.replace('/', '_')}.json"
    with open(fname, 'w') as f:
        json.dump({
            'model': model_name,
            'd': d, 'n_layers': n_layers, 'd_int': d_int,
            'k_fracs': k_fracs,
            'results': results,
        }, f, indent=2)
    print(f"\nSaved to {fname}")


if __name__ == "__main__":
    main()
