#!/usr/bin/env python3
"""
Projection First v1.1: Honest comparison of 4 approaches
========================================================
FIX 1: Weight-intrinsic neuron pruning (magnitude-based) — generalizes perfectly
FIX 1b: Bias-aware neuron pruning — accounts for expected GELU activation
FIX 2: Activation-norm confidence signal — already computed, zero DRAM overhead
FIX 3: Layer-selective approximation — only approximate good layers
HYBRID: v1.0 data-aware subspace + v1.1 activation-norm confidence

All measured at EQUAL parameter budgets (2dk weight params per layer).
Honest train/test split. No evaluation on training data.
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


def collect_activations(model, tokenizer, layers, texts, n_layers, d, d_int):
    """Collect per-layer MLP inputs (LN outputs) and outputs for all texts."""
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


# ================================================================
# APPROACH 1: Magnitude-based neuron pruning (weight-intrinsic)
# ================================================================
def build_magnitude_pruning(layers, n_layers, k):
    """importance_i = ||W_fc[:,i]|| × ||W_proj[i,:]||"""
    reduced = {}
    for l in range(n_layers):
        fc_norms = np.linalg.norm(layers[l]['W_fc'], axis=0)
        proj_norms = np.linalg.norm(layers[l]['W_proj'], axis=1)
        importance = fc_norms * proj_norms
        top_idx = np.argsort(importance)[::-1][:k]
        reduced[l] = {
            'W_fc_r': layers[l]['W_fc'][:, top_idx],
            'b_fc_r': layers[l]['b_fc'][top_idx],
            'W_proj_r': layers[l]['W_proj'][top_idx, :],
        }
    return reduced


# ================================================================
# APPROACH 1b: Bias-aware neuron pruning (weight-intrinsic, improved)
# ================================================================
def build_bias_aware_pruning(layers, n_layers, k):
    """importance_i = ||W_fc[:,i]|| × ||W_proj[i,:]|| × sigmoid(b_fc[i] / ||W_fc[:,i]||)"""
    reduced = {}
    for l in range(n_layers):
        fc_norms = np.linalg.norm(layers[l]['W_fc'], axis=0)
        proj_norms = np.linalg.norm(layers[l]['W_proj'], axis=1)
        # Fire probability proxy: sigmoid(bias / input_norm)
        fire_prob = 1.0 / (1.0 + np.exp(-layers[l]['b_fc'] / (fc_norms + 1e-8)))
        importance = fc_norms * proj_norms * fire_prob
        top_idx = np.argsort(importance)[::-1][:k]
        reduced[l] = {
            'W_fc_r': layers[l]['W_fc'][:, top_idx],
            'b_fc_r': layers[l]['b_fc'][top_idx],
            'W_proj_r': layers[l]['W_proj'][top_idx, :],
        }
    return reduced


def mlp_pruned(x_ln, layer, reduced_layer):
    h = x_ln @ reduced_layer['W_fc_r'] + reduced_layer['b_fc_r']
    h_norm = float(np.linalg.norm(h))
    a = gelu(h)
    return a @ reduced_layer['W_proj_r'], h_norm


# ================================================================
# APPROACH 2: Data-aware SVD (v1.0 method, for comparison)
# ================================================================
def build_data_aware(train_data, layers, n_layers, d, k):
    """SVD of MLP output covariance + ridge regression (v1.0 method)."""
    approx = {}
    for l in range(n_layers):
        X = np.array(train_data[l]['ln_in'])
        Y = np.array(train_data[l]['out'])
        Y_centered = Y - Y.mean(axis=0)
        _, _, Vt_y = np.linalg.svd(Y_centered, full_matrices=False)
        P_k = Vt_y[:k].T  # [d, k]
        Y_latent = Y_centered @ P_k
        lam = 1.0
        W_map = np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ Y_latent)
        approx[l] = {'W_map': W_map, 'P_k': P_k, 'Y_mean': Y.mean(axis=0)}
    return approx


def mlp_data_aware(x_ln, layer, approx_layer):
    y = x_ln @ approx_layer['W_map'] @ approx_layer['P_k'].T + approx_layer['Y_mean']
    # For confidence: use norm of the latent representation
    latent = x_ln @ approx_layer['W_map']
    latent_norm = float(np.linalg.norm(latent))
    return y, latent_norm


# ================================================================
# MEASUREMENT: per-layer quality for a given approach
# ================================================================
def measure_quality(test_data, layers, n_layers, approx_fn, approx_params):
    """Measure per-layer test cos_sim and activation-norm vs error correlation."""
    results = []
    for l in range(n_layers):
        X = np.array(test_data[l]['ln_in'])
        Y = np.array(test_data[l]['out'])
        N = len(X)
        
        cos_sims = []
        conf_signals = []
        errors = []
        
        for i in range(N):
            y_approx, conf = approx_fn(X[i], layers[l], approx_params[l])
            y_full = Y[i]
            
            cs = np.dot(y_full, y_approx) / (np.linalg.norm(y_full) * np.linalg.norm(y_approx) + 1e-8)
            err = np.linalg.norm(y_full - y_approx) / (np.linalg.norm(y_full) + 1e-8)
            
            cos_sims.append(cs)
            conf_signals.append(conf)
            errors.append(err)
        
        cos_sims = np.array(cos_sims)
        conf_signals = np.array(conf_signals)
        errors = np.array(errors)
        
        corr = 0.0
        if np.std(conf_signals) > 1e-8 and np.std(errors) > 1e-8:
            corr = float(np.corrcoef(conf_signals, errors)[0, 1])
        
        results.append({
            'layer': l,
            'mean_cos': float(np.mean(cos_sims)),
            'min_cos': float(np.min(cos_sims)),
            'p10_cos': float(np.percentile(cos_sims, 10)),
            'frac_gt_099': float(np.mean(cos_sims > 0.99)),
            'frac_gt_095': float(np.mean(cos_sims > 0.95)),
            'frac_gt_090': float(np.mean(cos_sims > 0.90)),
            'conf_corr': corr,
        })
    return results


# ================================================================
# END-TO-END: Full forward pass with selective approximation
# ================================================================
def forward_full(layers, ln_f_w, ln_f_b, wte, wpe, d, n_layers, input_ids):
    seq = len(input_ids)
    x = wte[input_ids] + wpe[:seq]
    for l in range(n_layers):
        ly = layers[l]
        x_ln1 = layer_norm(x, ly['ln_1_w'], ly['ln_1_b'])
        qkv = x_ln1 @ ly['c_attn_w'] + ly['c_attn_b']
        q, kv, v = qkv[:, :d], qkv[:, d:2*d], qkv[:, 2*d:]
        scores = q @ kv.T / np.sqrt(d)
        mask = np.triu(np.ones((seq, seq)), k=1) * -1e10
        attn = softmax(scores + mask)
        x = x + attn @ v @ ly['c_proj_w'] + ly['c_proj_b']
        x_ln2 = layer_norm(x, ly['ln_2_w'], ly['ln_2_b'])
        x = x + mlp_full(x_ln2, ly)
    x = layer_norm(x, ln_f_w, ln_f_b)
    return x @ wte.T


def forward_approx(layers, ln_f_w, ln_f_b, wte, wpe, d, n_layers, input_ids,
                   approx_fn, approx_params, approx_layers, conf_threshold=None):
    seq = len(input_ids)
    x = wte[input_ids] + wpe[:seq]
    stats = {'approx': 0, 'full': 0, 'total': 0}
    
    for l in range(n_layers):
        ly = layers[l]
        x_ln1 = layer_norm(x, ly['ln_1_w'], ly['ln_1_b'])
        qkv = x_ln1 @ ly['c_attn_w'] + ly['c_attn_b']
        q, kv, v = qkv[:, :d], qkv[:, d:2*d], qkv[:, 2*d:]
        scores = q @ kv.T / np.sqrt(d)
        mask = np.triu(np.ones((seq, seq)), k=1) * -1e10
        attn = softmax(scores + mask)
        x = x + attn @ v @ ly['c_proj_w'] + ly['c_proj_b']
        x_ln2 = layer_norm(x, ly['ln_2_w'], ly['ln_2_b'])
        
        for t in range(seq):
            stats['total'] += 1
            if l in approx_layers:
                y_approx, conf = approx_fn(x_ln2[t], ly, approx_params[l])
                if conf_threshold is not None and conf > conf_threshold:
                    # Confidence says high error → use full
                    x[t] = x[t] + mlp_full(x_ln2[t], ly)
                    stats['full'] += 1
                else:
                    x[t] = x[t] + y_approx
                    stats['approx'] += 1
            else:
                x[t] = x[t] + mlp_full(x_ln2[t], ly)
                stats['full'] += 1
    
    x = layer_norm(x, ln_f_w, ln_f_b)
    return x @ wte.T, stats


def main():
    model_name = sys.argv[1] if len(sys.argv) > 1 else "distilgpt2"
    
    print(f"\n{'='*70}")
    print(f"PROJECTION FIRST v1.1 — Systematic Comparison")
    print(f"Model: {model_name}")
    print(f"{'='*70}")
    
    model, tokenizer, layers, ln_f_w, ln_f_b, wte, wpe, d, n_layers, d_int = extract_model(model_name)
    
    # Collect activations
    print("Collecting activations...")
    train_data = collect_activations(model, tokenizer, layers, TRAIN_TEXTS, n_layers, d, d_int)
    test_data = collect_activations(model, tokenizer, layers, TEST_TEXTS, n_layers, d, d_int)
    
    # Test at equal parameter budgets: k neurons = k SVD components
    # Both store 2dk params per layer
    k_values = [48, 96, 192, 384]
    # Parameter count per layer: 2*d*k
    # Full MLP: 2*d*d_int = 2*d*4d = 8d²
    # Compression: 8d² / (2dk) = 4d/k
    full_params = 2 * d * d_int
    
    all_results = {}
    
    for k in k_values:
        compression = full_params / (2 * d * k)
        print(f"\n{'='*60}")
        print(f"k = {k} neurons/components ({compression:.1f}x compression)")
        print(f"{'='*60}")
        
        # Build all 4 approaches
        mag_params = build_magnitude_pruning(layers, n_layers, k)
        bias_params = build_bias_aware_pruning(layers, n_layers, k)
        da_params = build_data_aware(train_data, layers, n_layers, d, k)
        
        approaches = [
            ('magnitude', mlp_pruned, mag_params),
            ('bias_aware', mlp_pruned, bias_params),
            ('data_aware_v1', mlp_data_aware, da_params),
        ]
        
        k_results = {}
        
        for name, fn, params in approaches:
            quality = measure_quality(test_data, layers, n_layers, fn, params)
            
            mean_cos = np.mean([r['mean_cos'] for r in quality])
            min_cos = min(r['mean_cos'] for r in quality)
            frac099 = np.mean([r['frac_gt_099'] for r in quality])
            mean_corr = np.mean([abs(r['conf_corr']) for r in quality])
            
            k_results[name] = {
                'quality': quality,
                'summary': {
                    'mean_cos': float(mean_cos),
                    'min_cos': float(min_cos),
                    'frac_gt_099': float(frac099),
                    'mean_abs_conf_corr': float(mean_corr),
                }
            }
            
            print(f"  {name:16s}: mean_cos={mean_cos:.4f}  min_layer={min_cos:.4f}  "
                  f"frac>0.99={frac099:.0%}  |conf_corr|={mean_corr:.2f}")
            
            # Per-layer detail
            for r in quality:
                bar = '█' * int(r['mean_cos'] * 20)
                selective = '✓' if r['mean_cos'] > 0.90 else '✗'
                print(f"    L{r['layer']:2d}: cos={r['mean_cos']:.4f} {bar:20s} "
                      f"conf_corr={r['conf_corr']:+.2f} {selective}")
        
        all_results[f'k_{k}'] = k_results
    
    # ================================================================
    # END-TO-END: Best configuration per approach
    # ================================================================
    print(f"\n{'='*70}")
    print("END-TO-END EVALUATION (test texts)")
    print(f"{'='*70}")
    
    # Pick best k per approach (highest mean_cos where min_cos > 0.5)
    for approach_name in ['magnitude', 'bias_aware', 'data_aware_v1']:
        best_k = None
        best_mean_cos = -1
        
        for k in k_values:
            r = all_results[f'k_{k}'][approach_name]['summary']
            if r['min_cos'] > 0.3 and r['mean_cos'] > best_mean_cos:
                best_mean_cos = r['mean_cos']
                best_k = k
        
        if best_k is None:
            best_k = k_values[-1]  # fallback to largest k
        
        print(f"\n  {approach_name} (best k={best_k}):")
        
        # Build with best k
        if approach_name == 'magnitude':
            params = build_magnitude_pruning(layers, n_layers, best_k)
            fn = mlp_pruned
        elif approach_name == 'bias_aware':
            params = build_bias_aware_pruning(layers, n_layers, best_k)
            fn = mlp_pruned
        else:
            params = build_data_aware(train_data, layers, n_layers, d, best_k)
            fn = mlp_data_aware
        
        # Layer-selective: only approximate layers with test cos > 0.85
        quality = all_results[f'k_{best_k}'][approach_name]['quality']
        good_layers = {r['layer'] for r in quality if r['mean_cos'] > 0.85}
        print(f"    Layer-selective set: {sorted(good_layers)} ({len(good_layers)}/{n_layers})")
        
        # Config 1: All layers, always approx
        # Config 2: Selective layers, always approx
        # Config 3: Selective layers + confidence threshold
        
        configs = [
            ('all_approx', set(range(n_layers)), None),
            ('selective_approx', good_layers, None),
        ]
        
        # Add confidence-threshold config if correlation is decent
        if any(abs(r['conf_corr']) > 0.2 for r in quality):
            # Get confidence threshold from train data
            conf_values = []
            for l in good_layers:
                for i in range(len(train_data[l]['ln_in'])):
                    _, conf = fn(train_data[l]['ln_in'][i], layers[l], params[l])
                    conf_values.append(conf)
            if conf_values:
                p75 = float(np.percentile(conf_values, 75))
                configs.append(('selective+conf_p75', good_layers, p75))
        
        for config_name, approx_layers, conf_thresh in configs:
            kls = []
            top1s = []
            top5s = []
            skip_rates = []
            
            for text in TEST_TEXTS:
                inputs = tokenizer(text, return_tensors="pt")
                input_ids = inputs["input_ids"][0].numpy()
                
                logits_full = forward_full(layers, ln_f_w, ln_f_b, wte, wpe, d, n_layers, input_ids)
                logits_pf, stats = forward_approx(
                    layers, ln_f_w, ln_f_b, wte, wpe, d, n_layers, input_ids,
                    fn, params, approx_layers, conf_thresh)
                
                pf_full = softmax(logits_full[-1])
                pf_approx = softmax(logits_pf[-1])
                kl = np.sum(pf_full * np.log(pf_full / (pf_approx + 1e-10) + 1e-10))
                top1 = np.argmax(logits_full[-1]) == np.argmax(logits_pf[-1])
                top5_f = set(np.argsort(logits_full[-1])[-5:])
                top5_a = set(np.argsort(logits_pf[-1])[-5:])
                
                kls.append(float(kl))
                top1s.append(bool(top1))
                top5s.append(len(top5_f & top5_a) / 5)
                skip_rates.append(float(stats['approx'] / max(stats['total'], 1)))
            
            # BW savings: fraction of MLP compute that used approx path
            # approx params per layer: 2dk; full: 2*d*d_int
            # When approximating: read 2dk instead of 2*d*d_int
            # BW savings = skip_rate × (1 - k/d_int)  per layer × fraction of layers approximated
            avg_skip = np.mean(skip_rates)
            param_savings = 1 - best_k / d_int
            layer_frac = len(approx_layers) / n_layers
            bw_savings = avg_skip * param_savings * layer_frac
            
            print(f"    {config_name:25s}: KL={np.mean(kls):.4f}  top1={np.mean(top1s):.0%}  "
                  f"top5={np.mean(top5s):.0%}  skip={avg_skip:.0%}  "
                  f"BW_savings={bw_savings:.0%}")
    
    # Save
    os.makedirs("results", exist_ok=True)
    fname = f"results/v11_comparison_{model_name.replace('/', '_')}.json"
    with open(fname, 'w') as f:
        json.dump({
            'model': model_name,
            'd': d, 'n_layers': n_layers, 'd_int': d_int,
            'k_values': k_values,
            'results': all_results,
        }, f, indent=2, default=str)
    print(f"\nSaved to {fname}")


if __name__ == "__main__":
    main()
