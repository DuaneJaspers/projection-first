#!/usr/bin/env python3
"""
Direction C: Weight Indexing
=============================
Hypothesis: Build a small index that maps input features to weight subsets.
For each input x, predict which intermediate neurons are important, and only
read those neurons' weights.

Method:
1. For each layer, build an index using PCA of W_fc:
   - W_pred (d × k) = top-k principal components of W_fc
   - sig_i = W_fc[:, i] @ W_pred for each neuron i (precomputed signature)
2. For each input x:
   - Compute x_proj = x @ W_pred
   - For each neuron, compute score_i = ||W_fc[:, i]|| × ||W_proj[i, :]|| × |cos(x_proj, sig_i)|
   - Select top-m neurons by score_i
3. Read only selected neurons' weights

Kill gate: index accuracy >80% with net BW savings >20%
- "accuracy" = fraction of important neurons (contributing >1% to output) correctly predicted
- "net BW savings" = 1 - (index_bytes + selected_weight_bytes) / baseline_bytes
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


def build_index(layers, n_layers, d, d_int, k_frac):
    """
    Build weight index using PCA of W_fc.
    For each layer:
    - W_pred (d × k) = top-k principal components of W_fc
    - sig_i = W_fc[:, i] @ W_pred for each neuron i
    """
    k = max(1, int(k_frac * d_int))
    indices = {}
    
    for l in range(n_layers):
        W_fc = layers[l]['W_fc']  # (d, d_int)
        
        # PCA of W_fc: compute top-k principal components
        # W_fc is (d, d_int), we want top-k components of the column space
        # Use SVD: W_fc = U @ S @ Vt
        # Top-k principal components = Vt[:k].T (top-k right singular vectors)
        U, S, Vt = np.linalg.svd(W_fc, full_matrices=False)
        W_pred = Vt[:k].T  # (d_int, k) — but we need (d, k)!
        
        # Wait, W_fc is (d, d_int). The principal components of the columns are in Vt.
        # Vt is (d_int, d_int). Vt[:k] is (k, d_int).
        # We want to project x (d-dimensional) onto the principal components.
        # But the principal components are in the d_int-dimensional space, not d-dimensional!
        
        # Let me reconsider. W_fc maps from d to d_int.
        # The columns of W_fc are in R^d.
        # The principal components of the columns are the top-k left singular vectors U[:, :k].
        
        W_pred = U[:, :k]  # (d, k) — top-k left singular vectors
        
        # Precompute signatures for each neuron
        # sig_i = W_fc[:, i] @ W_pred = W_fc[:, i] @ U[:, :k]
        # This is the projection of the i-th column of W_fc onto the top-k principal components
        sig = W_fc.T @ W_pred  # (d_int, k)
        
        # Precompute static importance scores
        fc_norms = np.linalg.norm(W_fc, axis=0)  # (d_int,)
        proj_norms = np.linalg.norm(layers[l]['W_proj'], axis=1)  # (d_int,)
        static_importance = fc_norms * proj_norms  # (d_int,)
        
        indices[l] = {
            'W_pred': W_pred,  # (d, k)
            'sig': sig,  # (d_int, k)
            'static_importance': static_importance,  # (d_int,)
            'k': k,
        }
    
    return indices, k


def predict_neurons(x_ln, layer, index_l, m):
    """
    Predict which m neurons are most important for input x_ln.
    Returns: list of m neuron indices
    """
    W_pred = index_l['W_pred']  # (d, k)
    sig = index_l['sig']  # (d_int, k)
    static_importance = index_l['static_importance']  # (d_int,)
    
    # Project x onto principal components
    x_proj = x_ln @ W_pred  # (k,)
    
    # Compute cosine similarity between x_proj and each neuron's signature
    x_norm = np.linalg.norm(x_proj)
    if x_norm < 1e-8:
        # If x_proj is zero, fall back to static ranking
        return np.argsort(static_importance)[::-1][:m]
    
    sig_norms = np.linalg.norm(sig, axis=1)  # (d_int,)
    cos_sims = (sig @ x_proj) / (sig_norms * x_norm + 1e-8)  # (d_int,)
    
    # Compute dynamic score: static_importance × |cos_sim|
    scores = static_importance * np.abs(cos_sims)  # (d_int,)
    
    # Select top-m neurons
    top_m = np.argsort(scores)[::-1][:m]
    return top_m


def compute_ground_truth(x_ln, layer):
    """
    Compute ground truth: which neurons contribute >1% to the output.
    Returns: set of neuron indices
    """
    W_fc = layer['W_fc']
    b_fc = layer['b_fc']
    W_proj = layer['W_proj']
    
    # Compute full activation
    pre_act = x_ln @ W_fc + b_fc  # (d_int,)
    act = gelu(pre_act)  # (d_int,)
    
    # Compute contribution of each neuron
    contributions = np.abs(act[:, None] * W_proj)  # (d_int, d)
    total_contribution = np.sum(contributions, axis=1)  # (d_int,)
    total_output = np.sum(contributions)  # scalar
    
    if total_output < 1e-8:
        return set()
    
    # Neurons contributing >1%
    frac = total_contribution / total_output
    important = set(np.where(frac > 0.01)[0])
    return important


def measure_index_quality(test_data, layers, indices, n_layers, m_fracs):
    """
    Measure index accuracy at different m values.
    accuracy = |predicted ∩ ground_truth| / |ground_truth|
    """
    results = []
    
    for m_frac in m_fracs:
        m = max(1, int(m_frac * layers[0]['W_fc'].shape[1]))
        
        layer_results = []
        for l in range(n_layers):
            accuracies = []
            X = np.array(test_data[l]['ln_in'])
            
            for i in range(len(X)):
                x_ln = X[i]
                
                # Predict neurons
                predicted = set(predict_neurons(x_ln, layers[l], indices[l], m))
                
                # Ground truth
                ground_truth = compute_ground_truth(x_ln, layers[l])
                
                if len(ground_truth) == 0:
                    accuracies.append(1.0)  # Perfect if no important neurons
                else:
                    overlap = len(predicted & ground_truth)
                    accuracy = overlap / len(ground_truth)
                    accuracies.append(accuracy)
            
            layer_results.append({
                'layer': l,
                'm': m,
                'm_frac': m_frac,
                'mean_accuracy': float(np.mean(accuracies)),
                'min_accuracy': float(np.min(accuracies)),
            })
        
        results.extend(layer_results)
    
    return results


def forward_indexed(layers, ln_f_w, ln_f_b, wte, wpe, d, n_layers, input_ids, indices, m, mode='per_token'):
    """
    Forward pass with weight indexing.
    mode: 'per_token' (select neurons per token) or 'per_sequence' (select once per sequence)
    """
    seq = len(input_ids)
    x = wte[input_ids] + wpe[:seq]
    
    stats = {'bytes_read': 0, 'baseline_bytes': 0}
    d_int = layers[0]['W_fc'].shape[1]
    
    for l in range(n_layers):
        ly = layers[l]
        
        # Attention (full)
        x_ln1 = layer_norm(x, ly['ln_1_w'], ly['ln_1_b'])
        qkv = x_ln1 @ ly['c_attn_w'] + ly['c_attn_b']
        q, kv, v = qkv[:, :d], qkv[:, d:2*d], qkv[:, 2*d:]
        scores = q @ kv.T / np.sqrt(d)
        mask = np.triu(np.ones((seq, seq)), k=1) * -1e10
        attn = softmax(scores + mask)
        x = x + attn @ v @ ly['c_proj_w'] + ly['c_proj_b']
        
        # MLP (indexed)
        x_ln2 = layer_norm(x, ly['ln_2_w'], ly['ln_2_b'])
        
        # Baseline bytes for this layer (weights read once, reused for all tokens)
        baseline_layer_bytes = (d * d_int + d_int * d) * 4
        stats['baseline_bytes'] += baseline_layer_bytes
        
        if mode == 'per_sequence':
            # Select neurons once per sequence using mean of x_ln2
            x_mean = np.mean(x_ln2, axis=0)  # (d,)
            predicted = predict_neurons(x_mean, ly, indices[l], m)
            
            # Read selected weights once (cached for all tokens)
            W_fc_sel = ly['W_fc'][:, predicted]  # (d, m)
            b_fc_sel = ly['b_fc'][predicted]  # (m,)
            W_proj_sel = ly['W_proj'][predicted, :]  # (m, d)
            
            # Index bytes (read once per layer)
            index_bytes = (d * indices[l]['k'] + d_int * indices[l]['k']) * 4
            # Selected weight bytes (read once per layer, cached)
            sel_bytes = (d * m + m * d) * 4
            stats['bytes_read'] += index_bytes + sel_bytes
            
            # Compute for all tokens
            h = gelu(x_ln2 @ W_fc_sel + b_fc_sel)  # (seq, m)
            x = x + h @ W_proj_sel  # (seq, d)
        else:
            # per_token mode (original)
            index_bytes = (d * indices[l]['k'] + d_int * indices[l]['k']) * 4
            stats['bytes_read'] += index_bytes
            
            for t in range(seq):
                predicted = predict_neurons(x_ln2[t], ly, indices[l], m)
                
                W_fc_sel = ly['W_fc'][:, predicted]
                b_fc_sel = ly['b_fc'][predicted]
                W_proj_sel = ly['W_proj'][predicted, :]
                
                sel_bytes = (d * m + m * d) * 4
                stats['bytes_read'] += sel_bytes
                
                h = gelu(x_ln2[t] @ W_fc_sel + b_fc_sel)
                x[t] = x[t] + h @ W_proj_sel
    
    x = layer_norm(x, ln_f_w, ln_f_b)
    logits = x @ wte.T
    
    stats['bw_savings'] = 1 - stats['bytes_read'] / stats['baseline_bytes']
    return logits, stats


def main():
    model_name = sys.argv[1] if len(sys.argv) > 1 else "distilgpt2"
    
    print(f"\n{'='*70}")
    print(f"DIRECTION C: Weight Indexing")
    print(f"Model: {model_name}")
    print(f"{'='*70}")
    
    model, tokenizer, layers, ln_f_w, ln_f_b, wte, wpe, d, n_layers, d_int = extract_model(model_name)
    
    print("Collecting activations...")
    train_data = collect_activations(model, tokenizer, layers, TRAIN_TEXTS, n_layers)
    test_data = collect_activations(model, tokenizer, layers, TEST_TEXTS, n_layers)
    
    print(f"\nModel config: d={d}, n_layers={n_layers}, d_int={d_int}")
    print(f"Kill gate: index accuracy >80% with net BW savings >20%")
    
    # Test at different k values (index size)
    k_fracs = [0.0625, 0.125, 0.25]  # 1/16, 1/8, 1/4 of d_int
    
    for k_frac in k_fracs:
        k = max(1, int(k_frac * d_int))
        print(f"\n{'='*60}")
        print(f"Index size: k={k} ({k_frac:.0%} of d_int)")
        print(f"{'='*60}")
        
        # Build index
        indices, k = build_index(layers, n_layers, d, d_int, k_frac)
        
        # Measure index quality at different m values (number of selected neurons)
        m_fracs = [0.125, 0.25, 0.5, 0.75]  # 1/8, 1/4, 1/2, 3/4 of d_int
        
        quality_results = measure_index_quality(test_data, layers, indices, n_layers, m_fracs)
        
        print(f"\n  {'m':>5} | {'m_frac':>6} | {'Mean acc':>8} | {'Min acc':>8} | {'BW sav':>7}")
        print(f"  {'-'*5}-+-{'-'*6}-+-{'-'*8}-+-{'-'*8}-+-{'-'*7}")
        
        for m_frac in m_fracs:
            m = max(1, int(m_frac * d_int))
            layer_accs = [r for r in quality_results if r['m'] == m]
            mean_acc = np.mean([r['mean_accuracy'] for r in layer_accs])
            min_acc = min(r['mean_accuracy'] for r in layer_accs)
            
            # Estimate BW savings
            # Index bytes: d*k + d_int*k per layer
            # Selected weight bytes: d*m + m*d per token per layer
            # Baseline: d*d_int + d_int*d per token per layer
            index_bytes_per_layer = (d * k + d_int * k) * 4
            sel_bytes_per_token_per_layer = (d * m + m * d) * 4
            baseline_bytes_per_token_per_layer = (d * d_int + d_int * d) * 4
            
            # Assume 10 tokens per input (rough estimate)
            n_tokens = 10
            total_bytes = n_layers * index_bytes_per_layer + n_layers * n_tokens * sel_bytes_per_token_per_layer
            baseline_bytes = n_layers * n_tokens * baseline_bytes_per_token_per_layer
            bw_savings = 1 - total_bytes / baseline_bytes
            
            print(f"  {m:5d} | {m_frac:5.0%} | {mean_acc:8.2%} | {min_acc:8.2%} | {bw_savings:6.1%}")
            
            # Check kill gate
            if mean_acc > 0.80 and bw_savings > 0.20:
                print(f"    ✓ KILL GATE PASSED at m={m}")
    
    # End-to-end evaluation at multiple configurations
    print(f"\n{'='*70}")
    print("END-TO-END EVALUATION")
    print(f"{'='*70}")
    
    configs = [
        # (k_frac, m_frac, mode)
        (0.125, 0.25, 'per_sequence'),
        (0.125, 0.50, 'per_sequence'),
        (0.125, 0.75, 'per_sequence'),
        (0.125, 1.00, 'per_sequence'),  # All neurons (baseline check)
        (0.25, 0.25, 'per_sequence'),
        (0.25, 0.50, 'per_sequence'),
        (0.25, 0.75, 'per_sequence'),
    ]
    
    print(f"\n  {'k_frac':>6} | {'m_frac':>6} | {'mode':>12} | {'KL':>7} | {'Top-1':>5} | {'Top-5':>5} | {'BW sav':>7}")
    print(f"  {'-'*6}-+-{'-'*6}-+-{'-'*12}-+-{'-'*7}-+-{'-'*5}-+-{'-'*5}-+-{'-'*7}")
    
    for k_frac, m_frac, mode in configs:
        indices, k = build_index(layers, n_layers, d, d_int, k_frac)
        m = max(1, int(m_frac * d_int))
        
        kls = []
        top1s = []
        top5s = []
        bw_savings_list = []
        
        for text in TEST_TEXTS:
            inputs = tokenizer(text, return_tensors="pt")
            ids = inputs["input_ids"][0].numpy()
            
            # Full forward pass
            seq = len(ids)
            x_full = wte[ids] + wpe[:seq]
            for l in range(n_layers):
                ly = layers[l]
                x_ln1 = layer_norm(x_full, ly['ln_1_w'], ly['ln_1_b'])
                qkv = x_ln1 @ ly['c_attn_w'] + ly['c_attn_b']
                q, kv, v = qkv[:, :d], qkv[:, d:2*d], qkv[:, 2*d:]
                scores = q @ kv.T / np.sqrt(d)
                mask = np.triu(np.ones((seq, seq)), k=1) * -1e10
                attn = softmax(scores + mask)
                x_full = x_full + attn @ v @ ly['c_proj_w'] + ly['c_proj_b']
                x_ln2 = layer_norm(x_full, ly['ln_2_w'], ly['ln_2_b'])
                h = gelu(x_ln2 @ ly['W_fc'] + ly['b_fc'])
                x_full = x_full + h @ ly['W_proj'] + ly['b_proj']
            x_full = layer_norm(x_full, ln_f_w, ln_f_b)
            logits_full = x_full @ wte.T
            
            # Indexed forward pass
            logits_idx, stats = forward_indexed(layers, ln_f_w, ln_f_b, wte, wpe, d, n_layers, ids, indices, m, mode=mode)
            
            pf_full = softmax(logits_full[-1])
            pf_idx = softmax(logits_idx[-1])
            kl = np.sum(pf_full * np.log(pf_full / (pf_idx + 1e-10) + 1e-10))
            top1 = np.argmax(logits_full[-1]) == np.argmax(logits_idx[-1])
            t5f = set(np.argsort(logits_full[-1])[-5:])
            t5i = set(np.argsort(logits_idx[-1])[-5:])
            
            kls.append(float(kl))
            top1s.append(bool(top1))
            top5s.append(len(t5f & t5i) / 5)
            bw_savings_list.append(float(stats['bw_savings']))
        
        print(f"  {k_frac:5.0%} | {m_frac:5.0%} | {mode:>12} | {np.mean(kls):7.4f} | {np.mean(top1s):4.0%} | "
              f"{np.mean(top5s):4.0%} | {np.mean(bw_savings_list):6.1%}")
    
    # Save results
    os.makedirs("results", exist_ok=True)
    fname = f"results/direction_c_weight_indexing_{model_name.replace('/', '_')}.json"
    with open(fname, 'w') as f:
        json.dump({
            'model': model_name,
            'd': d, 'n_layers': n_layers, 'd_int': d_int,
            'k_fracs': k_fracs,
            'm_fracs': m_fracs,
            'quality_results': quality_results,
            'end_to_end': {
                'k_frac': k_frac, 'm_frac': m_frac,
                'kl': float(np.mean(kls)), 'top1': float(np.mean(top1s)),
                'top5': float(np.mean(top5s)), 'bw_savings': float(np.mean(bw_savings_list)),
            },
        }, f, indent=2)
    print(f"\nSaved to {fname}")


if __name__ == "__main__":
    main()
