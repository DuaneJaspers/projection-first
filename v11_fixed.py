#!/usr/bin/env python3
"""
Projection First v1.1 — FIXED: confidence direction + BW calculation
====================================================================
Key fix: the confidence signal correlation is NEGATIVE for data_aware
(high latent_norm → LOW error). The old code skipped well-approximated
tokens. Now we use direction-aware thresholds.

Also fixes: BW savings formula (no double-counting layer_frac).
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


def build_data_aware(train_data, n_layers, d, k):
    """v1.0 SVD method."""
    approx = {}
    for l in range(n_layers):
        X = np.array(train_data[l]['ln_in'])
        Y = np.array(train_data[l]['out'])
        Y_c = Y - Y.mean(axis=0)
        _, _, Vt = np.linalg.svd(Y_c, full_matrices=False)
        P_k = Vt[:k].T
        Y_lat = Y_c @ P_k
        lam = 1.0
        W_map = np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ Y_lat)
        approx[l] = {'W_map': W_map, 'P_k': P_k, 'Y_mean': Y.mean(axis=0)}
    return approx


def mlp_data_aware(x_ln, approx_l):
    y = x_ln @ approx_l['W_map'] @ approx_l['P_k'].T + approx_l['Y_mean']
    latent_norm = float(np.linalg.norm(x_ln @ approx_l['W_map']))
    return y, latent_norm


def measure_per_layer(test_data, train_data, n_layers, approx, k):
    """Measure quality + confidence correlation on train AND test."""
    results = []
    for l in range(n_layers):
        for split, data in [('train', train_data), ('test', test_data)]:
            X = np.array(data[l]['ln_in'])
            Y = np.array(data[l]['out'])
            N = len(X)
            
            cos_sims, confs, errs = [], [], []
            for i in range(N):
                y_a, conf = mlp_data_aware(X[i], approx[l])
                cs = np.dot(Y[i], y_a) / (np.linalg.norm(Y[i]) * np.linalg.norm(y_a) + 1e-8)
                err = np.linalg.norm(Y[i] - y_a) / (np.linalg.norm(Y[i]) + 1e-8)
                cos_sims.append(cs)
                confs.append(conf)
                errs.append(err)
            
            cos_sims, confs, errs = map(np.array, (cos_sims, confs, errs))
            corr = 0.0
            if np.std(confs) > 1e-8 and np.std(errs) > 1e-8:
                corr = float(np.corrcoef(confs, errs)[0, 1])
            
            results.append({
                'layer': l, 'split': split, 'k': k,
                'mean_cos': float(np.mean(cos_sims)),
                'min_cos': float(np.min(cos_sims)),
                'frac_gt_099': float(np.mean(cos_sims > 0.99)),
                'frac_gt_095': float(np.mean(cos_sims > 0.95)),
                'conf_corr': corr,  # negative = high conf → low error
                'conf_p25': float(np.percentile(confs, 25)),
                'conf_p50': float(np.percentile(confs, 50)),
                'conf_p75': float(np.percentile(confs, 75)),
            })
    return results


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


def forward_direction_aware(layers, ln_f_w, ln_f_b, wte, wpe, d, n_layers, input_ids,
                            approx, layer_config):
    """
    Direction-aware forward pass.
    layer_config[l] = {
        'use_approx': bool,
        'conf_threshold': float or None,
        'conf_direction': +1 (high conf → high error → skip when HIGH) or -1 (high conf → low error → skip when LOW)
    }
    """
    seq = len(input_ids)
    x = wte[input_ids] + wpe[:seq]
    stats = {'approx': 0, 'full': 0, 'total': 0, 'bytes': 0}
    
    full_bytes = d * (4*d) * 4 * 2  # W_fc + W_proj in FP32
    # Note: d_int = 4*d for GPT-2
    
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
        
        cfg = layer_config.get(l, {'use_approx': False})
        
        for t in range(seq):
            stats['total'] += 1
            
            if cfg['use_approx']:
                y_approx, conf = mlp_data_aware(x_ln2[t], approx[l])
                k = approx[l]['W_map'].shape[1]
                approx_bytes = (d * k + k * d) * 4
                
                should_skip = True
                if cfg.get('conf_threshold') is not None:
                    direction = cfg.get('conf_direction', -1)
                    if direction < 0:
                        # Negative corr: high conf → low error → SKIP when HIGH
                        # Fall back when conf < threshold
                        should_skip = conf >= cfg['conf_threshold']
                    else:
                        # Positive corr: high conf → high error → SKIP when LOW
                        should_skip = conf < cfg['conf_threshold']
                
                if should_skip:
                    x[t] += y_approx
                    stats['approx'] += 1
                    stats['bytes'] += approx_bytes
                else:
                    x[t] += mlp_full(x_ln2[t], ly)
                    stats['full'] += 1
                    stats['bytes'] += full_bytes
            else:
                x[t] += mlp_full(x_ln2[t], ly)
                stats['full'] += 1
                stats['bytes'] += full_bytes
    
    x = layer_norm(x, ln_f_w, ln_f_b)
    return x @ wte.T, stats


def main():
    model_name = sys.argv[1] if len(sys.argv) > 1 else "distilgpt2"
    
    print(f"\n{'='*70}")
    print(f"PROJECTION FIRST v1.1 FIXED — Direction-Aware Confidence")
    print(f"Model: {model_name}")
    print(f"{'='*70}")
    
    model, tokenizer, layers, ln_f_w, ln_f_b, wte, wpe, d, n_layers, d_int = extract_model(model_name)
    
    print("Collecting activations...")
    train_data = collect_activations(model, tokenizer, layers, TRAIN_TEXTS, n_layers)
    test_data = collect_activations(model, tokenizer, layers, TEST_TEXTS, n_layers)
    
    full_bytes_per_call = d * d_int * 4 * 2
    
    # ================================================================
    # Test multiple k values
    # ================================================================
    k_values = [48, 96, 192, 384]
    
    for k in k_values:
        compression = full_bytes_per_call / ((d * k + k * d) * 4)
        print(f"\n{'='*60}")
        print(f"k={k} ({compression:.1f}x compression)")
        print(f"{'='*60}")
        
        approx = build_data_aware(train_data, n_layers, d, k)
        quality = measure_per_layer(test_data, train_data, n_layers, approx, k)
        
        test_q = [r for r in quality if r['split'] == 'test']
        train_q = [r for r in quality if r['split'] == 'train']
        
        print(f"\n  {'L':>3} | {'Train cos':>9} | {'Test cos':>9} | {'Gap':>6} | "
              f"{'conf_corr':>9} | {'Direction':>9} | {'p25':>6} {'p75':>6} | {'Sel?':>4}")
        print(f"  {'-'*3}-+-{'-'*9}-+-{'-'*9}-+-{'-'*6}-+-{'-'*9}-+-{'-'*9}-+-{'-'*6}-{'-'*6}-+-{'-'*4}")
        
        good_layers = set()
        layer_thresholds = {}
        
        for l in range(n_layers):
            tr = next(r for r in train_q if r['layer'] == l)
            te = next(r for r in test_q if r['layer'] == l)
            gap = tr['mean_cos'] - te['mean_cos']
            direction = 'NEG' if te['conf_corr'] < 0 else 'POS'
            is_good = te['mean_cos'] > 0.85
            
            if is_good:
                good_layers.add(l)
            
            # Use train p25 as threshold for negative corr (skip when conf >= p25)
            # or train p75 for positive corr (skip when conf < p75)
            if te['conf_corr'] < 0:
                threshold = tr['conf_p25']  # skip when conf >= p25 (bottom 25% use full)
            else:
                threshold = tr['conf_p75']  # skip when conf < p75 (top 25% use full)
            
            layer_thresholds[l] = {
                'threshold': threshold,
                'direction': -1 if te['conf_corr'] < 0 else +1,
            }
            
            print(f"  {l:3d} | {tr['mean_cos']:9.4f} | {te['mean_cos']:9.4f} | {gap:6.3f} | "
                  f"{te['conf_corr']:+9.2f} | {direction:>9} | "
                  f"{tr['conf_p25']:6.1f} {tr['conf_p75']:6.1f} | "
                  f"{'✓' if is_good else '✗':>4}")
        
        print(f"\n  Layer-selective (test cos > 0.85): {sorted(good_layers)} = {len(good_layers)}/{n_layers}")
        
        # ================================================================
        # End-to-end configs
        # ================================================================
        configs = []
        
        # Config 1: ALL layers, always approx
        cfg1 = {l: {'use_approx': True} for l in range(n_layers)}
        configs.append(('all_always', cfg1))
        
        # Config 2: Selective, always approx  
        cfg2 = {l: {'use_approx': l in good_layers} for l in range(n_layers)}
        configs.append(('selective', cfg2))
        
        # Config 3: ALL layers + direction-aware confidence
        cfg3 = {}
        for l in range(n_layers):
            lt = layer_thresholds[l]
            cfg3[l] = {'use_approx': True, 'conf_threshold': lt['threshold'], 'conf_direction': lt['direction']}
        configs.append(('all+conf', cfg3))
        
        # Config 4: Selective + confidence
        cfg4 = {}
        for l in range(n_layers):
            if l in good_layers:
                lt = layer_thresholds[l]
                cfg4[l] = {'use_approx': True, 'conf_threshold': lt['threshold'], 'conf_direction': lt['direction']}
            else:
                cfg4[l] = {'use_approx': False}
        configs.append(('sel+conf', cfg4))
        
        print(f"\n  {'Config':>15} | {'KL':>7} | {'Top-1':>5} | {'Top-5':>5} | "
              f"{'Skip':>5} | {'BW sav':>6} | {'R':>5}")
        print(f"  {'-'*15}-+-{'-'*7}-+-{'-'*5}-+-{'-'*5}-+-{'-'*5}-+-{'-'*6}-+-{'-'*5}")
        
        for config_name, cfg in configs:
            kls, top1s, top5s, skips, bytes_used = [], [], [], [], []
            
            for text in TEST_TEXTS:
                inputs = tokenizer(text, return_tensors="pt")
                ids = inputs["input_ids"][0].numpy()
                
                logits_f = forward_full(layers, ln_f_w, ln_f_b, wte, wpe, d, n_layers, ids)
                logits_a, stats = forward_direction_aware(
                    layers, ln_f_w, ln_f_b, wte, wpe, d, n_layers, ids, approx, cfg)
                
                pf_f = softmax(logits_f[-1])
                pf_a = softmax(logits_a[-1])
                kl = np.sum(pf_f * np.log(pf_f / (pf_a + 1e-10) + 1e-10))
                top1 = np.argmax(logits_f[-1]) == np.argmax(logits_a[-1])
                t5f = set(np.argsort(logits_f[-1])[-5:])
                t5a = set(np.argsort(logits_a[-1])[-5:])
                
                kls.append(float(kl))
                top1s.append(bool(top1))
                top5s.append(len(t5f & t5a) / 5)
                skips.append(float(stats['approx'] / max(stats['total'], 1)))
                
                full_total = stats['total'] * full_bytes_per_call
                bytes_used.append(float(stats['bytes'] / max(full_total, 1)))
            
            avg_bw_savings = 1 - np.mean(bytes_used)
            r_factor = 1 / (1 - avg_bw_savings) if avg_bw_savings < 0.99 else 99
            
            print(f"  {config_name:>15} | {np.mean(kls):7.4f} | {np.mean(top1s):4.0%} | "
                  f"{np.mean(top5s):4.0%} | {np.mean(skips):4.0%} | "
                  f"{avg_bw_savings:5.1%} | {r_factor:5.2f}")
    
    print(f"\n{'='*70}")
    print("KEY COMPARISON: v1.0 vs v1.1 direction-aware")
    print(f"{'='*70}")
    
    # Direct comparison at k=192 (v1.0's best k)
    k = 192
    approx = build_data_aware(train_data, n_layers, d, k)
    quality = measure_per_layer(test_data, train_data, n_layers, approx, k)
    test_q = [r for r in quality if r['split'] == 'test']
    
    # Build configs with multiple skip fractions
    print(f"\n  k={k}, data_aware SVD")
    print(f"  {'Config':>25} | {'KL':>7} | {'Top-1':>5} | {'Top-5':>5} | {'Skip':>5} | {'BW':>5} | {'R':>5}")
    print(f"  {'-'*25}-+-{'-'*7}-+-{'-'*5}-+-{'-'*5}-+-{'-'*5}-+-{'-'*5}-+-{'-'*5}")
    
    # All layers + confidence at multiple thresholds
    for skip_frac_label, pct in [('skip_bottom_10%', 10), ('skip_bottom_25%', 25), 
                                   ('skip_bottom_50%', 50), ('skip_bottom_75%', 75)]:
        cfg = {}
        for l in range(n_layers):
            tr = next(r for r in quality if r['split'] == 'train' and r['layer'] == l)
            corr = next(r for r in test_q if r['layer'] == l)['conf_corr']
            if corr < 0:
                threshold = float(np.percentile(
                    [mlp_data_aware(np.array(train_data[l]['ln_in'][i]), approx[l])[1]
                     for i in range(len(train_data[l]['ln_in']))], pct))
                direction = -1
            else:
                threshold = float(np.percentile(
                    [mlp_data_aware(np.array(train_data[l]['ln_in'][i]), approx[l])[1]
                     for i in range(len(train_data[l]['ln_in']))], 100 - pct))
                direction = +1
            cfg[l] = {'use_approx': True, 'conf_threshold': threshold, 'conf_direction': direction}
        
        kls, top1s, top5s, skips, bw_savs = [], [], [], [], []
        for text in TEST_TEXTS:
            inputs = tokenizer(text, return_tensors="pt")
            ids = inputs["input_ids"][0].numpy()
            lf = forward_full(layers, ln_f_w, ln_f_b, wte, wpe, d, n_layers, ids)
            la, st = forward_direction_aware(layers, ln_f_w, ln_f_b, wte, wpe, d, n_layers, ids, approx, cfg)
            pf_f, pf_a = softmax(lf[-1]), softmax(la[-1])
            kl = np.sum(pf_f * np.log(pf_f / (pf_a + 1e-10) + 1e-10))
            kls.append(float(kl))
            top1s.append(bool(np.argmax(lf[-1]) == np.argmax(la[-1])))
            t5f = set(np.argsort(lf[-1])[-5:])
            t5a = set(np.argsort(la[-1])[-5:])
            top5s.append(len(t5f & t5a) / 5)
            skips.append(float(st['approx'] / max(st['total'], 1)))
            full_t = st['total'] * full_bytes_per_call
            bw_savs.append(1 - float(st['bytes'] / max(full_t, 1)))
        
        avg_bw = np.mean(bw_savs)
        r = 1 / (1 - avg_bw) if avg_bw < 0.99 else 99
        print(f"  {'all+' + skip_frac_label:>25} | {np.mean(kls):7.4f} | {np.mean(top1s):4.0%} | "
              f"{np.mean(top5s):4.0%} | {np.mean(skips):4.0%} | {avg_bw:4.0%} | {r:5.2f}")
    
    print()


if __name__ == "__main__":
    main()
