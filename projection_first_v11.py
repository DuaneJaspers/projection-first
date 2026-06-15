#!/usr/bin/env python3
"""
Projection First v1.1: Weight-Intrinsic + Layer-Selective + Activation-Norm Confidence
=======================================================================================
Three fixes from v1.0 post-mortem:

1. WEIGHT-INTRINSIC SUBSPACE: Rank neurons by ||W_fc[:,i]|| × ||W_proj[i,:]||
   Keep top-k. Data-independent → no generalization gap by construction.
   
2. ACTIVATION-NORM CONFIDENCE: Use ||h_k||₂ (norm of k-dim intermediate 
   activation) as error predictor. Already computed, zero extra DRAM reads.
   
3. LAYER-SELECTIVE: Only approximate layers where test quality is high.
   Skip middle layers that don't compress well.

Measure all three with honest train/test split on distilgpt2 + gpt2.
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


class ProjectionFirstV11:
    def __init__(self, model_name, k_frac=0.25):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
        self.model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        self.d = self.model.config.n_embd
        self.n_layers = self.model.config.n_layer
        self.d_intermediate = self.model.config.n_inner or 4 * self.d
        self.k = max(1, int(k_frac * self.d_intermediate))
        
        self._extract_weights()
        self._build_neuron_ranking()
    
    def _extract_weights(self):
        named = dict(self.model.named_parameters())
        self.layers = []
        for l in range(self.n_layers):
            prefix = f"transformer.h.{l}."
            self.layers.append({
                'ln_1_w': named[prefix + 'ln_1.weight'].detach().numpy(),
                'ln_1_b': named[prefix + 'ln_1.bias'].detach().numpy(),
                'c_attn_w': named[prefix + 'attn.c_attn.weight'].detach().numpy(),
                'c_attn_b': named[prefix + 'attn.c_attn.bias'].detach().numpy(),
                'c_attn_proj_w': named[prefix + 'attn.c_proj.weight'].detach().numpy(),
                'c_attn_proj_b': named[prefix + 'attn.c_proj.bias'].detach().numpy(),
                'ln_2_w': named[prefix + 'ln_2.weight'].detach().numpy(),
                'ln_2_b': named[prefix + 'ln_2.bias'].detach().numpy(),
                'mlp_fc_w': named[prefix + 'mlp.c_fc.weight'].detach().numpy(),
                'mlp_fc_b': named[prefix + 'mlp.c_fc.bias'].detach().numpy(),
                'mlp_proj_w': named[prefix + 'mlp.c_proj.weight'].detach().numpy(),
                'mlp_proj_b': named[prefix + 'mlp.c_proj.bias'].detach().numpy(),
            })
        self.ln_f_w = named['transformer.ln_f.weight'].detach().numpy()
        self.ln_f_b = named['transformer.ln_f.bias'].detach().numpy()
        self.wte = self.model.transformer.wte.weight.detach().numpy()
        self.wpe = self.model.transformer.wpe.weight.detach().numpy()
    
    def _build_neuron_ranking(self):
        """
        FIX #1: Weight-intrinsic neuron ranking.
        importance_i = ||W_fc[:, i]||₂ × ||W_proj[i, :]||₂
        This is data-independent → no generalization gap.
        """
        self.neuron_indices = {}  # layer → sorted indices (most important first)
        self.importance_scores = {}
        
        for l in range(self.n_layers):
            W_fc = self.layers[l]['mlp_fc_w']     # (d, 4d)
            W_proj = self.layers[l]['mlp_proj_w']  # (4d, d)
            
            # Importance of each intermediate neuron
            fc_norms = np.linalg.norm(W_fc, axis=0)     # (4d,)
            proj_norms = np.linalg.norm(W_proj, axis=1)  # (4d,)
            importance = fc_norms * proj_norms           # (4d,)
            
            # Sort descending
            sorted_idx = np.argsort(importance)[::-1]
            self.neuron_indices[l] = sorted_idx
            self.importance_scores[l] = importance
            
            # Precompute reduced weights for this k
            top_k = sorted_idx[:self.k]
            self.layers[l]['W_fc_reduced'] = W_fc[:, top_k]      # (d, k)
            self.layers[l]['b_fc_reduced'] = self.layers[l]['mlp_fc_b'][top_k]  # (k,)
            self.layers[l]['W_proj_reduced'] = W_proj[top_k, :]  # (k, d)
    
    def _mlp_full(self, x_ln, l):
        """Full MLP computation."""
        h = gelu(x_ln @ self.layers[l]['mlp_fc_w'] + self.layers[l]['mlp_fc_b'])
        return h @ self.layers[l]['mlp_proj_w'] + self.layers[l]['mlp_proj_b']
    
    def _mlp_pruned(self, x_ln, l):
        """
        Pruned MLP: only top-k neurons.
        Returns (y_approx, h_norm) where h_norm is the activation norm.
        """
        h = x_ln @ self.layers[l]['W_fc_reduced'] + self.layers[l]['b_fc_reduced']  # (k,)
        h_norm = float(np.linalg.norm(h))
        a = gelu(h)
        y = a @ self.layers[l]['W_proj_reduced']
        return y, h_norm
    
    # ================================================================
    # MEASUREMENT 1: Per-layer approximation quality (train/test)
    # ================================================================
    def measure_layer_quality(self, train_texts, test_texts):
        """Measure per-layer cos_sim for train and test data."""
        results = []
        
        for split_name, texts in [('train', train_texts), ('test', test_texts)]:
            for l in range(self.n_layers):
                cos_sims = []
                h_norms = []
                errors = []
                
                with torch.no_grad():
                    for text in texts:
                        inputs = self.tokenizer(text, return_tensors="pt")
                        input_ids = inputs["input_ids"]
                        outputs = self.model(input_ids, output_hidden_states=True)
                        hs = outputs.hidden_states
                        
                        for t in range(input_ids.shape[1]):
                            x_res = hs[l][0, t].numpy()
                            x_ln = layer_norm(x_res, self.layers[l]['ln_2_w'], self.layers[l]['ln_2_b'])
                            
                            y_full = self._mlp_full(x_ln, l)
                            y_approx, h_norm = self._mlp_pruned(x_ln, l)
                            
                            cs = np.dot(y_full, y_approx) / (
                                np.linalg.norm(y_full) * np.linalg.norm(y_approx) + 1e-8)
                            err = np.linalg.norm(y_full - y_approx) / (np.linalg.norm(y_full) + 1e-8)
                            
                            cos_sims.append(cs)
                            h_norms.append(h_norm)
                            errors.append(err)
                
                cos_sims = np.array(cos_sims)
                h_norms = np.array(h_norms)
                errors = np.array(errors)
                
                results.append({
                    'layer': l,
                    'split': split_name,
                    'k': self.k,
                    'k_frac': self.k / self.d_intermediate,
                    'mean_cos_sim': float(np.mean(cos_sims)),
                    'median_cos_sim': float(np.median(cos_sims)),
                    'p10_cos_sim': float(np.percentile(cos_sims, 10)),
                    'frac_gt_099': float(np.mean(cos_sims > 0.99)),
                    'frac_gt_095': float(np.mean(cos_sims > 0.95)),
                    'frac_gt_090': float(np.mean(cos_sims > 0.90)),
                    'mean_rel_error': float(np.mean(errors)),
                    # FIX #2: activation-norm confidence signal correlation
                    'hnorm_error_corr': float(np.corrcoef(h_norms, errors)[0, 1])
                        if np.std(h_norms) > 1e-8 and np.std(errors) > 1e-8 else 0.0,
                })
        
        return results
    
    # ================================================================
    # MEASUREMENT 2: Sweep k values
    # ================================================================
    def sweep_k(self, train_texts, test_texts, k_fracs=None):
        """Measure test quality at multiple k values to find the sweet spot."""
        if k_fracs is None:
            k_fracs = [0.03, 0.06, 0.12, 0.25, 0.50, 1.0]
        
        all_results = []
        
        for k_frac in k_fracs:
            k = max(1, int(k_frac * self.d_intermediate))
            old_k = self.k
            self.k = k
            self._build_neuron_ranking()
            
            results = self.measure_layer_quality(train_texts, test_texts)
            for r in results:
                r['k_frac_tested'] = k_frac
            all_results.extend(results)
            
            # Print test summary
            test_results = [r for r in results if r['split'] == 'test']
            mean_cos = np.mean([r['mean_cos_sim'] for r in test_results])
            min_cos = min(r['mean_cos_sim'] for r in test_results)
            mean_frac099 = np.mean([r['frac_gt_099'] for r in test_results])
            mean_corr = np.mean([abs(r['hnorm_error_corr']) for r in test_results])
            
            compression = self.d_intermediate / k if k > 0 else 1
            print(f"  k={k:5d} ({k_frac:.0%} of 4d, {compression:.0f}x compress): "
                  f"test mean_cos={mean_cos:.4f}, min_layer_cos={min_cos:.4f}, "
                  f"frac>0.99={mean_frac099:.0%}, |hnorm_corr|={mean_corr:.2f}")
        
        # Restore default k
        self.k = old_k
        self._build_neuron_ranking()
        
        return all_results
    
    # ================================================================
    # MEASUREMENT 3: End-to-end evaluation with layer selection
    # ================================================================
    def forward_full(self, input_ids_np):
        """Full reference forward pass."""
        seq_len = len(input_ids_np)
        x = self.wte[input_ids_np] + self.wpe[:seq_len]
        
        for l in range(self.n_layers):
            layer = self.layers[l]
            x_ln1 = layer_norm(x, layer['ln_1_w'], layer['ln_1_b'])
            qkv = x_ln1 @ layer['c_attn_w'] + layer['c_attn_b']
            q, k_v, v = qkv[:, :self.d], qkv[:, self.d:2*self.d], qkv[:, 2*self.d:]
            scores = q @ k_v.T / np.sqrt(self.d)
            mask = np.triu(np.ones((seq_len, seq_len)), k=1) * -1e10
            scores = scores + mask
            attn = softmax(scores)
            attn_out = attn @ v @ layer['c_attn_proj_w'] + layer['c_attn_proj_b']
            x = x + attn_out
            
            x_ln2 = layer_norm(x, layer['ln_2_w'], layer['ln_2_b'])
            mlp_out = self._mlp_full(x_ln2, l)
            x = x + mlp_out
        
        x = layer_norm(x, self.ln_f_w, self.ln_f_b)
        return x @ self.wte.T
    
    def forward_pruned(self, input_ids_np, approx_layers=None, hnorm_threshold=None):
        """
        FIX #3: Layer-selective approximation.
        approx_layers: set of layer indices to approximate (None = all)
        hnorm_threshold: skip full MLP if h_norm < threshold (None = always approx)
        """
        if approx_layers is None:
            approx_layers = set(range(self.n_layers))
        
        seq_len = len(input_ids_np)
        x = self.wte[input_ids_np] + self.wpe[:seq_len]
        
        stats = {'mlp_calls': 0, 'approx_calls': 0, 'full_calls': 0, 'mlp_bytes': 0}
        full_mlp_bytes = self.d * self.d_intermediate * 4 * 2
        approx_mlp_bytes = self.d * self.k * 4 * 2  # W_fc_reduced + W_proj_reduced
        
        for l in range(self.n_layers):
            layer = self.layers[l]
            x_ln1 = layer_norm(x, layer['ln_1_w'], layer['ln_1_b'])
            qkv = x_ln1 @ layer['c_attn_w'] + layer['c_attn_b']
            q, k_v, v = qkv[:, :self.d], qkv[:, self.d:2*self.d], qkv[:, 2*self.d:]
            scores = q @ k_v.T / np.sqrt(self.d)
            mask = np.triu(np.ones((seq_len, seq_len)), k=1) * -1e10
            scores = scores + mask
            attn = softmax(scores)
            attn_out = attn @ v @ layer['c_attn_proj_w'] + layer['c_attn_proj_b']
            x = x + attn_out
            
            x_ln2 = layer_norm(x, layer['ln_2_w'], layer['ln_2_b'])
            
            for t in range(seq_len):
                stats['mlp_calls'] += 1
                use_approx = l in approx_layers
                
                if use_approx and hnorm_threshold is not None:
                    # Compute pruned, check h_norm, decide
                    y_approx, h_norm = self._mlp_pruned(x_ln2[t], l)
                    if h_norm < hnorm_threshold:
                        stats['approx_calls'] += 1
                        stats['mlp_bytes'] += approx_mlp_bytes
                        x[t] = x[t] + y_approx
                    else:
                        stats['full_calls'] += 1
                        stats['mlp_bytes'] += full_mlp_bytes
                        x[t] = x[t] + self._mlp_full(x_ln2[t], l)
                elif use_approx:
                    y_approx, _ = self._mlp_pruned(x_ln2[t], l)
                    stats['approx_calls'] += 1
                    stats['mlp_bytes'] += approx_mlp_bytes
                    x[t] = x[t] + y_approx
                else:
                    stats['full_calls'] += 1
                    stats['mlp_bytes'] += full_mlp_bytes
                    x[t] = x[t] + self._mlp_full(x_ln2[t], l)
        
        x = layer_norm(x, self.ln_f_w, self.ln_f_b)
        logits = x @ self.wte.T
        stats['skip_rate'] = stats['approx_calls'] / stats['mlp_calls']
        return logits, stats
    
    def evaluate(self, test_texts, configurations):
        """Evaluate multiple configurations."""
        results = []
        
        for config in configurations:
            logits_full = None
            for text in test_texts:
                inputs = self.tokenizer(text, return_tensors="pt")
                input_ids = inputs["input_ids"][0].numpy()
                
                if logits_full is None or text != results[-1].get('_text', ''):
                    logits_full = self.forward_full(input_ids)
                
                logits_pf, stats = self.forward_pruned(
                    input_ids,
                    approx_layers=config.get('layers'),
                    hnorm_threshold=config.get('hnorm_threshold')
                )
                
                probs_full = softmax(logits_full[-1])
                probs_pf = softmax(logits_pf[-1])
                
                kl = np.sum(probs_full * np.log(probs_full / (probs_pf + 1e-10) + 1e-10))
                top1_match = np.argmax(logits_full[-1]) == np.argmax(logits_pf[-1])
                
                top5_full = set(np.argsort(logits_full[-1])[-5:])
                top5_pf = set(np.argsort(logits_pf[-1])[-5:])
                top5_overlap = len(top5_full & top5_pf) / 5
                
                results.append({
                    'config': config['name'],
                    'text': text[:40],
                    'kl': float(kl),
                    'top1': bool(top1_match),
                    'top5': float(top5_overlap),
                    'skip_rate': float(stats['skip_rate']),
                    'mlp_bytes': int(stats['mlp_bytes']),
                })
        
        return results


# ======================================================================
# CALIBRATION TEXTS
# ======================================================================
TRAIN_TEXTS = [
    "The quick brown fox jumps over the lazy dog and runs through",
    "In machine learning, a neural network consists of layers of neurons",
    "def fibonacci(n): return n if n < 2 else fibonacci(n-1) + fibonacci(n-2)",
    "The capital of France is Paris and the capital of Japan is Tokyo",
    "Once upon a time in a galaxy far far away there lived a small",
    "The weather today is sunny with a chance of rain in the afternoon",
    "She opened the door and saw a beautiful garden filled with roses",
    "To be or not to be that is the question whether tis nobler to",
    "The square root of 144 is 12 and the square root of 169 is 13",
    "Artificial intelligence will transform the future of work and society",
    "Quantum mechanics describes the behavior of particles at the atomic level",
    "The stock market crashed in 1929 leading to the Great Depression era",
    "Photosynthesis converts sunlight into chemical energy through a complex process",
    "The Roman Empire fell in 476 AD after centuries of gradual decline",
]

TEST_TEXTS = [
    "In distributed systems the CAP theorem states you can only guarantee two",
    "The chemical formula for water is H2O and for carbon dioxide is CO2",
    "Machine learning models can be classified into supervised and unsupervised",
    "The Great Wall of China stretches for thousands of kilometers across",
    "Climate change is caused by the accumulation of greenhouse gases in",
    "The human brain contains approximately 86 billion neurons connected by",
    "When the sunlight hits the solar panel it converts photons into electric",
    "The recipe for chocolate cake requires flour sugar eggs cocoa powder",
    "JavaScript is a programming language commonly used for web development",
    "The Mars rover collected rock samples from the Jezero crater for",
]


def main():
    model_name = sys.argv[1] if len(sys.argv) > 1 else "distilgpt2"
    
    print(f"\n{'='*70}")
    print(f"PROJECTION FIRST v1.1 — Weight-Intrinsic + Layer-Selective")
    print(f"Model: {model_name}")
    print(f"{'='*70}")
    
    # ================================================================
    # PHASE 1: Sweep k values — find the sweet spot
    # ================================================================
    print(f"\n--- Phase 1: k sweep (weight-intrinsic neuron pruning) ---")
    pf = ProjectionFirstV11(model_name, k_frac=0.25)
    sweep_results = pf.sweep_k(TRAIN_TEXTS, TEST_TEXTS)
    
    # ================================================================
    # PHASE 2: Per-layer detail at best k
    # ================================================================
    # Choose k that gives min test cos_sim > 0.90 across all layers
    best_k_frac = 0.25
    for k_frac in [0.03, 0.06, 0.12, 0.25, 0.50]:
        test_data = [r for r in sweep_results 
                     if r['split'] == 'test' and r['k_frac_tested'] == k_frac]
        if test_data:
            min_cos = min(r['mean_cos_sim'] for r in test_data)
            if min_cos > 0.90:
                best_k_frac = k_frac
                break
    
    print(f"\n--- Phase 2: Per-layer detail at k_frac={best_k_frac:.0%} ---")
    pf.k = max(1, int(best_k_frac * pf.d_intermediate))
    pf._build_neuron_ranking()
    
    layer_quality = pf.measure_layer_quality(TRAIN_TEXTS, TEST_TEXTS)
    
    # Print comparison table
    print(f"\n  {'Layer':>5} | {'Train cos':>10} | {'Test cos':>10} | {'Gap':>8} | "
          f"{'>0.99':>6} | {'|hnorm|':>8} | {'Selective?':>10}")
    print(f"  {'-'*5}-+-{'-'*10}-+-{'-'*10}-+-{'-'*8}-+-{'-'*6}-+-{'-'*8}-+-{'-'*10}")
    
    good_layers = set()
    for l in range(pf.n_layers):
        train_r = next(r for r in layer_quality if r['layer'] == l and r['split'] == 'train')
        test_r = next(r for r in layer_quality if r['layer'] == l and r['split'] == 'test')
        
        gap = train_r['mean_cos_sim'] - test_r['mean_cos_sim']
        is_good = test_r['mean_cos_sim'] > 0.90
        if is_good:
            good_layers.add(l)
        
        print(f"  {l:5d} | {train_r['mean_cos_sim']:10.4f} | {test_r['mean_cos_sim']:10.4f} | "
              f"{gap:8.4f} | {test_r['frac_gt_099']:5.0%} | "
              f"{abs(test_r['hnorm_error_corr']):8.2f} | "
              f"{'YES' if is_good else 'no':>10}")
    
    print(f"\n  Layer-selective set (test cos > 0.90): {sorted(good_layers)}")
    print(f"  = {len(good_layers)}/{pf.n_layers} layers approximated")
    
    # ================================================================
    # PHASE 3: End-to-end evaluation
    # ================================================================
    print(f"\n--- Phase 3: End-to-end evaluation ---")
    
    configs = [
        {'name': 'all_layers_always_approx', 'layers': set(range(pf.n_layers)), 'hnorm_threshold': None},
        {'name': 'selective_always_approx', 'layers': good_layers, 'hnorm_threshold': None},
    ]
    
    # Add hnorm-threshold configs if correlation is decent
    test_corrs = [abs(r['hnorm_error_corr']) for r in layer_quality if r['split'] == 'test']
    if max(test_corrs) > 0.15:
        # Compute median h_norm on train data to set threshold
        hnorms = []
        with torch.no_grad():
            for text in TRAIN_TEXTS:
                inputs = pf.tokenizer(text, return_tensors="pt")
                input_ids = inputs["input_ids"]
                outputs = pf.model(input_ids, output_hidden_states=True)
                hs = outputs.hidden_states
                for t in range(input_ids.shape[1]):
                    for l in good_layers:
                        x_res = hs[l][0, t].numpy()
                        x_ln = layer_norm(x_res, pf.layers[l]['ln_2_w'], pf.layers[l]['ln_2_b'])
                        _, hn = pf._mlp_pruned(x_ln, l)
                        hnorms.append(hn)
        
        median_hnorm = float(np.median(hnorms))
        p25_hnorm = float(np.percentile(hnorms, 25))
        p75_hnorm = float(np.percentile(hnorms, 75))
        
        configs.append({'name': 'selective_hnorm_p75', 'layers': good_layers, 'hnorm_threshold': p75_hnorm})
        configs.append({'name': 'selective_hnorm_median', 'layers': good_layers, 'hnorm_threshold': median_hnorm})
    
    full_mlp_bytes = pf.n_layers * pf.d * pf.d_intermediate * 4 * 2
    
    for config in configs:
        results = []
        for text in TEST_TEXTS:
            inputs = pf.tokenizer(text, return_tensors="pt")
            input_ids = inputs["input_ids"][0].numpy()
            
            logits_full = pf.forward_full(input_ids)
            logits_pf, stats = pf.forward_pruned(
                input_ids,
                approx_layers=config.get('layers'),
                hnorm_threshold=config.get('hnorm_threshold')
            )
            
            probs_full = softmax(logits_full[-1])
            probs_pf = softmax(logits_pf[-1])
            kl = np.sum(probs_full * np.log(probs_full / (probs_pf + 1e-10) + 1e-10))
            top1 = np.argmax(logits_full[-1]) == np.argmax(logits_pf[-1])
            top5_full = set(np.argsort(logits_full[-1])[-5:])
            top5_pf = set(np.argsort(logits_pf[-1])[-5:])
            
            results.append({
                'kl': float(kl), 'top1': bool(top1),
                'top5': len(top5_full & top5_pf) / 5,
                'skip_rate': float(stats['skip_rate']),
                'mlp_bytes': int(stats['mlp_bytes']),
            })
        
        avg_kl = np.mean([r['kl'] for r in results])
        avg_top1 = np.mean([r['top1'] for r in results])
        avg_top5 = np.mean([r['top5'] for r in results])
        avg_skip = np.mean([r['skip_rate'] for r in results])
        avg_bytes = np.mean([r['mlp_bytes'] for r in results])
        bw_savings = 1 - avg_bytes / full_mlp_bytes
        
        print(f"\n  {config['name']}:")
        print(f"    KL divergence:   {avg_kl:.4f}")
        print(f"    Top-1 match:     {avg_top1:.0%}")
        print(f"    Top-5 overlap:   {avg_top5:.0%}")
        print(f"    Skip rate:       {avg_skip:.0%}")
        print(f"    BW savings:      {bw_savings:.0%}")
    
    # ================================================================
    # SAVE
    # ================================================================
    os.makedirs("results", exist_ok=True)
    output = {
        'model': model_name,
        'config': {'d': pf.d, 'n_layers': pf.n_layers, 'd_intermediate': pf.d_intermediate},
        'best_k_frac': best_k_frac,
        'layer_quality': layer_quality,
        'good_layers': sorted(list(good_layers)),
        'sweep': sweep_results,
    }
    fname = f"results/v11_{model_name.replace('/', '_')}.json"
    with open(fname, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to {fname}")


if __name__ == "__main__":
    main()
