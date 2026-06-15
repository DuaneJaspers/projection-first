#!/usr/bin/env python3
"""
Projection First: Full Two-Stage Inference Pipeline
====================================================
Implements the complete pipeline:

1. OFFLINE: For each MLP layer, compute:
   - Low-rank approximation (W_map, P_k) at chosen rank k
   - Error predictor: linear function g(x) → predicted ||y_exact - y_approx||
   - Threshold: cos_sim threshold for "reliable" approximation

2. ONLINE: For each token, for each layer:
   Stage 1 (cheap): Read compressed weights (2dk × FP32)
     → Compute y_approx = W_map @ P_k^T @ x
     → Predict confidence: g(x) → predicted error
   Stage 2 (full, conditional): If predicted error > threshold
     → Read full MLP weights (2 × d × 4d × FP32)
     → Compute y_exact = W_proj^T @ GELU(W_fc^T @ x)
   Decision: Use y_approx if confident, y_exact otherwise

3. MEASURE: End-to-end quality (KL divergence of output logits),
   skip rate, bandwidth savings, R-factor improvement.
"""

import numpy as np
import torch
import json
import time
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


class ProjectionFirstModel:
    """
    Full Projection First inference model.
    Wraps a HuggingFace GPT-2 style model and adds two-stage MLP computation.
    """

    def __init__(self, model_name, target_cos_sim=0.99, calibration_texts=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
        self.model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        self.d = self.model.config.n_embd
        self.n_layers = self.model.config.n_layer
        self.d_intermediate = self.model.config.n_inner or 4 * self.d
        self.target_cos_sim = target_cos_sim
        
        # Extract weights
        self._extract_weights()
        
        # Build approximation
        if calibration_texts is None:
            calibration_texts = [
                "The quick brown fox jumps over the lazy dog and runs through",
                "In machine learning, a neural network consists of layers",
                "def fibonacci(n): return n if n < 2 else fibonacci(n-1)",
                "The capital of France is Paris and the capital of Japan is",
                "Once upon a time in a galaxy far far away there lived a",
                "The weather today is sunny with a chance of rain in the",
                "She opened the door and saw a beautiful garden filled with",
                "To be or not to be that is the question whether tis nobler",
                "The square root of 144 is 12 and the square root of 169 is",
                "Artificial intelligence will transform the future of work",
                "Quantum mechanics describes the behavior of particles at",
                "The stock market crashed in 1929 leading to the Depression",
                "Photosynthesis converts sunlight into chemical energy through",
                "The Roman Empire fell in 476 AD after centuries of decline",
                "In distributed systems the CAP theorem states you can only",
                "The chemical formula for water is H2O and for CO2 is",
                "Machine learning models can be supervised or unsupervised",
                "The Great Wall of China stretches for thousands of km",
                "Climate change is caused by greenhouse gas accumulation",
                "The human brain contains approximately 86 billion neurons",
            ]
        
        self._calibrate(calibration_texts)
    
    def _extract_weights(self):
        """Extract all transformer weights as numpy arrays."""
        named = dict(self.model.named_parameters())
        self.layers = []
        
        for l in range(self.n_layers):
            prefix = f"transformer.h.{l}."
            layer = {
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
            }
            self.layers.append(layer)
        
        # Final layer norm + lm head
        self.ln_f_w = named['transformer.ln_f.weight'].detach().numpy()
        self.ln_f_b = named['transformer.ln_f.bias'].detach().numpy()
        # GPT-2 ties embeddings with lm_head
        self.wte = self.model.transformer.wte.weight.detach().numpy()  # [vocab, d]
        self.wpe = self.model.transformer.wpe.weight.detach().numpy()  # [max_pos, d]
    
    def _calibrate(self, texts):
        """Build low-rank approximation and error predictor for each MLP layer."""
        print(f"Calibrating on {len(texts)} texts...")
        
        # Split into train/test for honest error predictor evaluation
        n_train = int(len(texts) * 0.7)
        train_texts = texts[:n_train]
        test_texts = texts[n_train:]
        
        # Collect calibration data (train + test separately)
        def collect(text_list):
            data = {l: {'ln': [], 'out': [], 'res': []} for l in range(self.n_layers)}
            with torch.no_grad():
                for text in text_list:
                    inputs = self.tokenizer(text, return_tensors="pt")
                    input_ids = inputs["input_ids"]
                    outputs = self.model(input_ids, output_hidden_states=True)
                    hs = outputs.hidden_states
                    for t in range(input_ids.shape[1]):
                        for l in range(self.n_layers):
                            x_res = hs[l][0, t].numpy()
                            x_ln = layer_norm(x_res, self.layers[l]['ln_2_w'], self.layers[l]['ln_2_b'])
                            y_full = gelu(x_ln @ self.layers[l]['mlp_fc_w'] + self.layers[l]['mlp_fc_b']) @ self.layers[l]['mlp_proj_w'] + self.layers[l]['mlp_proj_b']
                            data[l]['res'].append(x_res)
                            data[l]['ln'].append(x_ln)
                            data[l]['out'].append(y_full)
            return data
        
        train_data = collect(train_texts)
        
        # Build approximation per layer
        self.approx = {}
        self.compression_stats = []
        
        for l in range(self.n_layers):
            X = np.array(train_data[l]['ln'])       # [N, d] — LN outputs
            Y = np.array(train_data[l]['out'])       # [N, d] — MLP outputs
            X_res = np.array(train_data[l]['res'])   # [N, d] — residual stream
            N = X.shape[0]
            
            # SVD of Y to find output subspace
            Y_centered = Y - Y.mean(axis=0)
            U_y, S_y, Vt_y = np.linalg.svd(Y_centered, full_matrices=False)
            
            # Try multiple ranks, pick best quality-weighted compression
            candidates = []
            for k_frac in [0.06, 0.12, 0.25, 0.50]:
                k = max(1, int(k_frac * self.d))
                k = min(k, len(S_y), self.d - 1)
                
                P_k = Vt_y[:k].T  # [d, k]
                Y_latent = Y_centered @ P_k  # [N, k]
                
                # Learn map from X to latent (ridge regression)
                lam = 1.0
                W_map = np.linalg.solve(X.T @ X + lam * np.eye(self.d), X.T @ Y_latent)
                
                Y_approx = X @ W_map @ P_k.T + Y.mean(axis=0)
                
                cos_sims = np.array([
                    np.dot(Y[i], Y_approx[i]) / (np.linalg.norm(Y[i]) * np.linalg.norm(Y_approx[i]) + 1e-8)
                    for i in range(N)
                ])
                frac_good = float(np.mean(cos_sims > self.target_cos_sim))
                mean_cos = float(np.mean(cos_sims))
                
                full_bytes = self.d * self.d_intermediate * 4 * 2
                approx_bytes = (self.d * k + k * self.d + k) * 4
                compression = full_bytes / approx_bytes
                
                candidates.append({
                    'k': k, 'k_frac': k_frac, 'W_map': W_map, 'P_k': P_k,
                    'Y_mean': Y.mean(axis=0), 'compression': compression,
                    'full_bytes': full_bytes, 'approx_bytes': approx_bytes,
                    'mean_cos_sim': mean_cos, 'frac_above_target': frac_good,
                    # Score: quality × log(compression) — prefer high quality + good compression
                    'score': frac_good * np.log10(compression) if frac_good > 0.1 else -1,
                })
            
            # Pick best candidate by score, prefer higher frac_good if scores are close
            best = max(candidates, key=lambda c: c['score'])
            
            # Build error predictor using TRAIN data
            Y_approx_best = X @ best['W_map'] @ best['P_k'].T + best['Y_mean']
            errors = np.linalg.norm(Y - Y_approx_best, axis=1)
            X_conf = np.column_stack([X_res, np.ones(N)])
            lam_conf = 1.0
            w_conf = np.linalg.solve(
                X_conf.T @ X_conf + lam_conf * np.eye(self.d + 1),
                X_conf.T @ errors
            )
            
            # Evaluate predictor on TEST data (honest correlation)
            test_corr = None
            if len(test_texts) > 0:
                test_data = collect(test_texts)
                X_test = np.array(test_data[l]['ln'])
                Y_test = np.array(test_data[l]['out'])
                X_res_test = np.array(test_data[l]['res'])
                Y_approx_test = X_test @ best['W_map'] @ best['P_k'].T + best['Y_mean']
                errors_test = np.linalg.norm(Y_test - Y_approx_test, axis=1)
                X_conf_test = np.column_stack([X_res_test, np.ones(len(X_res_test))])
                predicted_test = X_conf_test @ w_conf
                if np.std(errors_test) > 1e-8 and np.std(predicted_test) > 1e-8:
                    test_corr = float(np.corrcoef(predicted_test, errors_test)[0, 1])
                else:
                    test_corr = 0.0
                # Also measure test cos_sim
                cos_test = np.array([
                    np.dot(Y_test[i], Y_approx_test[i]) / 
                    (np.linalg.norm(Y_test[i]) * np.linalg.norm(Y_approx_test[i]) + 1e-8)
                    for i in range(len(Y_test))
                ])
                best['test_frac_above_target'] = float(np.mean(cos_test > self.target_cos_sim))
                best['test_mean_cos_sim'] = float(np.mean(cos_test))
            else:
                best['test_frac_above_target'] = best['frac_above_target']
                best['test_mean_cos_sim'] = best['mean_cos_sim']
            
            best['w_conf'] = w_conf
            best['error_predictor_corr'] = test_corr if test_corr else 0.0
            
            self.approx[l] = best
            self.compression_stats.append({
                'layer': l,
                'k': best['k'],
                'k_frac': best['k_frac'],
                'compression': float(best['compression']),
                'mean_cos_sim': best['mean_cos_sim'],
                'test_mean_cos_sim': best.get('test_mean_cos_sim', best['mean_cos_sim']),
                'frac_above_target': best['frac_above_target'],
                'test_frac_above_target': best.get('test_frac_above_target', best['frac_above_target']),
                'error_predictor_corr': best['error_predictor_corr'],
                'score': best['score'],
            })
            
            tc = best.get('test_mean_cos_sim', best['mean_cos_sim'])
            tf = best.get('test_frac_above_target', best['frac_above_target'])
            print(f"  Layer {l}: k={best['k']} ({best['k_frac']:.0%}), "
                  f"compression={best['compression']:.1f}x, "
                  f"train_cos={best['mean_cos_sim']:.4f}, "
                  f"test_cos={tc:.4f}, "
                  f"test_frac>{self.target_cos_sim}={tf:.0%}, "
                  f"err_pred_corr={best['error_predictor_corr']:.2f}")
    
    def forward_full(self, input_ids_np):
        """Full reference forward pass (baseline). Returns logits."""
        seq_len = len(input_ids_np)
        
        # Embedding
        x = self.wte[input_ids_np] + self.wpe[:seq_len]  # [seq, d]
        
        # Transformer layers
        for l in range(self.n_layers):
            layer = self.layers[l]
            
            # Attention (simplified: full self-attention)
            x_ln1 = layer_norm(x, layer['ln_1_w'], layer['ln_1_b'])
            qkv = x_ln1 @ layer['c_attn_w'] + layer['c_attn_b']  # [seq, 3d]
            q, k, v = qkv[:, :self.d], qkv[:, self.d:2*self.d], qkv[:, 2*self.d:]
            
            # Scaled dot-product attention
            scores = q @ k.T / np.sqrt(self.d)  # [seq, seq]
            # Causal mask
            mask = np.triu(np.ones((seq_len, seq_len)), k=1) * -1e10
            scores = scores + mask
            attn = softmax(scores)
            attn_out = attn @ v  # [seq, d]
            attn_out = attn_out @ layer['c_attn_proj_w'] + layer['c_attn_proj_b']
            x = x + attn_out
            
            # MLP (full)
            x_ln2 = layer_norm(x, layer['ln_2_w'], layer['ln_2_b'])
            mlp_out = gelu(x_ln2 @ layer['mlp_fc_w'] + layer['mlp_fc_b']) @ layer['mlp_proj_w'] + layer['mlp_proj_b']
            x = x + mlp_out
        
        # Final layer norm + LM head
        x = layer_norm(x, self.ln_f_w, self.ln_f_b)
        logits = x @ self.wte.T  # [seq, vocab]
        
        return logits
    
    def forward_projection_first(self, input_ids_np, error_threshold=None):
        """
        Projection First forward pass.
        Uses cheap MLP approximation when confident, falls back to full MLP.
        
        Returns logits + stats (skip rate, bytes read).
        """
        seq_len = len(input_ids_np)
        
        # Stats
        mlp_calls = 0
        mlp_full_calls = 0
        mlp_approx_calls = 0
        total_mlp_bytes = 0
        
        # Embedding
        x = self.wte[input_ids_np] + self.wpe[:seq_len]  # [seq, d]
        
        # Transformer layers
        for l in range(self.n_layers):
            layer = self.layers[l]
            approx = self.approx[l]
            
            # Attention (same as full — we only optimize MLP)
            x_ln1 = layer_norm(x, layer['ln_1_w'], layer['ln_1_b'])
            qkv = x_ln1 @ layer['c_attn_w'] + layer['c_attn_b']
            q, k_vec, v = qkv[:, :self.d], qkv[:, self.d:2*self.d], qkv[:, 2*self.d:]
            scores = q @ k_vec.T / np.sqrt(self.d)
            mask = np.triu(np.ones((seq_len, seq_len)), k=1) * -1e10
            scores = scores + mask
            attn = softmax(scores)
            attn_out = attn @ v
            attn_out = attn_out @ layer['c_attn_proj_w'] + layer['c_attn_proj_b']
            x = x + attn_out
            
            # MLP: Two-stage (Projection First)
            x_ln2 = layer_norm(x, layer['ln_2_w'], layer['ln_2_b'])
            
            # Stage 1: Cheap path (read compressed weights)
            # y_approx = x_ln2 @ W_map @ P_k.T + Y_mean
            approx_bytes_this = 0
            for t in range(seq_len):
                xt = x_ln2[t]
                y_approx = xt @ approx['W_map'] @ approx['P_k'].T + approx['Y_mean']
                
                # Confidence: predict error from residual stream
                x_conf = np.append(x[t], 1.0)
                predicted_error = x_conf @ approx['w_conf']
                
                # Decision: use threshold or fixed
                use_approx = True
                if error_threshold is not None:
                    use_approx = predicted_error < error_threshold
                
                mlp_calls += 1
                if use_approx:
                    mlp_approx_calls += 1
                    total_mlp_bytes += approx['approx_bytes']
                    x[t] = x[t] + y_approx
                else:
                    mlp_full_calls += 1
                    total_mlp_bytes += approx['full_bytes']
                    y_full = gelu(xt @ layer['mlp_fc_w'] + layer['mlp_fc_b']) @ layer['mlp_proj_w'] + layer['mlp_proj_b']
                    x[t] = x[t] + y_full
        
        # Final layer norm + LM head
        x = layer_norm(x, self.ln_f_w, self.ln_f_b)
        logits = x @ self.wte.T
        
        stats = {
            'mlp_calls': mlp_calls,
            'mlp_approx_calls': mlp_approx_calls,
            'mlp_full_calls': mlp_full_calls,
            'skip_rate': mlp_approx_calls / mlp_calls if mlp_calls > 0 else 0,
            'total_mlp_bytes': total_mlp_bytes,
        }
        
        return logits, stats
    
    def evaluate(self, test_texts, error_thresholds=None):
        """Evaluate Projection First vs baseline on test texts."""
        if error_thresholds is None:
            error_thresholds = [None]  # None = always use approx
            error_thresholds = [0.5, 1.0, 2.0, 5.0, 10.0, 1000.0]  # from conservative to aggressive
        
        results = []
        
        for text in test_texts:
            inputs = self.tokenizer(text, return_tensors="pt")
            input_ids = inputs["input_ids"][0].numpy()
            
            # Full baseline
            logits_full = self.forward_full(input_ids)
            probs_full = softmax(logits_full[-1])  # last token prediction
            
            for threshold in error_thresholds:
                logits_pf, stats = self.forward_projection_first(input_ids, error_threshold=threshold)
                probs_pf = softmax(logits_pf[-1])
                
                # Quality metrics
                # 1. KL divergence of next-token distribution
                kl = np.sum(probs_full * np.log(probs_full / (probs_pf + 1e-10) + 1e-10))
                
                # 2. Top-1 agreement (did the predicted token change?)
                top1_full = np.argmax(logits_full[-1])
                top1_pf = np.argmax(logits_pf[-1])
                top1_match = (top1_full == top1_pf)
                
                # 3. Top-5 overlap
                top5_full = set(np.argsort(logits_full[-1])[-5:])
                top5_pf = set(np.argsort(logits_pf[-1])[-5:])
                top5_overlap = len(top5_full & top5_pf) / 5
                
                results.append({
                    'text': text[:50],
                    'threshold': threshold,
                    'kl_divergence': float(kl),
                    'top1_match': bool(top1_match),
                    'top5_overlap': float(top5_overlap),
                    'skip_rate': float(stats['skip_rate']),
                    'mlp_bytes': int(stats['total_mlp_bytes']),
                })
        
        return results


if __name__ == "__main__":
    import sys
    
    model_name = sys.argv[1] if len(sys.argv) > 1 else "distilgpt2"
    
    test_texts = [
        "The quick brown fox jumps over the lazy dog",
        "In machine learning, a neural network consists of",
        "The capital of France is Paris and the capital of",
        "She opened the door and saw a beautiful",
        "To be or not to be that is the",
        "The weather today is sunny with a chance of",
        "Artificial intelligence will transform the future of",
        "The square root of 144 is",
        "Once upon a time in a galaxy far far away",
        "Quantum mechanics describes the behavior of particles",
    ]
    
    print(f"\nBuilding Projection First model: {model_name}")
    print(f"Target cosine similarity: 0.99")
    
    pf = ProjectionFirstModel(model_name, target_cos_sim=0.99)
    
    print(f"\n{'='*70}")
    print("EVALUATION: Projection First vs Full Model")
    print(f"{'='*70}")
    
    # Test multiple error thresholds
    thresholds = [0.1, 0.5, 1.0, 2.0, 5.0, 1000.0]
    
    for threshold in thresholds:
        results = pf.evaluate(test_texts, error_thresholds=[threshold])
        
        avg_kl = np.mean([r['kl_divergence'] for r in results])
        avg_top1 = np.mean([r['top1_match'] for r in results])
        avg_top5 = np.mean([r['top5_overlap'] for r in results])
        avg_skip = np.mean([r['skip_rate'] for r in results])
        avg_bytes = np.mean([r['mlp_bytes'] for r in results])
        
        # Full model bytes for comparison
        full_bytes_per_text = pf.n_layers * pf.d * pf.d_intermediate * 4 * 2 * len(test_texts[0].split())
        
        label = f"threshold={threshold}" if threshold < 1000 else "ALWAYS APPROX"
        print(f"\n  {label}:")
        print(f"    Avg KL divergence:  {avg_kl:.4f}")
        print(f"    Top-1 match rate:   {avg_top1:.0%}")
        print(f"    Top-5 overlap:      {avg_top5:.0%}")
        print(f"    MLP skip rate:      {avg_skip:.0%}")
        print(f"    MLP bytes read:     {avg_bytes:,.0f} (full would be {full_bytes_per_text:,.0f})")
        if avg_bytes > 0:
            bandwidth_savings = 1 - avg_bytes / full_bytes_per_text
            print(f"    Bandwidth savings:  {bandwidth_savings:.0%}")
    
    # Also evaluate always-approx (no fallback)
    print(f"\n  ALWAYS APPROX (no fallback):")
    results_naive = pf.evaluate(test_texts, error_thresholds=[1000.0])
    avg_kl = np.mean([r['kl_divergence'] for r in results_naive])
    avg_top1 = np.mean([r['top1_match'] for r in results_naive])
    print(f"    Avg KL divergence: {avg_kl:.4f}")
    print(f"    Top-1 match rate:  {avg_top1:.0%}")
    
    # Save all results
    all_results = pf.evaluate(test_texts, error_thresholds=thresholds)
    import os
    os.makedirs("results", exist_ok=True)
    with open(f"results/evaluation_{model_name.replace('/', '_')}.json", "w") as f:
        json.dump({
            'model': model_name,
            'config': {
                'd': pf.d,
                'n_layers': pf.n_layers,
                'd_intermediate': pf.d_intermediate,
                'target_cos_sim': pf.target_cos_sim,
            },
            'compression_stats': pf.compression_stats,
            'evaluation': all_results,
        }, f, indent=2)
    print(f"\nSaved evaluation to results/evaluation_{model_name.replace('/', '_')}.json")
