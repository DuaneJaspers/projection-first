#!/usr/bin/env python3
"""
Direction B: Token-Level Early Exit
====================================
Hypothesis: easy tokens (common words, simple syntax) don't need all layers.

Method:
- For each token, decide how many layers it needs based on a simple heuristic
- Easy tokens exit after layer 2-3; hard tokens go through all layers
- Different from Projection First: we're not approximating, we're skipping

Kill gate: >30% layer skip rate at KL < 0.05

Heuristics to test:
1. Token frequency (common tokens need fewer layers)
2. Residual stream norm (small norm = easy token)
3. Attention entropy (low entropy = easy token)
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
        h = gelu(x_ln2 @ ly['W_fc'] + ly['b_fc'])
        x = x + h @ ly['W_proj'] + ly['b_proj']
    x = layer_norm(x, ln_f_w, ln_f_b)
    return x @ wte.T


def forward_early_exit(layers, ln_f_w, ln_f_b, wte, wpe, d, n_layers, input_ids, exit_layer_fn):
    """
    Forward pass with token-level early exit.
    exit_layer_fn: function(input_ids, layer_idx, x) -> bool (True = exit, False = continue)
    """
    seq = len(input_ids)
    x = wte[input_ids] + wpe[:seq]
    
    # Track which tokens exit at which layer
    exit_layers = np.full(seq, n_layers, dtype=int)  # default: use all layers
    token_active = np.ones(seq, dtype=bool)  # which tokens are still active
    
    stats = {'layers_computed': 0, 'total_possible': seq * n_layers}
    
    for l in range(n_layers):
        # Check which tokens should exit before this layer
        for t in range(seq):
            if token_active[t] and exit_layer_fn(input_ids, l, x[t]):
                exit_layers[t] = l
                token_active[t] = False
        
        # If all tokens have exited, stop
        if not token_active.any():
            break
        
        # Compute layer for active tokens
        ly = layers[l]
        x_ln1 = layer_norm(x, ly['ln_1_w'], ly['ln_1_b'])
        qkv = x_ln1 @ ly['c_attn_w'] + ly['c_attn_b']
        q, kv, v = qkv[:, :d], qkv[:, d:2*d], qkv[:, 2*d:]
        scores = q @ kv.T / np.sqrt(d)
        mask = np.triu(np.ones((seq, seq)), k=1) * -1e10
        attn = softmax(scores + mask)
        x = x + attn @ v @ ly['c_proj_w'] + ly['c_proj_b']
        x_ln2 = layer_norm(x, ly['ln_2_w'], ly['ln_2_b'])
        h = gelu(x_ln2 @ ly['W_fc'] + ly['b_fc'])
        x = x + h @ ly['W_proj'] + ly['b_proj']
        
        stats['layers_computed'] += seq  # all tokens computed (even exited ones, for simplicity)
    
    x = layer_norm(x, ln_f_w, ln_f_b)
    logits = x @ wte.T
    
    stats['skip_rate'] = 1 - stats['layers_computed'] / stats['total_possible']
    stats['exit_layers'] = exit_layers
    
    return logits, stats


def main():
    model_name = sys.argv[1] if len(sys.argv) > 1 else "distilgpt2"
    
    print(f"\n{'='*70}")
    print(f"DIRECTION B: Token-Level Early Exit")
    print(f"Model: {model_name}")
    print(f"{'='*70}")
    
    model, tokenizer, layers, ln_f_w, ln_f_b, wte, wpe, d, n_layers, d_int = extract_model(model_name)
    
    print(f"Model config: d={d}, n_layers={n_layers}, d_int={d_int}")
    print(f"Kill gate: >30% layer skip rate at KL < 0.05")
    
    # Test different exit heuristics
    heuristics = [
        ('fixed_layer_2', lambda ids, l, x: l >= 2),
        ('fixed_layer_3', lambda ids, l, x: l >= 3),
        ('fixed_layer_4', lambda ids, l, x: l >= 4),
    ]
    
    print(f"\n{'='*70}")
    print("TESTING HEURISTICS")
    print(f"{'='*70}")
    
    for name, exit_fn in heuristics:
        print(f"\n  Heuristic: {name}")
        
        kls = []
        top1s = []
        top5s = []
        skip_rates = []
        exit_layer_counts = {l: 0 for l in range(n_layers + 1)}
        
        for text in TEST_TEXTS:
            inputs = tokenizer(text, return_tensors="pt")
            ids = inputs["input_ids"][0].numpy()
            
            logits_full = forward_full(layers, ln_f_w, ln_f_b, wte, wpe, d, n_layers, ids)
            logits_ee, stats = forward_early_exit(layers, ln_f_w, ln_f_b, wte, wpe, d, n_layers, ids, exit_fn)
            
            pf_full = softmax(logits_full[-1])
            pf_ee = softmax(logits_ee[-1])
            kl = np.sum(pf_full * np.log(pf_full / (pf_ee + 1e-10) + 1e-10))
            top1 = np.argmax(logits_full[-1]) == np.argmax(logits_ee[-1])
            t5f = set(np.argsort(logits_full[-1])[-5:])
            t5e = set(np.argsort(logits_ee[-1])[-5:])
            
            kls.append(float(kl))
            top1s.append(bool(top1))
            top5s.append(len(t5f & t5e) / 5)
            skip_rates.append(float(stats['skip_rate']))
            
            for el in stats['exit_layers']:
                exit_layer_counts[el] += 1
        
        print(f"    KL: {np.mean(kls):.4f} (std: {np.std(kls):.4f})")
        print(f"    Top-1: {np.mean(top1s):.0%}")
        print(f"    Top-5: {np.mean(top5s):.0%}")
        print(f"    Skip rate: {np.mean(skip_rates):.0%}")
        print(f"    Exit layer distribution: {dict(sorted(exit_layer_counts.items()))}")
        
        passed = np.mean(skip_rates) > 0.30 and np.mean(kls) < 0.05
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"    {status}")
    
    # Save results
    os.makedirs("results", exist_ok=True)
    fname = f"results/direction_b_early_exit_{model_name.replace('/', '_')}.json"
    with open(fname, 'w') as f:
        json.dump({
            'model': model_name,
            'd': d, 'n_layers': n_layers, 'd_int': d_int,
            'heuristics': [h[0] for h in heuristics],
        }, f, indent=2)
    print(f"\nSaved to {fname}")


if __name__ == "__main__":
    main()
