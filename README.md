# Character-Level Bigram Language Model on Tiny Shakespeare

A PyTorch implementation of an autoregressive, character-level bigram language model trained on the **Tiny Shakespeare** corpus. Inspired by Andrej Karpathy's *Neural Networks: Zero to Hero* series, it provides a minimal baseline for studying autoregressive sequence modeling, decoding loops and token transition statistics.

## Contents

- [Overview](#overview)
- [Model](#model)
- [Tensor Shapes](#tensor-shapes)
- [Loss Baselines](#loss-baselines)
- [Getting Started](#getting-started)
- [Dataset](#dataset)
- [Limitations](#limitations)
- [References](#references)

## Overview

| Property | Value |
|---|---|
| Task | Next-character prediction |
| Architecture | Single 65 × 65 lookup table |
| Vocabulary size | 65 characters |
| Trainable parameters | 4,225 (65 × 65) |
| Context length used for prediction | 1 character |
| Framework | PyTorch |

## Model

### Tokenization

The corpus is modeled as a discrete sequence `(x₁, x₂, …, x_T)` with `xₜ ∈ V`, where `V` is the set of 65 unique characters (letters, punctuation, whitespace and a few other symbols).

### Formulation

The model makes a first-order Markov assumption:

```text
P(x₁, …, x_T) = P(x₁) · ∏ P(xₜ | xₜ₋₁)      for t = 2, …, T
```

The conditional distribution is parameterized by a trainable table `W ∈ ℝ^(65×65)`. The row indexed by the previous character holds the logits for the next one:

```text
zₜ = W[xₜ₋₁, :]
P(xₜ | xₜ₋₁) = softmax(zₜ)[xₜ]
```

### Generation

Text is sampled one character at a time: look up the logits for the last character, apply softmax, sample from the resulting distribution and append the result to the sequence.

## Tensor Shapes

`B` is the batch size, `T` the block length and `C = |V| = 65`. Example values use `B = 4` and `T = 8`.

| Step | Operation | Output shape | Example |
|---|---|---|---|
| Inputs | `xb` | `(B, T)` | `(4, 8)` |
| Targets | `yb` (inputs shifted by one) | `(B, T)` | `(4, 8)` |
| Lookup | `logits = W[xb]` | `(B, T, C)` | `(4, 8, 65)` |
| Flatten logits | `logits.view(B*T, C)` | `(B*T, C)` | `(32, 65)` |
| Flatten targets | `yb.view(B*T)` | `(B*T,)` | `(32,)` |
| Loss | `F.cross_entropy(logits, targets)` | scalar | |

The loss is the mean negative log-likelihood over the `N = B · T` positions:

```text
L = -(1/N) · Σᵢ log( exp(z[i, yᵢ]) / Σⱼ exp(z[i, j]) )      for i = 1, …, N
```

## Loss Baselines

A model that assigns equal probability to every character has a loss of

```text
L_uniform = ln(65) ≈ 4.174
```

This is a reference point, not the loss to expect at initialization. It holds when all logits are equal, for example when `W` is initialized to zeros. PyTorch's `nn.Embedding` draws weights from `N(0, 1)` by default, which produces non-uniform, essentially arbitrary predictions and an initial loss typically around 4.7.

A trained model should fall well below 4.17. Bigram models on this corpus usually plateau at roughly 2.5, the limit imposed by using only one character of context.

## Getting Started

### Requirements

- Python 3
- PyTorch

```bash
pip install torch
```

Using a virtual environment is recommended.

## Dataset

The Tiny Shakespeare corpus contains 1,115,394 characters, split contiguously:

| Split | Share | Characters | Purpose |
|---|---|---|---|
| Training | 90% | 1,003,854 | Parameter optimization (SGD or Adam) |
| Validation | 10% | 111,540 | Held-out evaluation to monitor overfitting |

## Limitations

- Predictions depend only on the immediately preceding character, so the model cannot capture words, syntax or long-range structure.
- Generated text reflects local character frequencies and is not expected to be coherent.

Natural extensions include larger context windows, positional embeddings and self-attention.

## References

- Karpathy, A. *Neural Networks: Zero to Hero*. Relevant lecture: [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY).
- Shannon, C. E. (1948). *A Mathematical Theory of Communication*. Bell System Technical Journal, 27.
