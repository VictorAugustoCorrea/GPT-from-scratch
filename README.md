# GPT Implemented from Scratch

This project implements a character-level GPT in PyTorch and trains it on the Tiny Shakespeare corpus. The model receives a sequence of characters and learns to predict the next character.

The goal of this repository is **educational**: to study the data pipeline, embeddings, causal multi-head attention, Transformer blocks, training, and text generation in practice.

## Overview

The repository includes two learning-oriented implementations:

- `ColabNotebook.ipynb`: an interactive notebook that introduces the data pipeline and model components step by step.
- `src/GPT.py`: the final standalone Python implementation that trains the model and generates text.

The model receives character indices and predicts the next character after every position:

| Property | Value |
|---|---|
| Task | Next-character prediction |
| Tokenization | Character-level |
| Vocabulary size | 65 characters |
| Dataset | Tiny Shakespeare |
| Device | CUDA when available, otherwise CPU |

## Important: Scope of This Version

This version **does not implement all of the components originally presented in the _Attention Is All You Need_ paper**. It uses a **decoder-only** model for autoregressive character prediction, inspired by GPT:

- It does not include the encoder or the complete encoder-decoder architecture.
- It uses **learned** positional embeddings instead of sinusoidal positional encodings.
- It uses ReLU in the feed-forward network.
- It uses LayerNorm, dropout, and causal masking, but does not reproduce every architectural and training detail from the paper.
- It does not include a BPE or SentencePiece tokenizer: the vocabulary is built directly from the characters in the dataset.
- It does not include distributed training, mixed precision, checkpoints, or training resumption in the current implementation.

The **batch size, context length, embedding size, and model size** in this version were chosen with consideration for the machine used to run the project, which **does not have a GPU**. These values provide a balance between practical experimentation and feasibility on CPU. They could be increased on a machine with a GPU or more memory.

## Project Structure

```text
GPT-from-scratch/
|-- README.md
|-- ColabNotebook.ipynb
`-- src/
    |-- GPT.py
    `-- input.txt
```

- `src/GPT.py`: final, executable Python implementation.
- `src/input.txt`: Tiny Shakespeare corpus used for training.
- `ColabNotebook.ipynb`: interactive notebook containing study and experimentation steps.

## Final Implementation Configuration

The configuration used in `src/GPT.py` is:

| Property | Value |
|---|---:|
| Model type | Decoder Transformer |
| Tokenization | Character-level |
| Vocabulary size | 65 characters |
| Context length (`block_size`) | 128 characters |
| Embedding size (`n_embd`) | 96 |
| Attention heads (`n_head`) | 6 |
| Transformer blocks (`n_layer`) | 6 |
| Sequences per batch (`batch_size`) | 64 |
| Training iterations (`max_iter`) | 20,000 |
| Evaluation interval | 500 iterations |
| Loss estimation iterations | 200 per split |
| Dropout | 0.2 |
| Optimizer | AdamW |
| Learning rate | 3e-6 |
| Device | CUDA when available; otherwise CPU |
| Generated characters | 500 |

These values are smaller or more resource-efficient than those used by large Transformer models, making the experiment feasible on limited hardware, especially on a machine without a GPU.

## How the Model Works

The implementation follows this main data flow:

```text
character indices
  -> character embeddings
  -> character embeddings + learned positional embeddings
  -> 6 Transformer blocks
  -> final normalization
  -> linear output head
  -> logits for 65 characters
```

Each block performs:

1. Layer normalization.
2. Causal multi-head attention.
3. Residual connection.
4. Feed-forward network with 4x expansion.
5. Another residual connection.

Attention uses six independent heads in parallel. Each position can only attend to previous positions or itself, preventing the model from seeing future tokens during training.

During generation, the context is limited to the latest 128 characters. The model converts the logits for the final position into probabilities and samples the next character with `torch.multinomial`.

## Dataset

The project uses the Tiny Shakespeare text provided in Andrej Karpathy's dataset.

| Item | Value |
|---|---:|
| Total characters | 1,115,394 |
| Unique characters | 65 |
| Training data | 90% (1,003,854 characters) |
| Validation data | 10% (111,540 characters) |

The vocabulary is created dynamically from the characters present in `src/input.txt`. There is no external vocabulary or pretrained tokenizer.

## Requirements

- Python 3
- PyTorch

Install PyTorch in your environment:

```bash
pip install torch
```

Using a virtual environment is recommended.

## Running the Project

Enter the `src` directory because the script opens `input.txt` using a relative path:

```bash
cd GPT-from-scratch/src
python GPT.py
```

During execution, the script:

1. Reads `input.txt`.
2. Creates character-to-index mappings.
3. Splits the data into training and validation sets.
4. Trains the model for 20,000 iterations.
5. Calculates and prints training and validation losses every 500 iterations.
6. Generates a 500-character sample.

## Training Behavior

The standalone script uses:

- 64 independent sequences per batch.
- 128-character input sequences.
- 200 batches per split for each loss estimate.
- AdamW optimization with a learning rate of `3e-6`.
- `torch.manual_seed(1337)` for deterministic setup.
- automatic CUDA selection when a compatible GPU is available.

Training and validation losses are printed at the start and every 500 iterations. The data split is contiguous: the first 90% is used for training and the final 10% is used for validation.

## Limitations

- Educational implementation, not a pretrained GPT model.
- Character-level text training.
- Context limited to 128 characters.
- Probabilistic output that may vary between runs.
- Model and batch sizes constrained by the memory available on a machine without a GPU.
- Does not save weights or checkpoints.
- Does not provide a graphical interface or API.
- The notebook is didactic and may contain configurations or steps that differ from the final implementation in `src/GPT.py`.

## References

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Andrej Karpathy, [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- Andrej Karpathy, [Tiny Shakespeare dataset](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt)
