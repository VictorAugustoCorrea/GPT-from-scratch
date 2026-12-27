# Character-Level GPT From Scratch

A small character-level language model implemented in PyTorch. The project trains a causal Transformer-style model on the Tiny Shakespeare dataset and generates text one character at a time.

The repository includes two learning-oriented implementations:

- `GPT_Project.ipynb`: an interactive notebook that introduces the data pipeline and model components step by step.
- `VSCODE-version/GPT.py`: a standalone Python script that trains the model and prints generated text.

## Project Structure

```text
GPT-from-scratch/
|-- GPT_Project.ipynb
|-- README.md
`-- VSCODE-version/
    |-- GPT.py
    `-- input.txt
```

## Overview

The model receives a sequence of character indices and predicts the next character after every position. The text is encoded from a 65-character vocabulary derived directly from `input.txt`.

| Property | Value |
|---|---|
| Task | Next-character prediction |
| Tokenization | Character-level |
| Vocabulary size | 65 characters |
| Context length | 8 characters |
| Embedding dimension | 32 |
| Attention heads | 4 |
| Batch size | 32 |
| Training iterations | 5,000 |
| Optimizer | AdamW |
| Learning rate | 1e-3 |
| Device | CUDA when available, otherwise CPU |

## Model

The implementation uses the following components:

1. A character embedding table.
2. A learned position embedding table.
3. Causal self-attention with four heads.
4. A position-wise feed-forward network.
5. A linear language-model output head.

The forward pass has the tensor flow:

```text
character indices
  -> token embeddings
  -> token embeddings + position embeddings
  -> masked multi-head self-attention
  -> feed-forward network
  -> vocabulary logits
```

For a given sequence, the model computes logits for every character position. During training, these logits are compared with the next character at each position using PyTorch cross-entropy loss.

During generation, the model keeps only the most recent eight characters as context. It converts the final position's logits to probabilities, samples the next character with `torch.multinomial`, and appends the sampled character to the sequence.

## Dataset

The project uses the `Tiny Shakespeare` text stored in `VSCODE-version/input.txt`. It contains 1,115,394 characters and 65 unique characters.

The data is split contiguously:

| Split | Share | Characters |
|---|---|---|
| Training | 90% | 1,003,854 |
| Validation | 10% | 111,540 |

Character mappings are created dynamically from the dataset. No external tokenizer or pretrained vocabulary is required.

## Requirements

- Python 3
- PyTorch

Install PyTorch in your environment:

```bash
pip install torch
```

Using a virtual environment is recommended.

## Running the Script

Run the standalone implementation from the `VSCODE-version` directory so `input.txt` can be found:

```bash
cd VSCODE-version
python GPT.py
```

The script:

1. Loads `input.txt`.
2. Builds character-to-index mappings.
3. Creates randomized training and validation batches.
4. Trains the model for 5,000 iterations.
5. Evaluates the model every 500 iterations.
6. Generates 500 characters from a zero-character context.

## Training Behavior

The script uses:

- 32 independent sequences per batch.
- 8-character input sequences.
- 200 batches per split for each loss estimate.
- AdamW optimization.
- `torch.manual_seed(1337)` for deterministic setup.
- Automatic CUDA selection when available.

Training and validation loss are printed at the start and every 500 iterations.

## Notes and Limitations

- This is an educational implementation rather than a pretrained or production language model.
- Generated text is sampled probabilistically, so output varies even with the same setup.
- The script does not save model checkpoints or support resuming training.
- The implementation is character-level and the context window is only eight characters.
- The notebook and standalone script contain closely related implementations, but they are not identical in every configuration or generated output.

## References

- Andrej Karpathy, [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY).
- Andrej Karpathy's character-level Tiny Shakespeare dataset.
