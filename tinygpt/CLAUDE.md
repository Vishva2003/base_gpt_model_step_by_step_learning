# CLAUDE.md — TinyGPT Development Guidelines

This file contains instructions for AI coding assistants working on the TinyGPT project.

## Project Goal

Build a minimal, fully transparent GPT-style language model from scratch for educational purposes. Every component must be:

1. **Readable** — no unnecessary abstractions.
2. **Self-documented** — each folder has an architecture `README.md`.
3. **Modular** — encoder and decoder paths are clearly separated.
4. **Runnable** — every step can be imported and tested independently.

## Architecture Rules

- Use **PyTorch only** for the core model. Do not use Hugging Face Transformers for core model implementation.
- Prefer **Pre-LayerNorm** over Post-LayerNorm.
- Always implement **causal masks** for decoder self-attention.
- Keep `d_model` divisible by `n_head`.
- Use **GELU** (not ReLU) in feed-forward layers.
- Tie token embedding weights to the final LM head when possible.

## Folder Discipline

Each step lives in its own folder:

```text
tinygpt/
├── CLAUDE.md
├── 01_embeddings/
│   ├── model.py
│   └── README.md
├── 02_attention/
│   ├── model.py
│   └── README.md
├── 03_encoder_block/
│   ├── model.py
│   └── README.md
├── 04_decoder_block/
│   ├── model.py
│   └── README.md
├── 05_full_transformer/   # Encoder + decoder
│   ├── model.py
│   └── README.md
└── 06_tinygpt_complete/   # Decoder-only GPT
    ├── model.py
    └── README.md
```

Never mix components across folders. Each `README.md` must describe the **exact tensor shapes and equations** used in that step.

## Coding Style

- Prefer type hints.
- Add docstrings to every class and every `forward` method.
- Add shape comments to intermediate tensors, for example: `# (B, T, C)`.
- Avoid magic numbers. All hyperparameters must come from a configuration dictionary or dataclass.

## Testing Expectations

Every folder should be independently runnable with:

```bash
python model.py
```

Each `model.py` should run a small self-test and print a short summary of tensor shapes and parameter count.

## Implementation Principles

- Keep the implementation educational and transparent; prefer straightforward code over clever abstractions.
- Make tensor dimensions explicit in variable names, comments, and documentation.
- Keep encoder-only, decoder-only, and encoder-decoder behaviour distinct.
- Ensure modules can be imported independently without triggering training.
- Use small deterministic test inputs where practical.
- Do not silently change architecture decisions. If a change is necessary, explain the reason and update the relevant README.

## Documentation Requirements

Each step's `README.md` must include:

1. The purpose of the component.
2. The input and output tensor shapes, with symbols defined.
3. The equations implemented by the code.
4. A brief explanation of the forward pass.
5. A minimal usage example.
6. The self-test command and expected output format.

## Definition of Done

A component is complete when:

- Its implementation follows these guidelines.
- Its `README.md` documents the exact implementation.
- `python model.py` runs successfully from that component's folder.
- Its tensor shapes and parameter count are printed.
- It can be imported by later stages without side effects.
