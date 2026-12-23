# Step 04: decoder blocks

## Purpose

A decoder writes text from left to right, so a token must never look at tokens that come after it. The **causal mask** enforces this. If the model could see the next token during training, it would copy the answer and learn nothing useful.

This step has two separate classes:

| Class | What it reads | Used in |
|---|---|---|
| `DecoderBlock` | Its own earlier tokens | Step 06, TinyGPT |
| `CrossAttentionDecoderBlock` | Its own earlier tokens, and the encoder's output | Step 05, full transformer |

![The two decoder blocks side by side](../../docs/images/10-decoder-blocks.png)

## Shapes

| Symbol | Meaning | Config field | Default |
|---|---|---|---|
| `B` | sequences in a batch | set by the input | |
| `T` | tokens in the target sequence | set by the input | |
| `S` | tokens in the source sequence | set by the input | |
| `C` | size of each token's vector | `d_model` | 128 |
| `H` | number of heads | `n_head` | 4 |
| `F` | width inside the feed-forward network | `ffn_multiplier × d_model` | 512 |

| | `DecoderBlock` | `CrossAttentionDecoderBlock` |
|---|---|---|
| Input `x` | `(B, T, C)` | `(B, T, C)` |
| Input `memory` | none | `(B, S, C)` |
| Causal mask, made inside | `(T, T)` | `(T, T)` |
| Output | `(B, T, C)` | `(B, T, C)` |

## Equations

`DecoderBlock`:

$$x' = x + \text{MultiHeadAttention}(\text{LayerNorm}(x),\ \text{mask} = M)$$

$$\text{output} = x' + \text{FFN}(\text{LayerNorm}(x'))$$

`CrossAttentionDecoderBlock` has one more step in the middle:

$$x' = x + \text{MultiHeadAttention}(\text{LayerNorm}(x),\ \text{mask} = M)$$

$$x'' = x' + \text{MultiHeadAttention}(\text{LayerNorm}(x'),\ \text{context} = \text{memory})$$

$$\text{output} = x'' + \text{FFN}(\text{LayerNorm}(x''))$$

The causal mask, for the token at position `t` looking at position `s`:

$$M_{t,s} = \begin{cases} 0 & s \le t \\ -\infty & s > t \end{cases}$$

`FFN` is the feed-forward network from [step 03](../03_encoder_block/README.md#equations).

## Forward pass

1. **Causal self-attention.** The block builds the mask itself, so a caller cannot forget it.
2. **Cross-attention**, only in `CrossAttentionDecoderBlock`. The queries come from the target and the keys and values come from `memory`. Each target token asks, "which source tokens help me now?" It needs no causal mask, because the whole source is already known.
3. **Feed-forward.** Each token is processed separately.

`memory` is not normalised here, because the encoder in step 05 already ends with a LayerNorm.

## Example

Run from this folder:

```python
import torch
from model import CrossAttentionDecoderBlock, DecoderBlock, DecoderConfig

config = DecoderConfig(d_model=128, n_head=4)
x = torch.randn(1, 6, 128)
memory = torch.randn(1, 9, 128)
print(DecoderBlock(config)(x).shape)  # torch.Size([1, 6, 128])
print(CrossAttentionDecoderBlock(config)(x, memory).shape)  # torch.Size([1, 6, 128])
```

## Self-test

```bash
python model.py
```

```text
Step 04: decoder blocks
  input                         (B, T, C)  (2, 8, 128)
  encoder output (memory)       (B, S, C)  (2, 5, 128)
  DecoderBlock output           (B, T, C)  (2, 8, 128)
  CrossAttentionDecoderBlock    (B, T, C)  (2, 8, 128)
  DecoderBlock parameters                  198,272
  CrossAttentionDecoderBlock parameters    264,576
  all checks passed
```

`DecoderBlock` has exactly as many parameters as the encoder block, because a mask has nothing to learn. Cross-attention adds 66,048 for the attention and 256 for its LayerNorm.

The test also checks that:

- changing the last target token leaves every earlier output unchanged, in both blocks
- changing the last source token affects the first target token, so cross-attention really is used

Next: [step 05, full transformer](../05_full_transformer/README.md)
