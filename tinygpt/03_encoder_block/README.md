# Step 03: encoder block

## Purpose

An encoder reads a complete sequence, so every token may look both left and right. One block does two things: attention lets tokens **share** information, then a feed-forward network lets each token **process** what it collected.

TinyGPT in step 06 does not use encoder blocks. They are here because the full transformer in step 05 needs them, and because comparing them with decoder blocks shows what makes a GPT different.

![Encoder block with two LayerNorms, self-attention, feed-forward and two residual paths](../../docs/images/09-encoder-block.png)

## Shapes

| Symbol | Meaning | Config field | Default |
|---|---|---|---|
| `B` | sequences in a batch | set by the input | |
| `S` | tokens in the source sequence | set by the input | |
| `C` | size of each token's vector | `d_model` | 128 |
| `H` | number of heads | `n_head` | 4 |
| `F` | width inside the feed-forward network | `ffn_multiplier × d_model` | 512 |

| | Shape |
|---|---|
| Input | `(B, S, C)` |
| Inside the feed-forward network | `(B, S, F)` |
| Output | `(B, S, C)` |

Input and output shapes match, so blocks can be stacked.

## Equations

$$x' = x + \text{MultiHeadAttention}(\text{LayerNorm}(x))$$

$$\text{output} = x' + \text{FFN}(\text{LayerNorm}(x'))$$

$$\text{FFN}(z) = \text{dropout}\left(\text{GELU}(zW_1 + b_1)\,W_2 + b_2\right)$$

$$\text{LayerNorm}(z) = \gamma \cdot \frac{z - \text{mean}(z)}{\sqrt{\text{var}(z) + \epsilon}} + \beta$$

The mean and variance are taken over the `C` numbers of one token. `γ` and `β` are learned.

## Forward pass

1. **Normalise, attend, add.** LayerNorm steadies the values, attention mixes tokens with no mask, and the result is added to the original `x`.
2. **Normalise, process, add.** The feed-forward network widens each token's vector from 128 to 512, applies GELU, and shrinks it back. It treats every token separately.

**Why add `x` back?** Each layer only has to learn a useful *change*. The addition also gives gradients a direct route to earlier layers, which makes deep models easier to train.

**Why normalise first?** This is called Pre-LayerNorm. The direct path from input to output is left untouched, which tends to make training more stable than normalising after each addition.

**Why GELU?** Without a non-linear function, two linear layers would collapse into one. GELU is a smooth relative of ReLU and is what GPT-2 uses.

## Example

Run from this folder:

```python
import torch
from model import EncoderBlock, EncoderConfig

block = EncoderBlock(EncoderConfig(d_model=128, n_head=4))
x = torch.randn(1, 6, 128)
print(block(x).shape)  # torch.Size([1, 6, 128])
```

## Self-test

```bash
python model.py
```

```text
Step 03: encoder block
  input              (B, S, C)  (2, 8, 128)
  feed-forward size  F          512
  output             (B, S, C)  (2, 8, 128)
  parameters                    198,272
  all checks passed
```

| Part | Parameters |
|---|---|
| Attention | 66,048 |
| Feed-forward: `(128 × 512 + 512) + (512 × 128 + 128)` | 131,712 |
| Two LayerNorms: `2 × (128 + 128)` | 512 |
| **Total** | **198,272** |

The test also checks that changing the *last* token affects the *first* output, which proves the block reads in both directions, and that every weight receives a gradient.

Next: [step 04, decoder block](../04_decoder_block/README.md)
