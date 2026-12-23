# Step 02: attention

## Purpose

Attention is how tokens share information. Each token compares itself with other tokens, decides how much each one matters, and collects a weighted mix of what they offer. Multi-head attention does this several times side by side, so a token can look for different things at once.

The [main README](../../README.md#part-1-self-attention) explains queries, keys and values slowly, with worked numbers. This page describes the code.

## Shapes

| Symbol | Meaning | Config field | Default |
|---|---|---|---|
| `B` | sequences in a batch | set by the input | |
| `T` | tokens doing the looking | set by the input | |
| `S` | tokens being looked at (`S = T` in self-attention) | set by the input | |
| `C` | size of each token's vector | `d_model` | 128 |
| `H` | number of heads | `n_head` | 4 |
| `D` | size of each head, `C / H` | worked out | 32 |

| | Shape |
|---|---|
| Input `x` | `(B, T, C)` |
| Input `context`, only for cross-attention | `(B, S, C)` |
| Input `mask`, optional, `True` where looking is allowed | `(T, S)` |
| `q` in all heads | `(B, H, T, D)` |
| `k` and `v` in all heads | `(B, H, S, D)` |
| Scores and weights | `(B, H, T, S)` |
| Output | `(B, T, C)` |

`d_model` must be divisible by `n_head`. The config raises an error if it is not.

## Equations

$$Q = xW_Q + b_Q \qquad K = cW_K + b_K \qquad V = cW_V + b_V$$

Here `c` is `context`, or `x` itself in self-attention. Each head `h` works on its own slice of `D` numbers:

$$\text{head}_h = \text{softmax}\left(\frac{Q_h K_h^T}{\sqrt{D}} + M\right)V_h$$

$$\text{output} = \text{dropout}\left(\text{concat}(\text{head}_1, \dots, \text{head}_H)\,W_O + b_O\right)$$

`M` is 0 where looking is allowed and `-∞` where it is not. The code gets the same result with `masked_fill`.

## Forward pass

1. **Make `q`, `k` and `v`** with three linear layers.
2. **Split into heads.** `(B, T, C)` becomes `(B, T, H, D)`, then heads and tokens swap to give `(B, H, T, D)`.
3. **Score and scale.** `q @ k.transpose(-2, -1) / sqrt(D)`.
4. **Mask.** Forbidden places become `-∞`, so softmax gives them exactly 0.
5. **Softmax, then multiply by `v`.**
6. **Join heads.** Swap back to `(B, T, H, D)` *first*, then reshape to `(B, T, C)`. Skipping the swap raises no error but [mixes up the tokens](../../README.md#why-the-swap-back-matters).
7. **Final linear layer.** This is where the heads' results are combined.

## One class, three uses

![Which tokens can be seen in encoder, decoder and cross-attention](../../docs/images/08-attention-masks.png)

| Use | Call | Used in |
|---|---|---|
| Encoder self-attention | `attention(x)` | step 03 |
| Decoder self-attention | `attention(x, mask=causal_mask(T))` | step 04 |
| Cross-attention | `attention(x, context=memory)` | steps 04 and 05 |

The arithmetic is the same each time. Only where `k` and `v` come from, and what is hidden, changes.

## Example

Run from this folder:

```python
import torch
from model import AttentionConfig, MultiHeadAttention, causal_mask

attention = MultiHeadAttention(AttentionConfig(d_model=128, n_head=4))
x = torch.randn(1, 6, 128)
print(attention(x, mask=causal_mask(6)).shape)  # torch.Size([1, 6, 128])
```

## Self-test

```bash
python model.py
```

```text
Step 02: multi-head attention
  x                       (B, T, C)     (2, 8, 128)
  q, k, v in each head    (B, H, T, D)  (2, 4, 8, 32)
  self-attention output   (B, T, C)     (2, 8, 128)
  context                 (B, S, C)     (2, 5, 128)
  cross-attention output  (B, T, C)     (2, 8, 128)
  parameters                            66,048
  all checks passed
```

The parameter count is four linear layers of `C × C + C`: `4 × (128 × 128 + 128) = 66,048`. It does not depend on the number of heads.

The test also checks that:

- the result matches PyTorch's own `scaled_dot_product_attention`
- joining heads exactly undoes splitting them
- with the causal mask, changing the last token leaves every earlier output unchanged

## Design notes

- **No dropout on the attention weights.** Dropout is applied once, after the final linear layer. GPT-2 uses it in both places.
- **No padding mask.** All sequences in a batch must have the same length.

Next: [step 03, encoder block](../03_encoder_block/README.md)
