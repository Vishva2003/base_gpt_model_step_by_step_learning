# Step 01: embeddings

## Purpose

A network works on numbers, not on token ids. This step turns each id into a vector, then adds a pattern that tells the model where the token sits in the sequence. Without that pattern, attention would have little sense of word order.

![Ids are looked up, scaled, combined with position, and passed through dropout](../../docs/images/07-embeddings.png)

## Shapes

| Symbol | Meaning | Config field | Default |
|---|---|---|---|
| `B` | sequences in a batch | set by the input | |
| `T` | tokens in each sequence | set by the input, at most `block_size` | |
| `V` | number of different tokens | `vocab_size` | 65 |
| `C` | size of each token's vector | `d_model` | 128 |

| | Shape |
|---|---|
| Input: token ids | `(B, T)` |
| Output: vectors | `(B, T, C)` |

## Equations

With `E` as the learned table of shape `(V, C)`:

$$x_{pos} = \text{dropout}\left(\sqrt{C}\, E[id_{pos}] + PE_{pos}\right)$$

For every even dimension `i`:

$$PE_{(pos,\ i)} = \sin\left(\frac{pos}{10000^{i/C}}\right) \qquad PE_{(pos,\ i+1)} = \cos\left(\frac{pos}{10000^{i/C}}\right)$$

The number 10000 is `position_base` in the config.

## Forward pass

1. **Look up.** `TokenEmbedding` uses each id as a row number in the table. The rows start random and are learned.
2. **Scale by √C.** Steps 05 and 06 start the table with small values (standard deviation 0.02). The position pattern has values up to 1 and would drown them out. Scaling makes the token part larger, as in the original Transformer paper.
3. **Add position.** The same `(T, C)` pattern is added to every sequence in the batch. It is worked out once and saved as a buffer, so it is not trained.
4. **Dropout.** During training, some numbers are set to 0 at random so the model does not rely too much on any one of them. `model.eval()` turns this off.

![Heatmaps of the positional encoding; this step uses the alternating version on the right](../../docs/images/06-positional-encoding.png)

This code uses the version on the right, where sine and cosine alternate. The line that decides it is `torch.stack([...], dim=2)`.

## Example

Run from this folder:

```python
import torch
from model import EmbeddingConfig, Embeddings

model = Embeddings(EmbeddingConfig(vocab_size=65, d_model=128))
ids = torch.tensor([[5, 9, 2, 5]])
print(model(ids).shape)  # torch.Size([1, 4, 128])
```

Id 5 appears twice and gets two different vectors, because its positions differ.

## Self-test

```bash
python model.py
```

```text
Step 01: embeddings
  ids        (B, T)     (2, 8)
  output     (B, T, C)  (2, 8, 128)
  parameters            8,320
  all checks passed
```

The parameter count is `V × C = 65 × 128 = 8,320`.

The test also checks that position 0 reads `0, 1, 0, 1, …` and that a repeated token gets a different vector at each position.

Next: [step 02, attention](../02_attention/README.md)
