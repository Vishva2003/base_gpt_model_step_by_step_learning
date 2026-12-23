# Step 05: full transformer

## Purpose

This joins the encoder and the decoder into the design from the original Transformer paper. It suits tasks that turn one sequence into another, such as translation: the encoder reads the whole source sentence, and the decoder writes the target one token at a time while looking back at the source.

A GPT is a simpler model that keeps only the decoder side. You can go straight to [step 06](../06_tinygpt_complete/README.md) and return here later.

![Encoder on the left feeds its output into every decoder block on the right](../../docs/images/11-full-transformer.png)

## Shapes

| Symbol | Meaning | Config field | Default |
|---|---|---|---|
| `B` | sequences in a batch | set by the input | |
| `S` | tokens in the source sequence | set by the input, at most `block_size` | |
| `T` | tokens in the target sequence | set by the input, at most `block_size` | |
| `Vs` | size of the source vocabulary | `source_vocab_size` | 100 |
| `Vt` | size of the target vocabulary | `target_vocab_size` | 80 |
| `C` | size of each token's vector | `d_model` | 128 |
| `N` | encoder blocks, and also decoder blocks | `n_layer` | 2 |

| | Shape |
|---|---|
| Input: source ids | `(B, S)` |
| Input: target ids | `(B, T)` |
| Between them: `memory` | `(B, S, C)` |
| Output: logits | `(B, T, Vt)` |

## Equations

$$h_0 = \text{Embeddings}_{src}(\text{source}) \qquad h_n = \text{EncoderBlock}_n(h_{n-1}) \qquad \text{memory} = \text{LayerNorm}(h_N)$$

$$g_0 = \text{Embeddings}_{tgt}(\text{target}) \qquad g_n = \text{CrossAttentionDecoderBlock}_n(g_{n-1}, \text{memory})$$

$$\text{logits} = \text{LayerNorm}(g_N)\, E_{tgt}^T$$

`E_tgt` is the target embedding table of shape `(Vt, C)`. The output layer uses this same table. This is called **weight tying**.

## Forward pass

1. **Encode once.** The source goes through embeddings, `N` encoder blocks and a final LayerNorm, giving one vector for each source token.
2. **Decode.** The target goes through its own embeddings and `N` decoder blocks. Every decoder block reads the same `memory`.
3. **Score.** The output layer compares each final vector with every row of the target embedding table. The most similar tokens get the highest scores.

**During training**, the decoder receives the target starting with a special start token, and learns to predict the same sequence moved along by one. The causal mask lets it learn from all positions at once without seeing the answers.

**Why tie the weights?** Both tables describe the same tokens, so sharing one saves `Vt × C` parameters.

## Example

Run from this folder:

```python
import torch
from model import Transformer, TransformerConfig

model = Transformer(TransformerConfig(source_vocab_size=100, target_vocab_size=80))
source_ids = torch.randint(100, (1, 9))
target_ids = torch.randint(80, (1, 6))
print(model(source_ids, target_ids).shape)  # torch.Size([1, 6, 80])
```

## Self-test

```bash
python model.py
```

```text
Step 05: full transformer (encoder + decoder)
  source ids           (B, S)      (2, 10)
  encoder output       (B, S, C)   (2, 10, 128)
  target ids           (B, T)      (2, 7)
  logits               (B, T, Vt)  (2, 7, 80)
  encoder parameters               409,600
  decoder parameters               539,648
  total parameters                 949,248
  all checks passed
```

The shared output table is counted once.

The test also checks that the weights really are shared, that no prediction can see later target tokens, and that every prediction can see the whole source.

## Limits

- There is no padding mask, so all source sequences in a batch must have the same length, and so must all target sequences.
- This step builds the model but does not train it or generate with it. Step 06 shows both for a GPT.

Next: [step 06, TinyGPT](../06_tinygpt_complete/README.md)
