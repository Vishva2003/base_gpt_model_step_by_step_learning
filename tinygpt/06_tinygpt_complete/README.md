# Step 06: TinyGPT

## Purpose

This is the complete GPT: a decoder-only model that reads some tokens and predicts the next one. It uses the embeddings from step 01 and the `DecoderBlock` from step 04. It has no encoder and no cross-attention.

![TinyGPT on the left, and the generation loop on the right](../../docs/images/12-tinygpt.png)

## Shapes

| Symbol | Meaning | Config field | Default |
|---|---|---|---|
| `B` | sequences in a batch | set by the input | |
| `T` | tokens in each sequence | set by the input, at most `block_size` (128) | |
| `V` | number of different tokens | `vocab_size` | 65 |
| `C` | size of each token's vector | `d_model` | 128 |
| `H` | number of heads | `n_head` | 4 |
| `N` | number of decoder blocks | `n_layer` | 4 |

| | Shape |
|---|---|
| Input: token ids | `(B, T)` |
| Input: targets, optional | `(B, T)` |
| Inside the model | `(B, T, C)` |
| Output: logits | `(B, T, V)` |
| Output: loss, if targets are given | one number |

## Equations

$$x_0 = \text{Embeddings}(ids) \qquad x_n = \text{DecoderBlock}_n(x_{n-1})$$

$$\text{logits} = \text{LayerNorm}(x_N)\, E^T$$

`E` is the token embedding table of shape `(V, C)`, shared with the output layer.

The loss is the average cross-entropy over all `B × T` predictions, where `y` is the correct next token:

$$\text{loss} = -\frac{1}{BT}\sum_{b,t} \log \text{softmax}(\text{logits}_{b,t})[y_{b,t}]$$

When generating, with temperature `τ`:

$$p = \text{softmax}\left(\frac{\text{logits}_{\text{last}}}{\tau}\right)$$

## Forward pass

1. **Embed** the ids and add positions.
2. **Run `N` decoder blocks.** Each one lets tokens collect information from earlier tokens, then processes each token.
3. **Final LayerNorm.** With Pre-LayerNorm, nothing normalises the last block's output, so this does.
4. **Score** every token in the vocabulary. The row at position `t` predicts the token at `t + 1`.
5. **Compute the loss** if targets were given.

## Generating text

`generate` repeats five steps:

1. Keep only the last `block_size` tokens, because the model cannot read more.
2. Run the model and take the logits at the last position.
3. Divide by the temperature. Below 1 favours likely tokens, and above 1 gives more variety.
4. If `top_k` is set, remove everything except the `k` best tokens. `top_k=1` always picks the best one.
5. Turn the scores into probabilities, sample one token, and add it to the end.

Call `model.eval()` first to turn dropout off.

## Example

Run from this folder:

```python
import torch
from model import TinyGPT, TinyGPTConfig

model = TinyGPT(TinyGPTConfig(vocab_size=65)).eval()
ids = torch.tensor([[1, 2, 3]])
logits, _ = model(ids)
print(logits.shape)  # torch.Size([1, 3, 65])
print(model.generate(ids, max_new_tokens=10).shape)  # torch.Size([1, 13])
```

This model is untrained, so its output is random.

## Self-test

```bash
python model.py
```

It takes a few seconds on a CPU, because it includes a short training demo. The losses may differ slightly on your machine.

```text
Step 06: TinyGPT (decoder only)
  ids            (B, T)      (2, 16)
  logits         (B, T, V)   (2, 16, 65)
  generated ids  (B, T + n)  (2, 21)
  parameters                 801,664
  untrained loss             4.12 (an even guess gives 4.17)
  training demo              loss 2.86 -> 0.08 in 150 steps
  prompt         'the cat'
  sample         'the cat sat on the mat. the dog lay on the rug. '
  all checks passed
```

| Part | Parameters |
|---|---|
| Embedding table, shared with the output layer: `65 × 128` | 8,320 |
| Four decoder blocks: `4 × 198,272` | 793,088 |
| Final LayerNorm: `2 × 128` | 256 |
| **Total** | **801,664** |

How to read the results:

- **Untrained loss.** A model that guesses evenly has a loss of `ln(65) = 4.17`. Starting near this value is a good sign.
- **Training demo.** A smaller model learns two short sentences, letter by letter. The low final loss and the correct sample show that the forward pass, loss, gradients and generation work together.
- **What it does not show.** The model has *memorised* one short text. It has not learned English, and it will write nonsense for other prompts.

The test also checks that no prediction can see later tokens, and that generation keeps the prompt and works past `block_size`.

## Next: train on real text

The demo's training loop is in `training_demo`. Training on a real text file needs a tokenizer for that file, a separate validation part to check that the model is not just memorising, and many more steps.
